"""Training loop: self-play -> replay buffer -> learning -> scoring now and then.

    python -m czero.train --preset 2p                     # starts or resumes runs/2p
    python -m czero.train --preset 3p --init runs/2p/latest.pt   # new run from another run's network
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .config import ARCH_KEYS, load_config, pool_settings
from .core import BOT_KINDS, PLAYERS, SPECS, UNDECIDED, Pool
from .model import TorchEvaluator, borrow, build_model, load_checkpoint, load_model, pick_device, save_checkpoint, use_amp
from .replay import Replay
from .search import Timing, drive, match

FIELDS = ["iteration", "time", "games", "samples", "buffer", "gen_sec", "train_sec", "moves_per_sec", "turns",
          "first_seat_win", "undecided", "lr", "steps", "policy_loss", "policy_kl", "value_loss",
          "vs_greedy", "vs_greedy_err", "vs_random", "vs_random_err", "vs_past", "vs_past_err", "past_iter",
          "policy_loss_new", "value_loss_new"]


def losses(model, x, pi, z):
    """Cross-entropy of moves (legal ones only) and of who wins."""
    logits, win = model(x)
    legal = pi >= 0
    pi = pi.clamp_min(0)
    logp = F.log_softmax(logits.masked_fill(~legal, -1e4), 1)
    policy = -(pi * logp).sum(1).mean()
    value = -(z * F.log_softmax(win, 1).clamp_min(-50)).sum(1).mean()
    entropy = -(pi * pi.clamp_min(1e-8).log()).sum(1).mean()
    return policy, value, entropy


def train_steps(model, opt, replay, cfg, steps, device, rng) -> dict:
    model.train()
    tot = torch.zeros(3, device=device)
    for _ in range(steps):
        x, pi, z = (torch.from_numpy(a).to(device) for a in replay.sample(cfg["batch_size"], rng))
        policy, value, entropy = losses(model, x, pi, z)
        opt.zero_grad(set_to_none=True)
        (policy + cfg["value_weight"] * value).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        tot += torch.stack([policy, value, entropy]).detach()
    p, v, e = (tot / max(steps, 1)).tolist()
    # policy_kl: how far the network is from the search's choices
    return dict(policy_loss=p, value_loss=v, policy_kl=p - e)


@torch.no_grad()
def losses_on_new(model, batch, device, rng, k=4096) -> dict:
    """Losses on positions the network hasn't studied yet. If value_loss falls well below
    value_loss_new, it is learning results by heart."""
    i = rng.choice(len(batch[0]), min(k, len(batch[0])), replace=False)
    parts = np.array_split(i, max(len(i) // 1024, 1))
    sums = sum(torch.stack(losses(model, *(torch.from_numpy(a[j].astype(np.float32)).to(device) for a in batch))[:2]) * len(j)
               for j in parts)
    p, v = (sums / len(i)).tolist()
    return dict(policy_loss_new=p, value_loss_new=v)


def evaluate(model, cfg, device, it, run_dir) -> dict:
    """Scores at tables of one network against copies of one opponent. Even = 1 / players."""
    model.eval()
    ev = TorchEvaluator(model, device, use_amp(cfg, device))
    kw = dict(pool_settings(cfg), boards=cfg["eval_boards"], sims=cfg["eval_sims"], seed=1)  # the same boards every time
    out = {}
    for players in ([cfg["players"]] if cfg["players"] else [2, 3, 4]):
        rivals = [(f"vs_{b}", [ev], BOT_KINDS[b]) for b in filter(None, cfg["eval_bots"].split(","))]
        past = (it - cfg["eval_vs_past"]) // cfg["keep_every"] * cfg["keep_every"]
        old = run_dir / f"ckpt_{past:05d}.pt"
        if cfg["eval_vs_past"] and 0 <= past < it and old.exists():
            rivals.append(("vs_past", [ev, TorchEvaluator(load_model(old, device)[0], device, use_amp(cfg, device))], 1))
            out["past_iter"] = past
        for name, evs, kind in rivals:
            r = match(evs, 0, kind, players=players, **kw)
            print(f"    {players}p {name}: won {r['score']:.1%} ± {r['error']:.1%} of {r['games']} games "
                  f"(even = {r['fair']:.0%}), {r['points']:.1f} points, {r['turns']:.0f} turns", flush=True)
            if players == (cfg["players"] or 4):  # a mixed run logs its 4-player scores
                out[name], out[name + "_err"], out["fair"] = r["score"], r["error"], r["fair"]
    return out


def learn_from_bot(model, opt, cfg, device, rng) -> dict:
    """Teach a new network to play like the greedy bot and to judge the bot's games.

    Random play takes about 300 turns to finish a game and shows little about good moves, so
    starting from bot games saves hours. The positions come from many games (about 15 from each),
    in which one move in ten is random for variety."""
    kw = {k: cfg[k] for k in ("game", "players", "target", "max_turns", "offers")}
    replay, began = Replay(cfg["bot_positions"], SPECS[cfg["game"]]), time.time()
    pool = Pool(**kw, n_threads=cfg["threads"], n_games=512, record_samples=1, full_frac=0.07, bot_random=0.1,
                max_games=512, seed=cfg["seed"] + 77)
    seed = cfg["seed"] * 1_000_003 + 10**9
    while replay.size < replay.cap:
        for g in range(512):
            pool.set_game(g, seed + g, [BOT_KINDS["greedy"]] * PLAYERS)
        seed += 512
        pool.select()
        replay.add(*pool.take_samples())
        pool.take_results()
    steps = int(cfg["bot_positions"] * cfg["bot_passes"] / cfg["batch_size"])
    for g in opt.param_groups:
        g["lr"] = cfg["lr"]
    loss = train_steps(model, opt, replay, cfg, steps, device, rng)
    print(f"learned from {replay.size} positions of bot games in {time.time() - began:.0f}s; "
          + ", ".join(f"{k} {v:.3f}" for k, v in loss.items()), flush=True)
    return loss


def selfplay_pools(cfg, it):
    keys = ("players", "sims", "fast_sims", "full_frac", "dirichlet_eps", "dirichlet_total", "temp_moves", "q_mix")
    return [Pool(**pool_settings(cfg), **{k: cfg[k] for k in keys}, n_games=cfg["games_per_pool"], record_samples=1,
                 seed=cfg["seed"] * 1_000_003 + it * 101 + i) for i in range(cfg["n_pools"])]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", default="2p")
    ap.add_argument("--run", default=None, help="run name (default: preset name)")
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--init", default=None, help="start a new run from this checkpoint's network")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--hours", type=float, default=0, help="stop cleanly after this long")
    args = ap.parse_args(argv)

    cfg = load_config(args.preset, args.set)
    run_dir = Path(args.runs_dir) / (args.run or args.preset)
    run_dir.mkdir(parents=True, exist_ok=True)
    device = pick_device(args.device)
    latest = run_dir / "latest.pt"
    state = dict(iteration=0, games=0, samples=0, wall_time=0.0, lr=cfg["lr"], scores=[])
    asked = {s.split("=", 1)[0].strip() for s in args.set}

    ck = load_checkpoint(latest, device) if latest.exists() else None
    if ck:  # resume with the run's own settings; only keys given now change
        asked_cfg = cfg
        ck["cfg"].setdefault("game", "base")  # from before there was a choice
        if ck["cfg"]["game"] != cfg["game"]:
            raise SystemExit(f"{latest} plays another game; use another --run name")
        cfg = {**cfg, **{k: v for k, v in ck["cfg"].items() if k in cfg and k != "threads"}}
        for k in asked:
            if k in ARCH_KEYS and asked_cfg[k] != cfg[k]:
                raise SystemExit(f"{k} is fixed by {latest} ({cfg[k]}); use another --run name to change it")
            cfg[k] = asked_cfg[k]
        state.update(ck["state"])
        if "lr" in asked:
            state["lr"], state["scores"] = cfg["lr"], []
    init = None if ck or not args.init else load_checkpoint(args.init, device)
    if init:
        cfg.update({k: init["cfg"][k] for k in ARCH_KEYS})

    torch.manual_seed(cfg["seed"] + state["iteration"])
    rng = np.random.default_rng(cfg["seed"] + state["iteration"])
    model = build_model(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=state["lr"], weight_decay=cfg["weight_decay"])
    replay = Replay(cfg["buffer_size"], SPECS[cfg["game"]])
    if init and init["cfg"].get("game", "base") != cfg["game"]:
        print(f"borrowed {borrow(model, init['model']) / 1e6:.2f}M weights from the other game's network")
        init = None  # it still has to learn the rest from the bot
    elif ck or init:
        model.load_state_dict((ck or init)["model"])
    if ck:
        opt.load_state_dict(ck["opt"])
        print(f"resumed {latest} at round {state['iteration']}; "
              f"{replay.size if replay.load(run_dir) else 0} positions restored")
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2))
    size = sum(p.numel() for p in model.parameters())
    print(f"{device}, {'Cities & Knights, ' if cfg['game'] == 'ck' else ''}{cfg['players'] or '2 to 4'} players, network {cfg['blocks']}x{cfg['channels']} ({size / 1e6:.2f}M), "
          f"{cfg['n_pools']}x{cfg['games_per_pool']} games, {cfg['sims']}/{cfg['fast_sims']} simulations", flush=True)

    if cfg["bot_positions"] and not (ck or init):
        learn_from_bot(model, opt, cfg, device, rng)
        save_checkpoint(run_dir / "ckpt_00000.pt", model, None, cfg, state)
        evaluate(model, cfg, device, 0, run_dir)

    metrics = run_dir / "metrics.csv"
    new_file = not metrics.exists()
    evaluator = TorchEvaluator(model, device, use_amp(cfg, device))
    pools = selfplay_pools(cfg, state["iteration"])
    began, before_run = time.time(), state["wall_time"]
    with open(metrics, "a", newline="") as mf:
        writer = csv.DictWriter(mf, FIELDS, extrasaction="ignore")
        if new_file:
            writer.writeheader()
        try:
            while state["iteration"] < cfg["iterations"]:
                it = state["iteration"] + 1

                # ---- self-play
                model.eval()
                t0, tm, moves = time.time(), Timing(), -sum(p.stats()["moves"] for p in pools)
                drive(pools, [evaluator], stop=lambda: sum(p.num_samples() for p in pools) >= cfg["samples_per_iter"], timing=tm)
                moves += sum(p.stats()["moves"] for p in pools)
                batch = [np.concatenate(a) for a in zip(*(p.take_samples() for p in pools))]
                new = len(batch[0])
                fresh = losses_on_new(model, batch, device, rng)
                replay.add(*batch)
                res = np.concatenate([p.take_results() for p in pools])
                gen = time.time() - t0
                state["games"] += len(res)
                state["samples"] += new

                # ---- learning
                t1, steps, loss = time.time(), 0, {}
                if replay.size >= cfg["min_buffer"]:
                    steps = math.ceil(new * cfg["train_ratio"] / cfg["batch_size"])
                    for g in opt.param_groups:
                        g["lr"] = state["lr"]
                    loss = train_steps(model, opt, replay, cfg, steps, device, rng) | fresh
                    for p in pools:
                        p.forget_evals()
                train = time.time() - t1
                state["iteration"] = it
                state["wall_time"] = before_run + time.time() - began
                row = dict(iteration=it, time=round(state["wall_time"]), games=state["games"], samples=state["samples"],
                           buffer=replay.size, gen_sec=round(gen, 1), train_sec=round(train, 1),
                           moves_per_sec=round(moves / gen, 1), turns=round(float(res[:, 5].mean()), 1),
                           first_seat_win=round(float((res[:, 4] == 0).mean()), 3),
                           undecided=round(float((res[:, 4] == UNDECIDED).mean()), 3), lr=state["lr"], steps=steps,
                           **{k: round(v, 4) for k, v in loss.items()})
                print(f"[{it}] {len(res)} games of {row['turns']} turns, +{new} positions, {row['moves_per_sec']} moves/s "
                      f"({tm.summary()}); play {gen:.0f}s, learn {train:.0f}s; "
                      + ", ".join(f"{k} {v:.3f}" for k, v in loss.items()), flush=True)
                if loss and not all(math.isfinite(v) for v in loss.values()):
                    raise SystemExit(f"training broke at round {it}; {latest} still holds the round before")
                if it % cfg["keep_every"] == 0:
                    save_checkpoint(run_dir / f"ckpt_{it:05d}.pt", model, None, cfg, state)
                if cfg["eval_every"] and it % cfg["eval_every"] == 0:
                    scores = evaluate(model, cfg, device, it, run_dir)
                    row.update({k: round(v, 4) for k, v in scores.items()})
                    if "vs_past" in scores:
                        state["scores"].append(scores["vs_past"] - scores["fair"])
                        recent = state["scores"][-cfg["flat_evals"]:]
                        if (cfg["auto_lr"] and len(recent) == cfg["flat_evals"] and state["lr"] > cfg["min_lr"]
                                and np.mean(recent) < cfg["flat_margin"]):
                            save_checkpoint(run_dir / f"before-lr-cut-{it:05d}.pt", model, opt, cfg, state)
                            state["lr"], state["scores"] = max(state["lr"] / 3, cfg["min_lr"]), []
                            print(f"    progress is flat: learning rate now {state['lr']:.1e}", flush=True)
                writer.writerow(row)
                mf.flush()
                save_checkpoint(latest, model, opt, cfg, state)
                if cfg["buffer_save_every"] and it % cfg["buffer_save_every"] == 0:
                    replay.save(run_dir)
                if args.hours and time.time() - began > args.hours * 3600:
                    print("time is up")
                    break
        except KeyboardInterrupt:
            print("stopped; this round's games are dropped, the last finished round is saved")
        if cfg["buffer_save_every"]:
            replay.save(run_dir)


if __name__ == "__main__":
    main()
