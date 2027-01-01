"""Score a trained network against a bot or another checkpoint.

    python -m czero.evaluate --ckpt runs/2p/latest.pt --opponent greedy --boards 200
"""
from __future__ import annotations

import argparse

from .config import load_config, pool_settings
from .core import BOT_KINDS
from .model import TorchEvaluator, load_model, pick_device, use_amp
from .search import match


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--opponent", default="greedy", help="greedy, random or a checkpoint")
    ap.add_argument("--players", type=int, default=0, help="default: what the network trained on")
    ap.add_argument("--boards", type=int, default=100, help="each is played once from every seat")
    ap.add_argument("--sims", type=int, default=0)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args(argv)
    device = pick_device(a.device)
    model, saved = load_model(a.ckpt, device)
    cfg = {**load_config("2p"), **{k: v for k, v in saved.items() if k != "threads"}}
    evs = [TorchEvaluator(model, device, use_amp(cfg, device))]
    kind = BOT_KINDS.get(a.opponent)
    if kind is None:
        other, theirs = load_model(a.opponent, device)
        if theirs.get("game", "base") != cfg["game"]:
            raise SystemExit("those two networks play different games")
        evs.append(TorchEvaluator(other, device, use_amp(cfg, device)))
        kind = 1
    r = match(evs, 0, kind, boards=a.boards, players=a.players or cfg["players"] or 2, sims=a.sims or cfg["eval_sims"],
              seed=a.seed, **pool_settings(cfg))
    print(f"won {r['score']:.1%} ± {r['error']:.1%} of {r['games']} games against {a.opponent} "
          f"(an equal player: {r['fair']:.0%}); {r['points']:.1f} points and {r['turns']:.0f} turns on average, "
          f"{r['undecided']:.1%} undecided")
    return r


if __name__ == "__main__":
    main()
