"""Checks of the Python side: bindings, network, matches and the training loop. Runs on the CPU."""
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
import torch

from czero import train
from czero.config import load_config
from czero.core import (BOT_KINDS, EDGE_F, EDGES, ENC_LEN, GLOBAL_F, N_ACTIONS, NODE_F, NODES, PLAYER_F, PLAYERS, TILE_F,
                        TILES, Game, Pool, topology)
from czero.model import FIRST_OTHER, CNet, TorchEvaluator, load_model
from czero.replay import Replay
from czero.search import UniformEvaluator, match

torch.manual_seed(0)
CPU = torch.device("cpu")
A_OFFER = 252  # first offer to other players, see core/src/game.rs


def positions(players, seed=0, every=9):
    g, out, i = Game(players, offers=2, seed=seed), [], 0
    while g.winner < 0:
        if i % every == 0:
            out.append((g.encode(), g.legal()))
        g.apply(g.bot_move("greedy", i))
        i += 1
    return out


def turned():
    """Renumberings of tiles, corners and edges that turn the board by 60 degrees."""
    tiles, edges = topology()
    ring = [0, 1, 2, 6, 11, 15, 18, 17, 16, 12, 7, 3]
    inner = [4, 5, 10, 14, 13, 8]
    t = np.zeros(TILES, int)
    t[ring], t[inner], t[9] = np.roll(ring, -2), np.roll(inner, -1), 9
    n = np.zeros(NODES, int)
    for a in range(TILES):
        n[tiles[a]] = np.roll(tiles[t[a]], -1)
    where = {tuple(sorted(e)): i for i, e in enumerate(edges.tolist())}
    e = np.array([where[tuple(sorted(n[list(x)].tolist()))] for x in edges])
    assert sorted(t) == list(range(TILES)) and sorted(n) == list(range(NODES)) and sorted(e) == list(range(EDGES))
    return t, n, e


def test_turned_board_gives_turned_answers():
    t, n, e = turned()
    x = np.stack([p for pl in (2, 3, 4) for p, _ in positions(pl)[:12]])  # includes placement
    cut = np.cumsum([TILES * TILE_F, NODES * NODE_F, EDGES * EDGE_F])
    a, b, c, rest = np.split(x, cut, 1)
    y = [np.empty_like(v).reshape(len(x), k, -1) for v, k in ((a, TILES), (b, NODES), (c, EDGES))]
    for new, old, perm in zip(y, (a, b, c), (t, n, e)):
        new[:, perm] = old.reshape(new.shape)
    y = np.concatenate([v.reshape(len(x), -1) for v in y] + [rest], 1)
    net = CNet(2, 32).eval()
    with torch.no_grad():
        (p, v), (q, w) = net(torch.from_numpy(x)), net(torch.from_numpy(y))
    move = np.concatenate([e, EDGES + n, EDGES + NODES + n, EDGES + 2 * NODES + t, np.arange(FIRST_OTHER, N_ACTIONS)])
    assert torch.allclose(p, q[:, move], atol=1e-4)
    assert torch.allclose(v, w, atol=1e-4)


def test_empty_seats_have_no_chance():
    net = CNet(2, 32).eval()
    for players in (2, 3, 4):
        x = np.stack([p for p, _ in positions(players)[:5]])
        _, win = TorchEvaluator(net, CPU).fetch(TorchEvaluator(net, CPU).submit(x))
        assert np.allclose(win.sum(1), 1, atol=1e-5) and np.all(win[:, players:] == 0)


def test_placement_uses_its_own_output():
    net = CNet(2, 32).eval()
    x = np.stack([p for p, _ in positions(2, every=1)[:30]])
    with torch.no_grad():
        before = net(torch.from_numpy(x))[0]
        for w in list(net.setup_edge.parameters()) + list(net.setup_node.parameters()):
            w += 1
        after = net(torch.from_numpy(x))[0]
    changed = (before != after).any(1).numpy()
    assert changed[:8].all() and not changed[8:].any()  # two players, two settlements and roads each


def test_the_mac_gpu_agrees():
    if not torch.backends.mps.is_available() or os.environ.get("CZ_SKIP_GPU"):
        return
    x = np.stack([p for pl in (2, 4) for p, _ in positions(pl)])
    net = CNet(3, 48).eval()
    a = TorchEvaluator(net, CPU)
    p, v = a.fetch(a.submit(x))
    b = TorchEvaluator(net.to("mps"), torch.device("mps"))
    q, w = b.fetch(b.submit(x))
    assert np.allclose(p, q, atol=2e-3) and np.allclose(v, w, atol=2e-3)


def test_match_is_fair():
    """The same bot on both sides of paired games must score close to even."""
    for players in (2, 4):
        r = match([], BOT_KINDS["greedy"], BOT_KINDS["random"], boards=20, players=players, sims=2)
        assert r["score"] > 0.95 and r["games"] == 20 * players
    a = match([UniformEvaluator(), UniformEvaluator()], 0, 1, boards=60, players=2, sims=8, max_turns=150)
    assert abs(a["score"] - 0.5) < 4 * max(a["error"], 0.02), a


def test_presets_for_more_players_trade_only_with_the_bank():
    offers = range(A_OFFER, A_OFFER + 60)
    for preset, players in (("3p", 3), ("4p", 4)):
        cfg = load_config(preset)
        assert cfg["players"] == players
        for n, some in ((cfg["offers"], False), (2, True)):
            g, seen, i = Game(players, offers=n, seed=5), False, 0
            while g.winner < 0:
                seen |= any(a in offers for a in g.legal())
                g.apply(g.bot_move("greedy", i))
                i += 1
            assert seen == some, (preset, n)


def test_replay_keeps_the_newest(tmp):
    r = Replay(10)
    for i in range(7):
        r.add(np.full((3, ENC_LEN), i), np.full((3, N_ACTIONS), i), np.full((3, PLAYERS), i))
    r.save(tmp)
    s = Replay(6)
    assert s.load(tmp) and s.size == 6 and sorted(s.data["z"][:, 0]) == [5, 5, 5, 6, 6, 6]


def test_learns_and_resumes(tmp):
    small = [f"{k}={v}" for k, v in dict(blocks=1, channels=16, sims=8, fast_sims=4, games_per_pool=16, samples_per_iter=400,
                                         min_buffer=300, buffer_size=3000, max_turns=60, keep_every=1, eval_every=2,
                                         eval_boards=3, eval_sims=4, eval_vs_past=1, flat_evals=1, flat_margin=1.0, bot_positions=2000,
                                         buffer_save_every=1).items()]
    args = ["--preset", "2p-quick", "--runs-dir", str(tmp), "--run", "t", "--device", "cpu"]
    args += [x for s in small for x in ("--set", s)]
    train.main(args + ["--set", "iterations=2"])
    first = torch.load(tmp / "t" / "latest.pt", weights_only=True)["state"]
    assert first["iteration"] == 2 and first["lr"] < 1e-3  # "flat" by the settings above
    train.main(args[:8] + ["--set", "iterations=3"])
    again = torch.load(tmp / "t" / "latest.pt", weights_only=True)
    assert again["state"]["iteration"] == 3 and again["state"]["lr"] == first["lr"] and again["cfg"]["channels"] == 16
    # The 2-player network can start a 4-player run.
    train.main(["--preset", "4p", "--runs-dir", str(tmp), "--run", "u", "--device", "cpu", "--init", str(tmp / "t/latest.pt")]
               + args[8:] + ["--set", "iterations=1", "--set", "eval_every=0"])
    assert load_model(tmp / "u" / "latest.pt", CPU)[1]["players"] == 4


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_") and (len(sys.argv) < 2 or sys.argv[1] in name):
            with tempfile.TemporaryDirectory() as d:
                f(Path(d)) if "tmp" in f.__code__.co_varnames[:f.__code__.co_argcount] else f()
            print("ok", name, flush=True)
