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
from czero.core import BASE, BOT_KINDS, CK, EDGES, NODES, PLAYERS, SPECS, TILES, Game, topology
from czero.model import CNet, TorchEvaluator, borrow, load_model
from czero.replay import Replay
from czero.search import UniformEvaluator, match

torch.manual_seed(0)
CPU = torch.device("cpu")
A_OFFER = 252  # first offer to other players, see core/src/game.rs
TARGET = {"base": 10, "ck": 13}


def positions(players, seed=0, every=9, game="base"):
    g, out, i = Game(players, TARGET[game], offers=2, seed=seed, game=game), [], 0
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
    for s in SPECS.values():
        games = [positions(pl, game=s.name) for pl in (2, 3, 4)]
        x = np.stack([p for g in games for p, _ in g[:12] + g[-12:]])  # includes placement
        cut = np.cumsum([TILES * s.tile_f, NODES * s.node_f, EDGES * s.edge_f])
        a, b, c, rest = np.split(x, cut, 1)
        y = [np.empty_like(v).reshape(len(x), k, -1) for v, k in ((a, TILES), (b, NODES), (c, EDGES))]
        for new, old, perm in zip(y, (a, b, c), (t, n, e)):
            new[:, perm] = old.reshape(new.shape)
        y = np.concatenate([v.reshape(len(x), -1) for v in y] + [rest], 1)
        net = CNet(2, 32, s).eval()
        with torch.no_grad():
            (p, v), (q, w) = net(torch.from_numpy(x)), net(torch.from_numpy(y))
        corners = s.edge_actions * EDGES
        move = np.concatenate([e + k * EDGES for k in range(s.edge_actions)]
                              + [corners + n + k * NODES for k in range(s.node_actions)]
                              + [s.first_other - TILES + t, np.arange(s.first_other, s.n_actions)])
        assert p.shape[1] == s.n_actions and sorted(move) == list(range(s.n_actions))
        assert torch.allclose(p, q[:, move], atol=1e-4)
        assert torch.allclose(v, w, atol=1e-4)


def test_empty_seats_have_no_chance():
    for s in SPECS.values():
        net = CNet(2, 32, s).eval()
        for players in (2, 3, 4):
            x = np.stack([p for p, _ in positions(players, game=s.name)[:5]])
            _, win = TorchEvaluator(net, CPU).fetch(TorchEvaluator(net, CPU).submit(x))
            assert np.allclose(win.sum(1), 1, atol=1e-5) and np.all(win[:, players:] == 0)


def test_placement_uses_its_own_output():
    for s in SPECS.values():
        net = CNet(2, 32, s).eval()
        x = np.stack([p for p, _ in positions(2, every=1, game=s.name)[:30]])
        with torch.no_grad():
            before = net(torch.from_numpy(x))[0]
            for w in list(net.setup_edge.parameters()) + list(net.setup_node.parameters()):
                w += 1
            after = net(torch.from_numpy(x))[0]
        changed = (before != after).any(1).numpy()
        assert changed[:8].all() and not changed[8:].any()  # two players, two buildings and roads each


def test_a_network_can_borrow_from_the_other_game():
    base, ck = CNet(2, 32), CNet(2, 32, CK)
    size = sum(p.numel() for p in base.blocks.parameters())
    assert borrow(ck, base.state_dict()) > size
    assert all(torch.equal(a, b) for a, b in zip(base.blocks.parameters(), ck.blocks.parameters()))


def test_games_do_not_mix():
    from czero.core import Pool
    try:
        Pool().set_state(0, Game(game="ck"))
    except ValueError:
        return
    raise AssertionError("a base-game pool took a Cities & Knights position")


def test_the_mac_gpu_agrees():
    if not torch.backends.mps.is_available() or os.environ.get("CZ_SKIP_GPU"):
        return
    for s in SPECS.values():
        x = np.stack([p for pl in (2, 4) for p, _ in positions(pl, game=s.name)])
        net = CNet(3, 48, s).eval()
        a = TorchEvaluator(net, CPU)
        p, v = a.fetch(a.submit(x))
        b = TorchEvaluator(net.to("mps"), torch.device("mps"))
        q, w = b.fetch(b.submit(x))
        assert np.allclose(p, q, atol=2e-3) and np.allclose(v, w, atol=2e-3)


def test_match_is_fair():
    """The same bot on both sides of paired games must score close to even."""
    for players, game in ((2, "base"), (4, "base"), (2, "ck"), (4, "ck")):
        r = match([], BOT_KINDS["greedy"], BOT_KINDS["random"], boards=20, players=players, sims=2, game=game, target=TARGET[game])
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
    for spec in SPECS.values():
        r = Replay(10, spec)
        for i in range(7):
            r.add(*(np.full((3, n), i) for n in (spec.enc_len, spec.n_actions, PLAYERS)))
        r.save(tmp)
        s = Replay(6, spec)
        assert s.load(tmp) and s.size == 6 and sorted(s.data["z"][:, 0]) == [5, 5, 5, 6, 6, 6]
    assert not Replay(6, BASE).load(tmp)  # the other game's positions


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
    # Its blocks can start a Cities & Knights run, which then resumes by itself.
    ck = ["--preset", "ck-2p-quick", "--runs-dir", str(tmp), "--run", "k", "--device", "cpu"]
    train.main(ck + args[8:] + ["--init", str(tmp / "t/latest.pt"), "--set", "iterations=1", "--set", "eval_every=1"])
    train.main(ck + ["--set", "iterations=2"])
    net, cfg = load_model(tmp / "k" / "latest.pt", CPU)
    assert net.spec is CK and (cfg["game"], cfg["target"], cfg["channels"]) == ("ck", 13, 16)
    try:
        train.main(["--preset", "ck-2p-quick", "--runs-dir", str(tmp), "--run", "t", "--device", "cpu"])
    except SystemExit:
        return
    raise AssertionError("resumed a base-game run as Cities & Knights")


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_") and (len(sys.argv) < 2 or sys.argv[1] in name):
            with tempfile.TemporaryDirectory() as d:
                f(Path(d)) if "tmp" in f.__code__.co_varnames[:f.__code__.co_argcount] else f()
            print("ok", name, flush=True)
