"""ctypes bindings to the Rust core (core/target/release/libccore.dylib or .so)."""
from __future__ import annotations

import ctypes as C
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

BOT_NAMES = {100: "random", 101: "greedy"}
BOT_KINDS = {v: k for k, v in BOT_NAMES.items()}
PLAYERS = 4
TILES, NODES, EDGES = 19, 54, 72
UNDECIDED = 4


def _find_lib() -> str:
    env = os.environ.get("CZ_LIB")
    if env:
        return env
    d = Path(__file__).resolve().parent.parent / "core" / "target" / "release"
    for name in ("libccore.dylib", "libccore.so", "ccore.dll"):
        if (d / name).exists():
            return str(d / name)
    raise FileNotFoundError("Rust library not found. Build it with "
                            "`cargo build --release --manifest-path core/Cargo.toml` or set CZ_LIB.")


_lib = C.CDLL(_find_lib())
_f32p, _u8p, _u16p, _i32p, _u32p, _u64p = (C.POINTER(t) for t in (
    C.c_float, C.c_uint8, C.c_uint16, C.c_int32, C.c_uint32, C.c_uint64))


class PoolConfig(C.Structure):
    _fields_ = [
        ("n_games", C.c_uint32),
        ("players", C.c_uint32),
        ("target", C.c_uint32),
        ("max_turns", C.c_uint32),
        ("offers", C.c_uint32),
        ("sims", C.c_uint32),
        ("fast_sims", C.c_uint32),
        ("full_frac", C.c_float),
        ("cpuct", C.c_float),
        ("fpu_reduction", C.c_float),
        ("dirichlet_eps", C.c_float),
        ("dirichlet_total", C.c_float),
        ("temp_moves", C.c_uint32),
        ("q_mix", C.c_float),
        ("bot_random", C.c_float),
        ("max_games", C.c_uint32),
        ("record_samples", C.c_uint32),
        ("auto_play", C.c_uint32),
        ("n_threads", C.c_uint32),
        ("reuse_evals", C.c_uint32),
        ("seed", C.c_uint64),
    ]


def _sig(name, res, *args):
    try:
        fn = getattr(_lib, name)
    except AttributeError:
        raise SystemExit("The Rust library is older than the Python code. Rebuild it with:\n"
                         "  cargo build --release --manifest-path core/Cargo.toml") from None
    fn.restype, fn.argtypes = res, list(args)


_P = C.c_void_p
_sig("ct_sizes", None, C.c_uint32, _u32p)
_sig("ct_topology", None, _u8p, _u8p)
_sig("ct_game_new", _P, C.c_uint32, C.c_uint32, C.c_uint32, C.c_uint32, C.c_uint32, C.c_uint64)
_sig("ct_game_free", None, _P)
_sig("ct_game_legal", C.c_uint32, _P, _u16p)
_sig("ct_game_apply", C.c_int32, _P, C.c_uint32)
_sig("ct_game_info", None, _P, _i32p)
_sig("ct_game_encode", None, _P, _f32p)
_sig("ct_game_bot_move", C.c_uint32, _P, C.c_uint32, C.c_uint64)
_sig("ct_pool_new", _P, C.c_uint32, C.POINTER(PoolConfig))
_sig("ct_pool_free", None, _P)
_sig("ct_pool_set_game", None, _P, C.c_uint32, C.c_uint64, _u8p)
_sig("ct_pool_set_state", C.c_int32, _P, C.c_uint32, _P)
_sig("ct_pool_select", C.c_uint32, _P, _f32p, _u8p, _u8p)
_sig("ct_pool_backup", None, _P, _f32p, _f32p)
_sig("ct_pool_num_samples", C.c_uint64, _P)
_sig("ct_pool_take_samples", C.c_uint64, _P, _f32p, _f32p, _f32p, C.c_uint64)
_sig("ct_pool_num_results", C.c_uint64, _P)
_sig("ct_pool_take_results", C.c_uint64, _P, _i32p, C.c_uint64)
_sig("ct_pool_stats", None, _P, _u64p)
_sig("ct_pool_forget_evals", None, _P)
_sig("ct_pool_root_stats", C.c_float, _P, C.c_uint32, _f32p, _f32p)


def _ptr(a: np.ndarray, t):
    assert a.flags["C_CONTIGUOUS"]
    return a.ctypes.data_as(t)


@dataclass(frozen=True)
class Spec:
    """One of the games: the shape of its network's input and its actions. Actions are numbered by
    edge (`edge_actions` kinds), corner (`node_actions` kinds), tile, and then the rest."""
    name: str
    id: int
    n_actions: int
    enc_len: int
    result_len: int
    tile_f: int
    node_f: int
    edge_f: int
    player_f: int
    global_f: int
    edge_actions: int
    node_actions: int

    @property
    def first_other(self) -> int:
        """Actions after those on the board."""
        return self.edge_actions * EDGES + self.node_actions * NODES + TILES


def _spec(name: str, i: int) -> Spec:
    s = np.zeros(11, np.uint32)
    _lib.ct_sizes(i, _ptr(s, _u32p))
    s = list(map(int, s))
    if s.pop(8) != C.sizeof(PoolConfig):
        raise SystemExit("The Rust library doesn't match the Python code. Rebuild it with:\n"
                         "  cargo build --release --manifest-path core/Cargo.toml")
    return Spec(name, i, *s)


BASE, CK = _spec("base", 0), _spec("ck", 1)  # ck = Cities & Knights
SPECS = {s.name: s for s in (BASE, CK)}
BY_ENC_LEN = {s.enc_len: s for s in (BASE, CK)}
RESULT_LEN = BASE.result_len


def topology() -> tuple[np.ndarray, np.ndarray]:
    """Corners of each tile [19, 6] and the two ends of each edge [72, 2]."""
    t, e = np.zeros((TILES, 6), np.uint8), np.zeros((EDGES, 2), np.uint8)
    _lib.ct_topology(_ptr(t, _u8p), _ptr(e, _u8p))
    return t.astype(np.int64), e.astype(np.int64)


class Game:
    """One game with its own dice. Moves are action numbers; see core/src/game.rs and, for Cities &
    Knights (`game="ck"`), core/src/ck/mod.rs."""

    def __init__(self, players: int = 2, target: int = 10, max_turns: int = 300, offers: int = 0, seed: int = 0,
                 game: str = "base"):
        assert 2 <= players <= 4
        self.spec = SPECS[game]
        self._h = _lib.ct_game_new(self.spec.id, players, target, max_turns, offers if players > 2 else 0, seed)

    def __del__(self):
        if getattr(self, "_h", None):
            _lib.ct_game_free(self._h)
            self._h = None

    def legal(self) -> np.ndarray:
        out = np.zeros(self.spec.n_actions, np.uint16)
        return out[:_lib.ct_game_legal(self._h, _ptr(out, _u16p))].copy()

    def apply(self, a: int) -> None:
        if _lib.ct_game_apply(self._h, int(a)) != 0:
            raise ValueError(f"illegal move {a}")

    def _info(self) -> np.ndarray:
        out = np.zeros(9, np.int32)
        _lib.ct_game_info(self._h, _ptr(out, _i32p))
        return out

    players = property(lambda self: int(self._info()[0]))
    actor = property(lambda self: int(self._info()[1]))
    turn = property(lambda self: int(self._info()[3]))
    winner = property(lambda self: int(self._info()[4]))
    points = property(lambda self: self._info()[5:5 + self.players].tolist())

    def encode(self) -> np.ndarray:
        out = np.zeros(self.spec.enc_len, np.float32)
        _lib.ct_game_encode(self._h, _ptr(out, _f32p))
        return out

    def bot_move(self, name: str = "greedy", seed: int = 0) -> int:
        return int(_lib.ct_game_bot_move(self._h, BOT_KINDS[name], seed))


class Pool:
    """Many games searched together. `select` fills `enc`/`needs`/`net`; write the network's
    answers to `policy` (logits) and `value` (win chances, seats counted from the player to act),
    then call `backup`."""

    def __init__(self, game: str = "base", **kw):
        self.spec = SPECS[game]
        base = dict(n_games=1, players=2, target=10, max_turns=300, offers=2, sims=100, fast_sims=0, full_frac=1.0,
                    cpuct=1.0, fpu_reduction=0.1, dirichlet_eps=0.0, dirichlet_total=10.0, temp_moves=0, q_mix=0.0, bot_random=0.0,
                    max_games=0, record_samples=0, auto_play=1, n_threads=os.cpu_count() or 1, reuse_evals=1, seed=0)
        unknown = set(kw) - set(base)
        if unknown:
            raise TypeError(f"unknown pool settings {sorted(unknown)}")
        base.update(kw)
        self._h = _lib.ct_pool_new(self.spec.id, C.byref(PoolConfig(**base)))
        g = self.n_games = base["n_games"]
        self.enc = np.zeros((g, self.spec.enc_len), np.float32)
        self.needs = np.zeros(g, np.uint8)
        self.net = np.zeros(g, np.uint8)
        self.policy = np.zeros((g, self.spec.n_actions), np.float32)
        self.value = np.zeros((g, PLAYERS), np.float32)

    def __del__(self):
        if getattr(self, "_h", None):
            _lib.ct_pool_free(self._h)
            self._h = None

    def set_game(self, g: int, seed: int, kinds) -> None:
        """Restart game g with the board and dice of `seed`. `kinds` says who sits where: network
        numbers from 0, or bot kinds."""
        k = np.zeros(PLAYERS, np.uint8)
        k[:len(kinds)] = kinds
        _lib.ct_pool_set_game(self._h, g, seed, _ptr(k, _u8p))

    def set_state(self, g: int, game: Game) -> None:
        if _lib.ct_pool_set_state(self._h, g, game._h) != 0:
            raise ValueError("that position is from the other game")

    def select(self) -> int:
        return int(_lib.ct_pool_select(self._h, _ptr(self.enc, _f32p), _ptr(self.needs, _u8p), _ptr(self.net, _u8p)))

    def backup(self) -> None:
        _lib.ct_pool_backup(self._h, _ptr(self.policy, _f32p), _ptr(self.value, _f32p))

    def num_samples(self) -> int:
        return int(_lib.ct_pool_num_samples(self._h))

    def take_samples(self):
        """(inputs, visit shares with -1 for illegal moves, win targets by seat)"""
        n = self.num_samples()
        x = np.zeros((n, self.spec.enc_len), np.float32)
        pi = np.zeros((n, self.spec.n_actions), np.float32)
        z = np.zeros((n, PLAYERS), np.float32)
        if n:
            _lib.ct_pool_take_samples(self._h, _ptr(x, _f32p), _ptr(pi, _f32p), _ptr(z, _f32p), n)
        return x, pi, z

    def take_results(self) -> np.ndarray:
        """Rows of kinds [4] (-1 = empty seat), winner, turns, players, points [4], choices, slot."""
        n = int(_lib.ct_pool_num_results(self._h))
        out = np.zeros((n, RESULT_LEN), np.int32)
        if n:
            _lib.ct_pool_take_results(self._h, _ptr(out, _i32p), n)
        return out

    def stats(self) -> dict:
        out = np.zeros(5, np.uint64)
        _lib.ct_pool_stats(self._h, _ptr(out, _u64p))
        return dict(zip(("started", "finished", "moves", "active", "sims"), map(int, out)))

    def forget_evals(self) -> None:
        _lib.ct_pool_forget_evals(self._h)

    def root_stats(self, g: int = 0):
        """Visits and mean win chance per move, and the win chance of the player to act."""
        n, q = np.zeros(self.spec.n_actions, np.float32), np.zeros(self.spec.n_actions, np.float32)
        v = float(_lib.ct_pool_root_stats(self._h, g, _ptr(n, _f32p), _ptr(q, _f32p)))
        return n, q, v
