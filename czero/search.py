"""Drive Rust search pools with network evaluators, and play scored matches.

An evaluator has `submit(x [B, ENC_LEN]) -> handle` and `fetch(handle) -> (logits [B, A],
win chances [B, 4])`. Pools are interleaved, so Rust searches one while the GPU works on another.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .core import BOT_NAMES, BY_ENC_LEN, PLAYERS, UNDECIDED, Pool


class UniformEvaluator:
    """Knows nothing: even policy and even win chances. For tests and benchmarks."""

    def submit(self, x):
        s = BY_ENC_LEN[x.shape[1]]
        seated = x[:, -s.global_f - PLAYERS * s.player_f:-s.global_f].reshape(len(x), PLAYERS, -1)[:, :, 0]
        return seated, s.n_actions

    def fetch(self, h):
        seated, n = h
        return np.zeros((len(seated), n), np.float32), seated / seated.sum(1, keepdims=True)


@dataclass
class Timing:
    """Where `drive` spent its time, in seconds. `network` includes waiting for the GPU."""
    total: float = 0.0
    search: float = 0.0
    network: float = 0.0
    evals: int = 0

    def summary(self) -> str:
        t = max(self.total, 1e-9)
        return f"network {self.network / t:.0%}, search {self.search / t:.0%}, {self.evals / t:.0f} positions/s"


def _launch(pool, evaluators, tm):
    idx = np.flatnonzero(pool.needs)
    jobs, nets, start = [], pool.net[idx], time.perf_counter()
    for nid in np.unique(nets):
        sel = idx[nets == nid]
        jobs.append((sel, evaluators[int(nid)], evaluators[int(nid)].submit(pool.enc[sel])))
    tm.network += time.perf_counter() - start
    tm.evals += len(idx)
    return jobs


def _finish(pool, jobs, tm):
    start = time.perf_counter()
    for sel, ev, h in jobs:
        pool.policy[sel], pool.value[sel] = ev.fetch(h)
    mid = time.perf_counter()
    pool.backup()
    tm.network += mid - start
    tm.search += time.perf_counter() - mid


def drive(pools, evaluators, stop=None, timing: Timing | None = None) -> None:
    """Run every pool until `stop()` is true or no pool has work left."""
    tm = timing if timing is not None else Timing()
    start = time.perf_counter()
    pending = [None] * len(pools)
    working = True
    while working:
        working = False
        for i, pool in enumerate(pools):
            if pending[i]:
                _finish(pool, pending[i], tm)
                pending[i] = None
            t = time.perf_counter()
            k = pool.select()
            tm.search += time.perf_counter() - t
            if k:
                pending[i] = _launch(pool, evaluators, tm)
                working = True
        working = working and not (stop is not None and stop())
    for pool, jobs in zip(pools, pending):
        if jobs:
            _finish(pool, jobs, tm)
    tm.total += time.perf_counter() - start


def match(evaluators, subject: int, opponent: int, boards: int, players: int, sims: int, seed: int = 0,
          games_per_pool: int = 256, **pool_kw) -> dict:
    """`subject` (a network number or bot kind) against a table of `opponent`s.

    Each board is played once from every seat with the same dice and deck luck, so neither a good
    seat nor a lucky board helps either side. An undecided game counts as an even share. `fair` is
    the score of an equal player, and `error` is one standard error, counting each board once
    because games on the same board aren't independent."""
    games = [(b, seat) for b in range(boards) for seat in range(players)]
    half = (boards + 1) // 2 * players if len(games) > games_per_pool else len(games)
    pools, plans = [], [g for g in (games[:half], games[half:]) if g]
    for i, plan in enumerate(plans):
        pool = Pool(**{**pool_kw, **dict(n_games=len(plan), max_games=len(plan), players=players, sims=sims,
                                         full_frac=1.0, dirichlet_eps=0.0, temp_moves=0, record_samples=0, seed=seed * 1000 + i)})
        for g, (b, seat) in enumerate(plan):
            kinds = [opponent] * players
            kinds[seat] = subject
            pool.set_game(g, seed * 1_000_003 + b, kinds)
        pools.append(pool)
    drive(pools, evaluators)
    res = [p.take_results() for p in pools]
    board = np.concatenate([[plan[slot][0] for slot in r[:, 12]] for r, plan in zip(res, plans)])
    out = score(np.concatenate(res), subject, players, board)
    out["opponent"] = BOT_NAMES.get(opponent, f"net{opponent}")
    return out


def score(res: np.ndarray, subject: int, players: int, board: np.ndarray) -> dict:
    """Share of games won by the one seat of kind `subject`, from `Pool.take_results` rows."""
    seat = np.argmax(res[:, :players] == subject, 1)
    won = np.where(res[:, 4] == UNDECIDED, 1 / players, res[:, 4] == seat).astype(float)
    by_board = np.bincount(board, won) / np.bincount(board)
    row = np.arange(len(res))
    return dict(games=len(res), score=float(won.mean()), fair=1 / players,
                error=float(by_board.std() / len(by_board) ** 0.5), undecided=float((res[:, 4] == UNDECIDED).mean()),
                points=float(res[row, 7 + seat].mean()), turns=float(res[:, 5].mean()), wins=float((res[:, 4] == seat).sum()))
