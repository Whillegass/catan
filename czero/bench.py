"""Speed of the network alone and of whole self-play on this machine.

    python -m czero.bench --preset 2p --seconds 10
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from .config import load_config
from .core import Game
from .model import TorchEvaluator, build_model, pick_device
from .search import Timing, drive
from .train import selfplay_pools


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", default="2p")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--seconds", type=float, default=8)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args(argv)
    cfg, device = load_config(a.preset, a.set), pick_device(a.device)
    model = build_model(cfg).to(device).eval()
    x = np.repeat(Game(cfg["players"] or 2, game=cfg["game"]).encode()[None], cfg["games_per_pool"], 0)
    for amp in ([False, True] if device.type != "cpu" else [False]):
        ev = TorchEvaluator(model, device, amp)
        ev.fetch(ev.submit(x))
        n, start = 0, time.perf_counter()
        while time.perf_counter() - start < a.seconds / 2:
            hs = [ev.submit(x) for _ in range(2)]
            n += sum(len(ev.fetch(h)[0]) for h in hs)
        print(f"{device} network, {'float16' if amp else 'float32'}: {n / (time.perf_counter() - start):,.0f} positions/s")
        tm, end = Timing(), time.perf_counter() + a.seconds
        pools = selfplay_pools(cfg, 0)
        drive(pools, [ev], stop=lambda: time.perf_counter() > end, timing=tm)
        moves = sum(p.stats()["moves"] for p in pools)
        print(f"  self-play: {moves / tm.total:,.0f} moves/s; {tm.summary()}")


if __name__ == "__main__":
    main()
