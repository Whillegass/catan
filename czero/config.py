"""Training presets. Override any key from the command line with `--set key=value`."""
from __future__ import annotations

import os

COMMON = dict(
    # game
    game="base",  # or "ck" for Cities & Knights
    players=2,  # 2, 3 or 4; 0 mixes them
    target=10,
    max_turns=300,  # a longer game counts as undecided
    offers=2,  # trade offers per turn, with 3 or more players
    # network
    blocks=5,
    channels=64,
    # self-play search
    sims=128,
    fast_sims=24,  # most moves get this quick search and aren't trained on
    full_frac=0.25,  # share of moves that get the full `sims` and are
    cpuct=1.0,
    fpu_reduction=0.1,
    dirichlet_eps=0.25,
    dirichlet_total=10.0,  # alpha = total / number of legal moves
    temp_moves=20,  # choices per game picked at random in proportion to visits
    q_mix=0.25,  # weight of the search's estimate in the win target; softens dice luck
    reuse_evals=1,
    games_per_pool=256,
    n_pools=2,
    threads=0,  # 0 = all CPU cores
    # lessons from the greedy bot before self-play starts; 0 = learn from nothing
    bot_positions=300_000,
    bot_passes=3.0,  # times each is trained on
    # learning
    samples_per_iter=16_000,
    batch_size=256,
    buffer_size=300_000,  # about 4.7 KB per position, or 9.3 KB in Cities & Knights
    min_buffer=16_000,
    # Positions of one game all share its result, so a network that studies them often learns the results
    # by heart. These two keep that in check; watch value_loss_new against value_loss.
    train_ratio=1.5,  # each new position is trained on about this many times
    value_weight=0.25,  # weight of the win chance in the loss; the moves count 1
    lr=1e-3,
    auto_lr=1,  # cut lr to a third when the last `flat_evals` scores against older versions go flat
    min_lr=1e-4,
    flat_evals=6,
    flat_margin=0.03,  # flat = less than this above an even score, on average
    weight_decay=1e-4,
    amp=1,  # float16 inference on CUDA
    mps_amp=0,  # float16 inference on Apple GPUs; `python -m czero.bench` shows whether it helps
    seed=0,
    iterations=1_000_000,
    # checkpoints and scoring
    keep_every=10,
    buffer_save_every=10,
    eval_every=5,
    eval_boards=60,  # each board is played once from every seat
    eval_sims=64,
    eval_vs_past=20,  # also play the version from this many rounds ago
    eval_bots="greedy",
)

PRESETS = {
    # A few minutes: checks that everything works and that the network learns.
    "2p-quick": dict(blocks=3, channels=48, sims=48, fast_sims=12, games_per_pool=128, samples_per_iter=6_000,
                     min_buffer=6_000, buffer_size=60_000, eval_boards=50, eval_sims=32, eval_vs_past=0),
    "2p": dict(),
    # Bank and harbor trades only at first. Add offers between players later with `--set offers=2`.
    "3p": dict(players=3, offers=0, eval_boards=60, flat_margin=0.025),
    "4p": dict(players=4, offers=0, eval_boards=50, flat_margin=0.02),
    "mixed": dict(players=0),
}
# Cities & Knights: the same runs, to 13 points. Its games have about twice as many choices.
CK = dict(game="ck", target=13, temp_moves=30)
PRESETS |= {f"ck-{k}": {**PRESETS[k], **CK} for k in ("2p-quick", "2p", "3p", "4p")}

# Fixed by the network: kept from a checkpoint on resume.
ARCH_KEYS = ("blocks", "channels")


def load_config(preset: str, overrides: list[str] | None = None) -> dict:
    if preset not in PRESETS:
        raise SystemExit(f"unknown preset {preset!r}; choose from {sorted(PRESETS)}")
    cfg = {**COMMON, **PRESETS[preset], "preset": preset}
    apply_overrides(cfg, overrides or [])
    cfg["threads"] = cfg["threads"] or os.cpu_count() or 1
    return cfg


def apply_overrides(cfg: dict, overrides: list[str]) -> None:
    for item in overrides:
        k, eq, v = (part.strip() for part in item.partition("="))
        if not eq:
            raise SystemExit(f"--set expects key=value, got {item!r}")
        if k not in cfg:
            raise SystemExit(f"unknown setting {k!r}. Known: {sorted(cfg)}")
        kind = type(cfg[k])
        cfg[k] = int(float(v)) if kind is int else kind(v)


def pool_settings(cfg: dict) -> dict:
    """The settings that self-play and scoring share."""
    keys = ("game", "target", "max_turns", "offers", "cpuct", "fpu_reduction", "reuse_evals")
    return {**{k: cfg[k] for k in keys}, "n_threads": cfg["threads"]}
