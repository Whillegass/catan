# catan

A computer player for **Catan**, with or without the **Cities & Knights** expansion, that learns by playing itself: a Rust game and tree search, driven by
a PyTorch network. It is built like [quoridor-zero](https://github.com/Whillegass/quoridor-zero), with
changes for dice, hidden cards and more than two players.

```
core/      Rust (no dependencies): rules, what each player can know, batched search, baseline bots
           (Cities & Knights has its own rules in core/src/ck)
czero/     Python: bindings, network, self-play, training, scoring, benchmark
tests/     Python tests; the Rust tests are in core/tests
RULES.md   The exact rules played and where they come from; RULES-CK.md does the same for Cities & Knights
```

## How it works

* **Game.** The base game for 2, 3 or 4 players, on a new random board every time. Bank and harbor
  trades are ordinary moves. With 3 or 4 players there are also small offers between players (1 for 1,
  2 for 1, 1 for 2). Two players don't trade with each other.
* **What the network sees.** The board as a graph: 19 tiles, 54 corners and 72 edges, each with its own
  numbers. Then one vector per player, starting from the player to act, with empty seats marked, and one
  for the game as a whole.
* **Hidden cards.** A player's view holds only what they could really know. Every open gain, payment and
  trade is tracked, so with two players all resource cards are known. With more, a steal between two
  others leaves cards the view counts as unknown. Unplayed development cards show only as a number.
* **Network.** Messages pass along the graph, so a turned or mirrored board gets the same answers
  without extra training. It gives a score for each of the 318 moves and a win chance for each player.
  Initial placement has its own output on the same network.
* **Search.** Each simulation deals the unseen cards at random in a way that fits what the player knows,
  and rolls new dice. Choices are averaged over all the deals and rolls that the player choosing can't
  tell apart, so the search can't act on cards it shouldn't see. The tests swap hidden cards and check
  that nothing changes.
* **Training.** A new network first learns from games of the hand-written `greedy` player, which takes
  a minute or so (`bot_positions=0` starts from nothing instead). After that it only plays itself. A quarter of the moves get a full search and are learned from. The rest get a quick one,
  to finish more games. The win target mixes in some of the search's own estimate, because one game's
  result depends a lot on the dice.

## Cities & Knights

The expansion is a second game rather than an option of the first, because most of what the network sees and
may do is different: 985 moves instead of 318, eight kinds of card, 25 kinds of progress card, knights and
barbarians. Both games share the board, search, network design, training and scoring. A network
plays one game only, but a new one can start from the other's blocks, which know how the board connects:

```bash
.venv/bin/python -m czero.train --preset ck-2p                            # from nothing
.venv/bin/python -m czero.train --preset ck-2p --init runs/2p/latest.pt   # with the base game's blocks
```

Presets: `ck-2p-quick`, `ck-2p`, `ck-3p` and `ck-4p`. Everything below works the same for them. Positions
take twice the memory: a full buffer is about 2.8 GB.

## Set-up (Mac)

Needs [Rust](https://rustup.rs) and Python 3.10 or newer.

```bash
cargo build --release --manifest-path core/Cargo.toml
python3 -m venv .venv && .venv/bin/pip install numpy torch
.venv/bin/python tests/test_czero.py
```

## Training

```bash
caffeinate -is .venv/bin/python -m czero.train --preset 2p     # Ctrl-C to stop, rerun to resume
```

In a short test, starting from nothing levelled off near 18% wins against `greedy`. Learning from its
games first gave 45% within a minute, and about four more minutes of self-play took that to about 60%.

Presets: `2p-quick` (a few minutes, to check that it learns), `2p`, `3p`, `4p` and `mixed`. Change a
setting with `--set key=value`; [czero/config.py](czero/config.py) lists them. `--hours 8` stops cleanly
after that long. To start a 4-player run from a 2-player network:

```bash
.venv/bin/python -m czero.train --preset 4p --init runs/2p/latest.pt
```

This beats starting afresh: with a small search, a trained 2-player network already won 34% ± 2% of 400 games
against three `greedy` players (even is 25%), and a new network taught by 4-player bot games won 23% ± 2%.
The `3p` and `4p` presets trade only with the bank and harbors; add offers between players with
`--set offers=2`.

Progress goes to `runs/<run>/metrics.csv`. If `value_loss` falls well below
`value_loss_new` (the same loss on games not studied yet), the network is learning results by heart
instead of learning to judge positions. Lower `train_ratio` or `value_weight` if so. When scores against older versions stay flat, the learning
rate is cut to a third and the network from before the cut is kept (`auto_lr=0` turns this off).

## Scoring

```bash
.venv/bin/python -m czero.evaluate --ckpt runs/2p/latest.pt --opponent greedy --boards 200
```

One seat is the network and the others are the opponent. Every board is played once from each seat with
the same dice, so a lucky board or seat helps neither side. An equal player wins half the games with
two players, a third with three and a quarter with four.

`greedy` is a simple hand-written player: it settles where the dice odds are best and saves for the next
thing it can build. It wins every game against random moves.

## Speed

```bash
.venv/bin/python -m czero.bench                                      # network and self-play
cargo run --release --manifest-path core/Cargo.toml --bin cbench -- 4  # game rules only, 4 players
cargo run --release --manifest-path core/Cargo.toml --bin cbench -- 4 600 ck  # the same for Cities & Knights
```
