# What does the network miss at a small search budget?

Suppose a leaf has exactly one move that stops a loss next turn. Asking the
network to value the position *after* that reply may be more informative than
asking it to recognize the forced move. This experiment changes the evaluator
and keeps the trained weights and PUCT implementation fixed.

[ThreatEvaluator](../../selfplay/tactical.py) scans winning lines for empty
squares that would complete them. It checks for a win first. Two **distinct**
opponent winning squares imply a loss, even if several lines share an endpoint.
A unique threat forces a block. The evaluator follows blocks until the game
ends, a decisive tactic appears, or the position becomes quiet. It sends only
quiet boards to the network and converts values back to the original player's
perspective. A forced first move gets all prior mass. PUCT can still visit a
zero-prior edge. These extensions do not add visits to the search tree.

Both agents take immediate wins and forced blocks at the root. When multiple
wins are available they choose the lowest index. Only the challenger extends
lines inside search. Neither agent receives minimax labels during play.

## All 600 ordered two-move openings on 5×5

Each opening was played twice with the agents switching colors. A win scores
one point and a draw scores half. Both sides used the same Windows CPU
checkpoint and native search. The CSV files contain zero-based opening cells
in row-major order and the challenger's outcomes as X and O (+1, 0, −1).

| Simulations | Wins | Draws | Losses | Challenger score | Median batch time, root / extended |
|---:|---:|---:|---:|---:|---:|
| [8](pairs-8.csv) | 594 | 50 | 556 | 51.58% | 251 / 337 ms |
| [16](pairs-16.csv) | 643 | 76 | 481 | 56.75% | 570 / 804 ms |
| [32](pairs-32.csv) | 675 | 205 | 320 | 64.79% | 1,506 / 1,971 ms |

The times measure one search batch of 600 opening positions. Each agent warmed
up once, then ran six times in alternating order. The extra line scans increased
median batch time by 31–41%. At 32 simulations the challenger sent fewer
positions to the network over the games (148,605 versus 189,160), but Python
still examined each leaf. The two sides can also face different numbers of
decisions. [Summary, raw timings, versions and checkpoint hashes](summary.json).

## Same soft time budget on 5×5

The single-board CPU tournament used a 5 ms target for native search, including
the evaluator. The clock is checked between simulations. Root checks and
Python overhead also contribute to measured decision time. Forced moves return
immediately. The fixed simulation cap in the saved configuration is ignored
when a time target is set.

| Run | W / D / L | Score | Paired bootstrap 95% | Median decision, extended / root |
|---|---:|---:|---:|---:|
| [First](timed.json) | 213 / 9 / 178 | 54.38% | 52.13–56.75% | 5.38 / 5.51 ms |
| [Repeat](timed_repeat.json) | 207 / 5 / 188 | 52.38% | 50.13–54.75% | 5.35 / 5.47 ms |

Both runs used the same 200 sampled opening pairs, with replacement. The
intervals resample pairs within a run. They do not capture variation across
machines, training seeds or repeated timing runs. The first run overlapped
part of the batch benchmark. The repeat ran separately. The modest lead under
a clock warrants a larger time-controlled study before changing defaults.

## Where did the moves change on 3×3?

The exact solver labels every legal move on a separate, smaller game. Of
4,520 reachable live boards, 467 have no root shortcut and at least one
suboptimal move. Rotations count separately. Both variants use the same
augmented NumPy checkpoint on these boards.

| Simulations | Root correct | Extended correct | Corrected | Regressed |
|---:|---:|---:|---:|---:|
| 8 | 255 / 467 | 346 / 467 | 107 | 16 |
| 16 | 278 / 467 | 421 / 467 | 151 | 8 |
| 32 | 333 / 467 | 461 / 467 | 129 | 1 |

Two positions at 32 simulations illustrate the difference. Cell 0 is the
top left, cell 4 the center, and cell 8 the bottom right.

- After moves `8, 7, 3, 5`, X can play 0 to threaten both 4 and 6. The baseline
  gave 18 visits to 4, which draws with best play. The extension gave 16 visits
  to 0 and found the unique winning move.
- After `0, 8`, X wins with 2 or 6. The baseline chose 6 with 12 visits. The
  extension chose 4 with 13 visits and allowed a draw. Neither side has an
  immediate threat at the root.

The [exhaustive test](../../tests/test_tactical.py) replaces the network with
an exact evaluator on quiet leaves. It checks value preservation and optimal
prior support on every live 3×3 board. The neural results above still depend on
the checkpoint, the budget and the remaining quiet positions.

## Reproduce

From the repository root, install the PyTorch dependencies, build the native
backend and set `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS` and `MKL_NUM_THREADS`
to 1. The recorded runs used Windows x64, MinGW GCC 16.2.0 and CPU PyTorch.
Use a fresh output directory for each study.

```sh
cmake -S native -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
python -m scripts.evaluate_threats --output runs/forcing_lines
python -m selfplay.tournament --compare-threats --models experiments/windows_cpu/best.pt --time-ms 5 --pairs 200 --seed 91283 --output runs/forcing_lines/timed.json
python -m selfplay.tournament --compare-threats --models experiments/windows_cpu/best.pt --time-ms 5 --pairs 200 --seed 91283 --output runs/forcing_lines/timed_repeat.json
```

The [fixed-budget runner](../../scripts/evaluate_threats.py) produced identical
per-opening outcomes in two local runs. Wall-clock scores can vary. The study
covers one checkpoint per board size and makes no comparison to alpha-beta.
