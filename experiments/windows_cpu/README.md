# Windows CPU training, 2026-12-05

This run continues the original SelfPlay Lab v1.2 repository. The Intel GPU
driver was not changed. GPU results are unavailable on this host; all results
below use PyTorch 2.15.0+cpu, Python 3.14 and the native MinGW C++ backend.

## Training and resume

5x5 connect-four, seed 42, 16 channels, two residual blocks, FP32,
64 simulations per move, 64 games and 70 updates per iteration,
game batch 32, training batch 64, eight paired openings for promotion.

Completed 20 iterations: **1,280 games and 15,112 positions**.
The run stopped after iteration 10 and resumed from `training.pt` to 20.
Final training loss was 2.454 (first iteration: 3.512). The best model was
promoted at iteration 19; iteration 20 did not pass the gate.
Loss and promotion matches are training diagnostics, not independent strength
estimates. The full replay/optimizer/RNG checkpoint stays in the ignored
`runs/windows_cpu/training.pt` (about 21 MB). Compact initial/best models,
configuration and per-iteration metrics are committed beside this file.

```powershell
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
python -m selfplay.batch_train --backend native --device cpu --size 5 --k 4 --iterations 10 --games 64 --simulations 64 --updates 70 --channels 16 --blocks 2 --game-batch 32 --gate-pairs 8 --temperature-moves 6 --seed 42 --output runs/windows_cpu
python -m selfplay.batch_train --backend native --device cpu --size 5 --k 4 --iterations 20 --games 64 --simulations 64 --updates 70 --channels 16 --blocks 2 --game-batch 32 --gate-pairs 8 --temperature-moves 6 --seed 42 --output runs/windows_cpu --resume runs/windows_cpu/training.pt
```

Use a new output directory to reproduce without replacing this run's artifacts.
To continue it, use the second command with a larger total iteration count.

## Independent paired-opening evaluation

Seed 98321, 25 paired openings (50 games per opponent/budget), 200 games total.
A draw counts as half a point. These are equal simulation counts, not equal
wall-clock costs. One training seed and a small set of openings limit the claim.

| Simulations/move | Against initial CNN | Against rollout MCTS |
| --- | ---: | ---: |
| 16 | 32% (16 wins / 34 losses) | 52% (26 / 24) |
| 64 | 98% (49 / 1) | 86% (43 / 7) |

The learned policy regresses at the smaller search budget. Use 64 simulations
for this checkpoint; the experiment does not establish strength on other boards.

```powershell
python -m selfplay.evaluate experiments/windows_cpu/best.pt experiments/windows_cpu/initial.pt --pairs 25 --budgets 16 64 --seed 98321 --output experiments/windows_cpu/evaluation.json
```

## Matched-time tournament

Soft 25 ms target per move, seed 91283, 16 paired openings per matchup.
One indivisible simulation may exceed the deadline. The tournament also
includes a rollout-vs-alpha-beta matchup; see the full JSON for all results.

| Opponent | CNN score | Paired bootstrap 95% interval | CNN / opponent median ms |
| --- | ---: | ---: | ---: |
| Rollout MCTS | 67.19% | 53.13–81.25% | 25.37 / 25.16 |
| Alpha-beta | 9.38% | 1.56–18.75% | 25.38 / 25.37 |

Alpha-beta remains substantially stronger. This is a working self-play
experiment, not a claim that the learned agent is the strongest game solver.
Timings and timed-search outcomes depend on host load.

```powershell
python -m selfplay.tournament --models experiments/windows_cpu/best.pt --time-ms 25 --pairs 16 --output experiments/windows_cpu/timed_tournament.json
```

## Throughput and validation

Synchronized benchmark, three measurements after warm-up, one CPU thread:

| Workload | Median |
| --- | ---: |
| Inference, batch 1 | 0.900 ms |
| Inference, batch 16 | 3.414 ms |
| Inference, batch 64 | 3.845 ms |
| Training update, batch 64 | 14.108 ms |
| 16 self-play games at 16 simulations | 0.527 s (30.38 games/s) |

The benchmark ran before training. Full raw timings are in `benchmark.json`.
All 41 tests passed, including C++ parity and checkpoint continuation, and
Ruff lint/format checks passed. CPU launcher smoke completed successfully.
Explicit XPU launch returned a clear unavailable-device error with the
unchanged driver; CUDA/XPU kernels and XPU checkpoint resume remain unverified
on hardware. See `docs/windows-xpu.md` for the separate XPU environment setup.
