# SelfPlay Lab

An experimental platform for studying search-guided self-play under limited computational budgets. The first milestone implements a generalized k-in-a-row environment and a dependency-light AlphaZero-style reference learner, not a full-scale reproduction of AlphaZero.

## Quick start

Requires Python 3.10+.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m selfplay.arena --size 5 --k 4 --games 20 --simulations 64 --seed 42
python -m selfplay.train --iterations 3 --games 16 --updates 40 --eval-games 40 --output runs/smoke
```

## Architecture

- Immutable environment: legal moves, terminal outcomes, arbitrary board size and winning line length.
- Search: negamax with alpha-beta pruning, random-rollout MCTS and PUCT with policy/value evaluation.
- Learner: two-plane input from the active player's perspective, shared MLP, masked policy softmax and value head; explicit NumPy gradients.
- Self-play: root Dirichlet exploration, visit-count targets, terminal outcomes, bounded replay buffer, mini-batch SGD.
- Evaluation: balanced colors and seeded random baseline; JSON configurations and metrics.
- Checkpoints: portable NPZ weights (inference only; full training resume is not implemented).

## Initial results

Random-rollout MCTS with 64 simulations per move, 20 games, seed 42:

| Environment | Wins | Draws | Losses |
|---|---:|---:|---:|
| 3×3, connect 3 | 18 | 2 | 0 |
| 5×5, connect 4 | 18 | 0 | 2 |

Training smoke experiment and checkpoints: [experiments/smoke](../experiments/smoke).
This small experiment validates end-to-end execution, not a statistically reliable improvement. The random baseline is weak, and repeated evaluation on the same seed is not an independent test.

## Next milestones

1. Add stronger tactical benchmarks and paired-seed evaluations across fixed budgets, with confidence intervals.
2. Port the model to PyTorch (residual convolutional policy/value network), compare against reference gradients.
3. Implement a C++ engine/search backend with parity tests and performance benchmarks.
4. Add batched inference, parallel self-play, resumable checkpoints and model-versus-model tournaments.
5. Study the quality/latency trade-off and publish reproducible results and an interactive analysis UI.

No claims of state-of-the-art performance are made.

## Milestone 2: exact-oracle evaluation

The 3×3 environment admits an exact minimax oracle. We independently sample
200 unique nonterminal positions where at least one legal move is suboptimal.
Accuracy measures whether the chosen move preserves the optimal game-theoretic
value, not whether it matches a particular move. Positions may overlap with
self-play experience; this is not a strict held-out dataset.

The augmented run uses 20 iterations, 48 games per iteration, 64 simulations
per move, 100 SGD updates per iteration and random dihedral symmetry transforms.
No oracle labels are used in training.

| Agent | 8 simulations | 32 simulations | 128 simulations |
|---|---:|---:|---:|
| Rollout MCTS | 59.5% | 81.5% | 95.0% |
| Initial neural PUCT | 53.5% | 73.0% | 85.5% |
| Trained neural PUCT | 70.0% | 88.0% | 96.0% |

Policy-only accuracy: 35.0% before training and 56.0% afterward.
In a 200-game paired-opening match at 32 simulations per move, the trained
model scored 64.75% (85 wins, 89 draws, 26 losses; paired bootstrap
95% interval 61.0–68.5%). This is one training seed on a tiny environment,
not evidence of generalization to larger games. Oracle Wilson intervals
are descriptive and do not account for correlations between positions.

Reproduce:

```sh
python -m selfplay.train --augment --iterations 20 --games 48 --updates 100 --simulations 64 --eval-games 20 --output runs/augmented
python -m selfplay.benchmark --models runs/augmented/initial.npz runs/augmented/latest.npz --output runs/augmented/oracle.json
python -m selfplay.duel runs/augmented/latest.npz runs/augmented/initial.npz --pairs 100 --budget 32 --output runs/augmented/duel.json
```

Recorded artifacts: [oracle benchmark](../experiments/oracle_augmented.json),
[paired tournament](../experiments/duel.json), [training run](../experiments/augmented).
Latency values are specific to the measurement host.

## Milestone 3: native search and deterministic parallel self-play

The optional C++17 backend implements board transitions, terminal detection,
PUCT selection, expansion and backup. A C ABI connects it to Python via
ctypes; the policy/value evaluator remains interchangeable. Tests compare
complete visit distributions against the reference backend, including
root exploration noise and random rollouts.

Build and run:

```sh
cmake -S native -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
python -m unittest discover -s tests -v
python -m selfplay.performance
python -m selfplay.train --backend native --workers 2 --size 5 --k 4 --iterations 2 --games 16 --simulations 32 --updates 20 --eval-games 10 --augment --output runs/native_parallel
```

On Linux without CMake, build using
`mkdir -p build && g++ -std=c++17 -O3 -shared -fPIC native/search.cpp -o build/libselfplay_native.so`.
For benchmarking on Linux, set `OPENBLAS_NUM_THREADS=1` before running.

| Board | Simulations | Python median | C++ median | Speedup |
|---|---:|---:|---:|---:|
| 3×3 | 32 | 1.20 ms | 0.71 ms | 1.69× |
| 3×3 | 128 | 3.07 ms | 1.09 ms | 2.80× |
| 5×5 | 128 | 8.38 ms | 4.06 ms | 2.06× |
| 9×9 | 128 | 16.90 ms | 6.52 ms | 2.59× |

Each configuration has 90 timings per backend on the same positions and
weights. Visit distributions were checked before timing; hardware results
are not universal. See [raw performance results](../experiments/native_performance.json).

Parallel self-play uses spawned worker processes, fixed per-game seeds,
and iteration-local model snapshots. Results are returned in seed order,
so worker count does not change the generated training data. A 5×5 training
smoke run verifies the integrated native/parallel path; no claim of
improved playing strength on this board is made.
The current implementation transfers model weights to each task; batched
GPU inference and shared-memory model snapshots remain future work.

## Milestone 4: residual CNN and batched self-play

Install the optional PyTorch dependency (CPU or CUDA build as appropriate).
The batch backend interleaves independent search trees, evaluating one leaf
per unfinished tree in a single network call. It does not batch leaves
within a single tree or use the native C++ search yet.

```sh
pip install -r requirements-torch.txt
python -m selfplay.batch_train --size 5 --k 4 --iterations 8 --games 32 --simulations 32 --updates 50 --channels 16 --blocks 2 --game-batch 16 --output runs/torch_5x5
python -m selfplay.batch_benchmark runs/torch_5x5/initial.pt runs/torch_5x5/latest.pt
python -m selfplay.duel runs/torch_5x5/latest.pt runs/torch_5x5/initial.pt --k 4 --pairs 30 --budget 16 --output runs/torch_5x5/duel.json
```

On CPU (PyTorch 2.5.1, one OpenMP thread), the same 16-game workload
generated 203 positions in each configuration:

| Parallel game batch | Games/s |
|---:|---:|
| 1 | 11.47 |
| 4 | 17.93 |
| 16 | 32.37 |

The observed throughput gain was 2.82×. This is a single timed trial, not
a GPU benchmark. CUDA support is available but untested here.

**Negative result:** after 256 self-play games, the CNN improved policy-only
tactical accuracy from 17% to 26%, but at 32 simulations accuracy declined
from 83% to 77%. In 60 paired-opening games at 16 simulations it won 13 and
lost 47 (21.7% score). Lower training loss does not imply stronger play.
The tactical benchmark tests immediate wins and unique blocks, not optimal
long-term strategy. Raw results and both checkpoints are retained.

The training interface now supports an optional candidate-promotion gate
(`--gate-pairs 8 --gate-threshold .55`) and greedy move selection after a
configurable number of exploratory moves (`--temperature-moves 6`).
The best checkpoint is replaced only when the candidate meets the
configured arena score threshold; small gates are screening tests, not
statistical proof. Candidate training continues even when promotion fails.

A three-iteration gated smoke run (96 games) rejected the first candidate
(8/16 points) and promoted the next two (9/16 each). This confirms the
selection mechanism operates; it does not establish out-of-sample improvement.
See [gated run](../experiments/gated).

## Milestone 5: native batched search and resumable training

The native C++ backend now advances independent trees in lockstep and sends
all pending leaves through one Python callback. Use `--backend native` in
`selfplay.batch_train`. The separate Python backend is retained as a reference.

| Concurrent games | Python (games/s) | Native (games/s) | Speedup |
|---:|---:|---:|---:|
| 4 | 13.56 | 16.53 | 1.22× |
| 16 | 23.29 | 35.23 | 1.51× |
| 32 | 28.63 | 52.79 | 1.84× |

Median of three runs, same CNN weights, seeds and 32 simulations per move.
All generated state, policy and value targets matched exactly in this workload.
See `python -m selfplay.batch_perf` and [raw measurements](../experiments/native_batch.json).

PyTorch training now atomically saves a full training state to
`runs/<run>/training.pt`, including optimizer, replay buffer, RNG state,
champion and iteration history. Resume with the same settings and a larger
total iteration count, for example:

```sh
python -m selfplay.batch_train --backend native --iterations 2 --output runs/resume
python -m selfplay.batch_train --backend native --iterations 4 --output runs/resume --resume runs/resume/training.pt
```

CPU continuation was verified against uninterrupted training with exact
parameter equality. GPU determinism depends on the device and operations;
it has not been verified. Full training checkpoints can be large and are
not included in the repository.

### Longer native CNN training run

A single-seed, 20-iteration experiment generated 1,280 games and 15,120
positions at 64 simulations per move, using candidate promotion and six
exploratory moves. The best checkpoint was promoted at iteration 18.
Independent evaluation used 50 paired random openings per configuration,
distinct from promotion seeds (not a guaranteed disjoint position set).

| Simulations | Score vs initial CNN | Score vs rollout MCTS |
|---:|---:|---:|
| 16 | 21% | 45% |
| 64 | 96% | 77.5% |
| 128 | 97% | 76.5% |

Score counts a draw as half a point. This establishes improvement in
this run at the training search budget, but highlights a substantial
low-budget regression. Simulation counts are matched, not wall-clock
time; rollout and CNN evaluations have different costs. Multiple training
seeds and larger boards are needed before broader conclusions.

```sh
python -m selfplay.batch_train --backend native --size 5 --k 4 --iterations 20 --games 64 --simulations 64 --updates 70 --channels 16 --blocks 2 --game-batch 32 --gate-pairs 12 --temperature-moves 6 --output runs/native_gated
python -m selfplay.evaluate runs/native_gated/best.pt runs/native_gated/initial.pt --pairs 50 --budgets 16 64 128
```

Artifacts: [native gated run](../experiments/native_gated).
