# SelfPlay Lab

**Search-guided self-play under limited compute.**

A reproducible reinforcement-learning laboratory for generalized k-in-a-row
games, combining a C++17 PUCT engine with batched PyTorch inference.
The agent learns from self-play outcomes and search visit distributions,
without expert move labels.

## Highlights

- Reference Python and native C++ search with parity tests.
- Residual policy/value CNN, replay buffer, symmetry augmentation and candidate promotion.
- Batched independent game trees, deterministic multiprocessing and resumable training.
- Exact minimax oracle on 3×3; tactical and paired-opening benchmarks on 5×5.
- Interactive local arena with live policy and search heatmaps.
- CI, portable checkpoints, experiment configurations and raw results.

## Demo in two minutes

Requires Python 3.10–3.12, with PyTorch available for your platform.

```sh
python -m pip install -r requirements-torch.txt
python -m selfplay.demo
```

Open [localhost:8765](http://127.0.0.1:8765). Play against the learned
CNN, rollout search, or policy-only agent. Inspect the network's estimated value,
search budget, inference time and move distributions.

The server is intended for local use, not public deployment.

## Architecture

```mermaid
flowchart LR
    A[Game states] --> B[C++ PUCT]
    B --> C[Batch leaf states]
    C --> D[PyTorch CNN]
    D --> B
    B --> E[Self-play targets]
    E --> F[Replay buffer]
    F --> G[AdamW training]
    G --> H[Promotion arena]
    H --> D
```

The network observes two binary planes, representing the current player's
stones and the opponent's stones. Its policy head predicts legal move
probabilities; its value head predicts the eventual outcome from the
current player's perspective. PUCT refines the policy using search, and
the resulting normalized visit counts become soft training targets.

## Results

### Strength at fixed computation budget

Seed 42; 1,280 self-play games; 15,120 positions. Independent paired opening
evaluation, 100 games per opponent and budget.

| Simulations per move | vs initial CNN | vs rollout MCTS |
|---:|---:|---:|
| 16 | 21% | 45% |
| 64 | 96% | 77.5% |
| 128 | 97% | 76.5% |

A draw contributes half a point. Equal simulation counts are not equal
wall-clock costs. The low-budget regression is deliberately documented.

### Native batched throughput

| Concurrent games | Python | C++ | Ratio |
|---:|---:|---:|---:|
| 4 | 13.56 games/s | 16.53 games/s | 1.22× |
| 16 | 23.29 games/s | 35.23 games/s | 1.51× |
| 32 | 28.63 games/s | 52.79 games/s | 1.84× |

Median of three trials; identical CNN weights, seeds and search budget.
Training examples matched exactly on the measured workload. CPU results
are host-specific. GPU execution is supported by the model but not measured.

## Train and reproduce

Build the optional native backend:

```sh
cmake -S native -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
python -m unittest discover -s tests -v
python -m selfplay.batch_train --backend native --size 5 --k 4 --iterations 20 --games 64 --simulations 64 --updates 70 --channels 16 --blocks 2 --game-batch 32 --gate-pairs 12 --temperature-moves 6 --output runs/native_gated
python -m selfplay.evaluate runs/native_gated/best.pt runs/native_gated/initial.pt --pairs 50 --budgets 16 64 128
```

For consistent CPU benchmarking set `OMP_NUM_THREADS=1` and
`OPENBLAS_NUM_THREADS=1` in your shell. On Windows PowerShell use
`$env:OMP_NUM_THREADS="1"` and `$env:OPENBLAS_NUM_THREADS="1"`.

Full training state is saved atomically to `training.pt`. Resume using
`--resume runs/native_gated/training.pt` and a larger total iteration count.
Model weights, optimizer, replay data, RNGs and promoted champion are restored.

Docker recipe (requires Docker installed):

```sh
docker build -t selfplay-lab .
docker run --rm -p 127.0.0.1:8765:8765 selfplay-lab
```

## Project layout

| Path | Purpose |
|---|---|
| `native/` | C++17 PUCT and batched search |
| `selfplay/` | Python reference, models, training, evaluation and server |
| `tests/` | Correctness, parity, checkpoint and integration tests |
| `experiments/` | Raw metrics, configurations and compact model checkpoints |
| `docs/` | Technical design and experiment history |

Read [technical design](docs/design.md) and [experiment history](docs/experiment-history.md).

## Limitations

This is a research prototype, not a state-of-the-art Gomoku solver.
The main strength evidence concerns 5×5 connect four. The search is not
guaranteed to find optimal moves, and the value estimate is not calibrated.
Game openings can overlap training experience; results do not establish
out-of-distribution generalization. Low-budget robustness and larger board
strength require further work.

### Replication and approximate latency matching

The second independent training seed (123) used the same training budget
and generated 16,164 positions. Scores at 64 simulations:

| Training seed | vs initial CNN | vs rollout MCTS |
|---:|---:|---:|
| 42 | 96% | 77.5% |
| 123 | 94% | 80% |

Both seeds show a low-budget regression (16 simulations), so the finding
is not limited to a single initialization. Two seeds are still insufficient
for a precise estimate of training variance.

Approximate single-position latency calibration matched CNN PUCT at 64
simulations (23.36 ms median) to rollout MCTS at 256 (19.20 ms median).
The CNN scored 67.5% across 60 paired-opening games. This is not strictly
equal compute or a hard time limit; calibration ran with concurrent work
on the same host and the CNN had a roughly 22% larger median latency.

A 9×9 connect-five smoke run generated 48 games and 1,493 positions,
verifying execution on a larger action space; it does not establish
playing strength.

Raw results: [seed 42](experiments/native_gated),
[seed 123](experiments/replication), [latency calibration](experiments/compute_eval.json),
[9×9 smoke run](experiments/9x9_smoke).

Reproduce the second run by adding `--seed 123` to the training command
above and changing the output directory. Run `python -m selfplay.compute_eval`
for the approximate latency comparison.
