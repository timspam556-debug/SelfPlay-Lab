# SelfPlay Lab

**Search-guided self-play under limited compute.**

A reproducible reinforcement-learning laboratory for generalized k-in-a-row
games, combining a C++17 PUCT engine with batched PyTorch inference.
The agent learns from self-play outcomes and search visit distributions,
without expert move labels.

## Engineering highlights

- **Batch search without changing tree semantics.** To reduce Python overhead
  and neural inference calls, C++ owns independent PUCT trees and advances each
  one simulation at a time; a C ABI batches their pending leaves for the same
  PyTorch evaluator. This avoids virtual loss and stale statistics within a
  tree. [Native engine](native/search.cpp) · [Python reference](selfplay/batched.py) ·
  [Parity tests](tests/test_native.py). All nine paired runs produced identical
  training-example arrays; at 32 concurrent games, median generation throughput
  was 35.32 vs 16.24 games/s (2.17×) on a shared CPU VM. This is a fixed-workload
  result, not a single-game latency or end-to-end training claim.
  [Raw measurements and reproduction](experiments/portfolio_cpu/README.md).
- **Learning targets stay consistent with game rules.** PUCT visit distributions
  supervise the policy, while terminal outcomes supervise the value from the
  active player's perspective. Illegal moves are masked; rotations and
  reflections transform the input, legal mask and target together. No oracle
  move labels are used for training.
  [Target generation](selfplay/batch_train.py) · [Alignment test](tests/test_augment.py) ·
  [NumPy learner](selfplay/model.py) · [PyTorch learner](selfplay/torch_model.py).
  Exact 3×3 oracle optimal-move accuracy rose
  from 73% to 88% at 32 simulations in one historical NumPy training run;
  this is not an isolated augmentation ablation or a held-out result.
  [Experiment history](docs/experiment-history.md).
- **Promotion based on play, not just training loss.** When gated training
  is enabled, a frozen champion generates data; a candidate is promoted only
  after meeting a
  configurable score threshold on paired openings with swapped colors.
  [Training loop](selfplay/batch_train.py) · [Promotion arena](selfplay/gate.py).
  A separate 144-game checkpoint study exposed the budget trade-off: against
  its initial CNN, the seed-42 checkpoint scored 20.83% at 16 simulations but
  100% on the 12 sampled opening pairs at 64 simulations. Small-sample
  promotion is a heuristic, not a guarantee of stronger play.
  [Paired evaluation and limitations](experiments/portfolio_cpu/README.md#fixed-budget-paired-evaluation).

## Project status

The latest Windows CPU run completed 20 training iterations (1,280 games).
The [test suite](tests) covers native search parity, checkpoint resume and
the tactical evaluator on all 4,520 reachable live 3×3 boards.

| Backend | Validation status |
| --- | --- |
| CPU | Training, checkpoint resume, benchmarks and evaluation completed |
| CUDA | Device selection implemented; GPU execution not validated in this run |
| Intel XPU | Separate PyTorch build installed; execution blocked by the current driver |

The agent still loses to alpha-beta under matched time and regresses with
small search budgets. See [latest CPU results](experiments/windows_cpu/README.md)
and the [Windows/XPU setup guide](docs/windows-xpu.md).

[Quick start](#quick-start) · [Results](#results) ·
[Training](#train-and-reproduce) · [Technical design](docs/design.md) ·
[License](#license)

## Highlights

- Reference Python and native C++ search with parity tests.
- Residual policy/value CNN, replay buffer, symmetry augmentation and candidate promotion.
- Batched independent game trees, deterministic multiprocessing and resumable training.
- Exact minimax oracle on 3×3; tactical and paired-opening benchmarks on 5×5.
- Interactive local arena with live policy and search heatmaps.
- CI, portable checkpoints, experiment configurations and raw results.

## Quick start

Requires Python 3.10 or later, with a compatible PyTorch build for your
Python version and platform. CI is configured for Python 3.12; local Windows
CPU validation used Python 3.14. For Windows native compilation and isolated
XPU installation, follow the [platform guide](docs/windows-xpu.md).

```sh
git clone https://github.com/timspam556-debug/SelfPlay-Lab.git
cd SelfPlay-Lab
python -m pip install -r requirements-torch.txt
python -m selfplay.demo
```

Open [localhost:8765](http://127.0.0.1:8765). Choose **CNN + tactical PUCT**
to try forcing-line evaluation. A direct win or block is labeled next to the
recommended move and has no simulated visits. The value and raw policy still
come from the original network. The default agent remains the trained CNN
with ordinary PUCT.

The default demo uses the original checkpoint in `experiments/native_gated`.
To select the latest Windows CPU checkpoint:

```sh
python -m selfplay.demo --model experiments/windows_cpu/best.pt
```

The server is intended for local use, not public deployment.

For the CNN and rollout search modes, the arena shows integer root visit
counts alongside the normalized distribution; the value remains the raw CNN
estimate for the side to move. The policy-only and alpha-beta modes do not
report simulated visit counts. New game can reset the board while analysis
is outstanding; replies from the previous game are ignored.

Optional lightweight JavaScript state-machine check (Node.js 18+): start the
server above, then run `node scripts/check_arena.js http://127.0.0.1:8765`
from the repository root. This checks actual checkpoint HTTP inference,
terminal/occupied cells, side switching, and stale responses without a real
browser; visual layout is not covered.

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

### Does looking past forced blocks help?

The [forcing-line experiment](experiments/forcing_lines/README.md) held the
network and root tactics fixed. At 32 simulations, checking threats inside
PUCT scored 64.79% over 1,200 games covering all 600 two-move openings on 5×5
with colors swapped. The median time for a batch of those openings rose from
1.51 to 1.97 seconds. Under a soft 5 ms search budget, the extended agent
scored 54.38% and 52.38% in two runs on the same sampled openings.

On 3×3, the same change corrected 129 move choices and regressed one at 32
simulations over 467 positions with a meaningful decision and no root tactic.
The report includes both examples, raw outcomes and reproduction commands.

### Earlier training experiments

The figure and original tables below describe the earlier experiments.
The separate [Windows CPU report](experiments/windows_cpu/README.md) contains
the newer run, its configuration, raw measurements and evaluation commands.
Do not combine scores across runs: their promotion/evaluation budgets differ.

![Learning curves and strength across search budgets](docs/results.svg)

Regenerate with `python -m pip install matplotlib` and `python scripts/plot_results.py`.

### Original run: fixed simulation budget

Seed 42; 1,280 self-play games; 15,120 positions. Independent paired opening
evaluation, 100 games per opponent and budget.

| Simulations per move | vs initial CNN | vs rollout MCTS |
|---:|---:|---:|
| 16 | 21% | 45% |
| 64 | 96% | 77.5% |
| 128 | 97% | 76.5% |

A draw contributes half a point. Equal simulation counts are not equal
wall-clock costs. The low-budget regression is deliberately documented.

### Original run: native batched throughput

| Concurrent games | Python | C++ | Ratio |
|---:|---:|---:|---:|
| 4 | 13.56 games/s | 16.53 games/s | 1.22× |
| 16 | 23.29 games/s | 35.23 games/s | 1.51× |
| 32 | 28.63 games/s | 52.79 games/s | 1.84× |

Median of three trials; identical CNN weights, seeds and search budget.
Training examples matched exactly on the measured workload. CPU results
are host-specific. CUDA/XPU device support is implemented but has not been
validated on GPU hardware in this project.

A separate [26 December CPU replication](experiments/portfolio_cpu/README.md)
recorded all 18 warmed, interleaved runs: at batch 32, Python 16.24 games/s
versus native 35.32 games/s (2.17× median ratio). All paired training-example
arrays matched exactly. Results are descriptive and host-specific; the batch-4
ranges overlap.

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

A separate [paired evaluation of the seed-42 checkpoint](experiments/portfolio_cpu/README.md#fixed-budget-paired-evaluation)
records 144 complete games from 12 common paired openings at budgets 16, 64
and 128. It reproduces the low-budget weakness, includes opening-pair bootstrap
intervals, and analyzes a missed winning move. No new training was conducted.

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

## Review follow-up

The stronger baseline now includes iterative-deepening alpha-beta, threat
evaluation, Zobrist-keyed transpositions and move ordering. In a small
16-game comparison, the original trained CNN scored only 12.5% against
alpha-beta (25 ms target; actual median 25.19 ms vs CNN 22.95 ms).
The result motivates stronger search rather than claims of optimal play.
The tournament tool reports paired bootstrap intervals and latency
percentiles. Its timing is host-dependent and the time target is soft.

The tournament reads `size` and `k` (the winning line length) from the
`config.json` next to each checkpoint. It checks the board size against the
weights and rejects incompatible rules before play. For a checkpoint copied
without its training configuration, supply the original line length with
`--k`. An explicit value must agree with every available training config.
The output JSON records the resolved `config.size` and `config.k`.

```sh
python -m selfplay.tournament --models experiments/native_gated/best.pt experiments/mixed/best.pt --pairs 8 --budget 64 --alpha-ms 25
```

A pilot mixed-budget experiment (16/32/64/128) and fixed-budget control
(60 simulations) each generated 256 games. The mixed model scored
48.5%, 30%, 22.5% and 24% against the fixed model at 16, 32, 64
and 128 simulations respectively. Actual self-play work differed:
245,856 versus 175,860 simulations because game lengths differed.
This is **not a controlled equal-total-compute comparison**, and the
pilot does not establish an advantage for mixing budgets. The comparison
JSON uses the legacy label "initial" for the supplied fixed checkpoint.

A larger 9×9 connect-five CPU run generated 144 games and 4,691
positions. No candidate passed the promotion gate; the best checkpoint
remained the initial network. Larger action spaces require substantially
more search and training, ideally on GPU. Use the same training command
with `--size 9 --k 5 --device cuda` on a CUDA-capable host.

Artifacts: [mixed](experiments/mixed), [fixed](experiments/fixed60),
[tournament](experiments/tournament.json), [larger board](experiments/9x9_extended).
The local arena now includes alpha-beta and uses native search when built.
The optional [tactical evaluator](selfplay/tactical.py) uses game rules during
inference. The original training and evaluation runs below did not use it.

### Matched wall-clock tournament

Each agent received the same soft 25 ms target per move, with 16 paired
openings (32 games per matchup). The native PUCT tree stays intact until
its deadline; one indivisible simulation may overrun the target.

| Opponent | CNN score | Paired bootstrap 95% interval | CNN / opponent median ms |
|---|---:|---:|---:|
| Rollout MCTS | 53.1% | 37.5–68.8% | 25.24 / 25.11 |
| Alpha-beta | 18.8% | 7.8–31.3% | 25.27 / 25.18 |

The interval against rollout includes 50%; superiority under equal time
is not established. Alpha-beta remains clearly stronger on this setup.

```sh
python -m selfplay.tournament --time-ms 25 --pairs 16 --output experiments/timed_tournament.json
```

See [raw results](experiments/timed_tournament.json).

### Longer GPU experiments

After building the native library and installing CUDA- or XPU-enabled PyTorch:

```sh
python scripts/train_gpu.py --preset 5x5 --output runs/gpu_5x5
python scripts/train_gpu.py --preset 9x9 --output runs/gpu_9x9
python scripts/train_gpu.py --preset 9x9 --output runs/gpu_9x9 --resume runs/gpu_9x9/training.pt --iterations 200
```

These are proposed training budgets, not measured GPU results. The accelerator
is checked before launching; select Intel Arc with `--device xpu`.
The launcher can be verified on CPU using
`python scripts/train_gpu.py --preset smoke --output runs/release_smoke`.

### Windows and Intel Arc

CPU, CUDA and Intel XPU are selectable with `--device`; see the
[Windows/XPU guide](docs/windows-xpu.md) for isolated installation,
Windows native builds, synchronized benchmarks and current local limitations.

CPU training completed for 20 iterations (1,280 games), with a tested
checkpoint resume and independent fixed-budget and matched-time evaluations.
See [Windows CPU results](experiments/windows_cpu/README.md). At 64 simulations
the checkpoint scored 98% against its initial network and 86% against rollout
MCTS over 50 games each. Low-budget regression and the loss to alpha-beta
under matched time are documented alongside these results.

## License

Project code and bundled model checkpoints are available under the
[MIT License](LICENSE). Third-party dependencies retain their own licenses.
