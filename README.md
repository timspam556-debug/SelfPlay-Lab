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

Training smoke experiment and checkpoints: [experiments/smoke](experiments/smoke).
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

Recorded artifacts: [oracle benchmark](experiments/oracle_augmented.json),
[paired tournament](experiments/duel.json), [training run](experiments/augmented).
Latency values are specific to the measurement host.
