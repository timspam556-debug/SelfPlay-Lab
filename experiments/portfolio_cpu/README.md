# CPU throughput replication (26 December 2026)

Independent rerun of the historical `native_batch.json` workload, on source
`2872846c91079f79ceaec3945cf81354365b6bec`. The historical results remain unchanged.

| Concurrent games | Python median games/s (range) | C++ median games/s (range) | Median ratio |
|---:|---:|---:|---:|
| 4 | 12.14 (10.98–12.59) | 12.97 (8.22–13.03) | 1.07× |
| 16 | 12.98 (12.93–19.27) | 25.29 (22.57–29.52) | 1.95× |
| 32 | 16.24 (15.02–16.60) | 35.32 (32.60–37.58) | 2.17× |

All 18 timed runs completed. Exact per-game training-example array comparisons
passed for all nine pairs; trajectory digests also agree across repetitions
at each batch size. Each backend receives the same model, game seeds and 32
simulations per move, with a full generation warmup before measuring. Order
alternates per repetition and batch. No timed run was discarded. These are
short, descriptive measurements on a shared cloud VM; the batch-4 ranges
overlap and the result does not establish a general speed advantage. This
compares two search implementations sharing the same CPU neural evaluator,
not native inference or end-to-end training performance.

Environment: AMD EPYC 9V74, nine visible logical CPUs; Python 3.12.16,
PyTorch 2.9.1+cpu, NumPy 2.5.5; CMake 4.5.1, GCC 14.2.0 Release
(`-O3 -DNDEBUG -fPIC`), one Torch intra-op/inter-op thread. The measurement
workspace was not a dedicated physical host.

Raw results including individual times and checkpoint SHA-256:
[native_batch.json](native_batch.json).

Reproduce from repository root in an isolated environment:

```sh
python -m pip install numpy==2.5.5
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
cmake -S native -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
python -m unittest discover -s tests -p test_native.py -v
python -m unittest discover -s tests -p test_batched.py -v
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m scripts.reproduce_native_benchmark --output runs_native_new.json
```

The native and batched test files passed 7/7 and 2/2 respectively before the
benchmark. The output path must not already exist. To reproduce the recorded
checkpoint, keep the default `experiments/torch_5x5/latest.pt`. Different hosts
and dependency versions may produce different timings and numerical results.

## Fixed-budget paired evaluation

Separate from the throughput comparison, the seed-42 trained checkpoint
(`experiments/native_gated/best.pt`) and its matching initial checkpoint were
compared at 16, 64 and 128 simulations, using native batched search and the
same 12 two-move openings for all six conditions. Each opening was played
twice with the candidate on opposite sides. The rollout evaluator RNG was
reset per budget condition to seed 98322; individual random rollout draws
are sequential within that condition, not independent per game. Opening
seed 98321 and bootstrap seed 98323 are disjoint from training seed 42.
The 5,000 bootstrap replicates resample entire opening pairs. This measures
variation across this small sample of openings, not training variance.

| Simulations | Opponent | W / D / L | Score | Paired bootstrap 95% interval |
|---:|---|---:|---:|---:|
| 16 | Initial CNN | 5 / 0 / 19 | 20.83% | 8.33–33.33% |
| 16 | Rollout MCTS | 9 / 1 / 14 | 39.58% | 25.00–54.17% |
| 64 | Initial CNN | 24 / 0 / 0 | 100.00% | 100.00–100.00% |
| 64 | Rollout MCTS | 20 / 0 / 4 | 83.33% | 70.83–95.83% |
| 128 | Initial CNN | 23 / 0 / 1 | 95.83% | 87.50–100.00% |
| 128 | Rollout MCTS | 18 / 2 / 4 | 79.17% | 66.67–91.67% |

A draw contributes half a point. The all-wins bootstrap interval is degenerate
because the empirical sample contains no losses; it does not prove perfect
strength on unseen openings. The low-budget weakness persists, and the 64
and 128 estimates do not establish which budget has superior strength.
Equal simulation budgets are not equal elapsed compute. One checkpoint pair
was evaluated here; no additional training was performed. The two existing
training seeds, 42 and 123, are documented in the historical README; a third
independent training is not yet available. Openings may overlap training.

A reproducible loss: at budget 16 vs the initial CNN, opening pair 0 with the
candidate as X (side +1), the move history was `[13,3,12,0,11,1,17,2]`
(row-major zero-based cells). At ply 7, X had three adjacent marks at 11,
12, 13; either 10 or 14 immediately completed four in a row. Instead X chose
17, and O won on the next move at 2 (line 0,1,2,3). This demonstrates a real
missed win in the low-budget search, not a diagnosis of the training cause.

[Raw 144 game traces and scores](paired_evaluation.json). Every recorded move
was replayed against the game rules to verify exact W/D/L and opening pairing.
Same CPU dependencies, compiler and threading as the throughput run; source
base `d532bcf997bb834ab6a56a344e2b79003cb39b74` plus the new evaluation script.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m scripts.evaluate_paired --pairs 12 --seed 98321 --output paired_new.json
```
