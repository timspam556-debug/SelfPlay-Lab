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
