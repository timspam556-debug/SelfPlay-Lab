# Windows CPU / CUDA / Intel XPU

The model, batched trainer and GPU preset launcher accept `--device cpu`,
`cuda[:index]`, `xpu[:index]` and `auto`. Automatic selection prefers CUDA,
then XPU, then CPU. The long GPU presets require an accelerator unless CPU
is explicitly requested. The smoke preset defaults to CPU.

## Installation

Keep the accelerator build separate from other Python projects:

```powershell
python -m venv .venv-xpu
.\.venv-xpu\Scripts\python.exe -m pip install -r requirements.txt
.\.venv-xpu\Scripts\python.exe -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/xpu
```

For CPU use an existing CPU PyTorch environment or install the CPU wheel
in a separate environment. CUDA needs the appropriate official CUDA wheel.
Python 3.14 and PyTorch 2.15 CPU were tested locally; CI uses Python 3.12.

[PyTorch XPU installation](https://docs.pytorch.org/docs/2.15/notes/get_start_xpu.html)
and [Intel prerequisites](https://www.intel.com/content/www/us/en/developer/articles/tool/pytorch-prerequisites-for-intel-gpu/2-15.html).

## Native search on Windows

With MinGW C++ and Ninja on PATH:

```powershell
cmake -S native -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
python -m unittest discover -s tests -v
```

MinGW runtime libraries are linked statically so the DLL can be loaded by
Python without adding compiler directories to the DLL search path. MSVC
builds keep their normal linking configuration.

## Device checks and reproducible benchmark

```powershell
.\.venv-xpu\Scripts\python.exe -c "from selfplay.devices import resolve_device; print(resolve_device('xpu'))"
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
python -m selfplay.device_benchmark --devices cpu --output runs/cpu_benchmark.json
.\.venv-xpu\Scripts\python.exe -m selfplay.device_benchmark --devices cpu xpu --output runs/cpu_xpu_benchmark.json
```

The benchmark warms each workload, synchronizes accelerators, and reports
all three measurements and their median. It includes host-to-device and
device-to-host transfers in inference and full native self-play. Workloads
use FP32, fixed seeds, a 5x5 board, 16 channels and two residual blocks.
GPU/CPU search paths can diverge numerically; these are equal settings,
not a claim of identical move sequences across devices.

XPU discovery runs in a subprocess: some incompatible drivers terminate
the process instead of raising a Python exception. Failed detection gives
a clear error for explicit XPU requests. CUDA/XPU execution tests only run
when their accelerator is available; CPU-only success does not validate GPU.

## Training

```powershell
python scripts/train_gpu.py --preset smoke --device cpu --output runs/cpu_smoke
.\.venv-xpu\Scripts\python.exe scripts/train_gpu.py --preset smoke --device xpu --output runs/xpu_smoke
.\.venv-xpu\Scripts\python.exe scripts/train_gpu.py --preset 5x5 --device xpu --output runs/xpu_5x5
```

Full training checkpoints include XPU RNG states. Legacy version-1 CPU/CUDA
checkpoints remain readable. Resume requires the original training settings
and device; only output, total iterations and resume path may change.
Model-only `.pt` files can be loaded on CPU regardless of their saved device.

## Local validation, 2026-12-05

Restored the original bundle with 30 commits and HEAD
`18ab33600c4fb140108e7ac17c0484bcfbad9a85`; changes continue that history.

Host: Intel Core Ultra 7 155H, integrated Intel Arc Graphics, Windows.
Driver `31.0.101.5382` was intentionally left unchanged. PyTorch
`2.15.0+xpu` installed successfully in an isolated environment, but XPU
discovery terminated with exit code 1. Intel's 2.15 prerequisites list
Windows driver `32.0.101.9033` or later. No GPU throughput or training
success is claimed. Use the working `2.15.0+cpu` environment for this host.

All 41 tests passed on CPU, including the native library tests. Ruff lint
and formatting checks passed. CPU benchmark results are in
`experiments/windows_cpu/benchmark.json`; these timings are host-specific.
