"""Explicit, validated CPU/CUDA/XPU selection and timing synchronization."""

import subprocess
import sys
from functools import lru_cache

import torch


@lru_cache(maxsize=1)
def xpu_available():
    """Probe in isolation: incompatible Windows drivers can terminate Python."""
    if not hasattr(torch, "xpu"):
        return False
    try:
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "import torch; print('XPU_OK' if torch.xpu.is_available() else 'XPU_NO')",
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
        return result.returncode == 0 and "XPU_OK" in result.stdout.splitlines()
    except (OSError, subprocess.TimeoutExpired):
        return False


def available(kind):
    if kind == "xpu":
        return xpu_available()
    return torch.cuda.is_available()


def resolve_device(requested="auto"):
    if str(requested) == "auto":
        requested = next(
            (kind for kind in ("cuda", "xpu") if available(kind)),
            "cpu",
        )
    device = torch.device(requested)
    if device.type not in ("cpu", "cuda", "xpu"):
        raise ValueError("Supported devices: auto, cpu, cuda[:index], xpu[:index]")
    if device.type != "cpu":
        backend = getattr(torch, device.type, None)
        if backend is None or not available(device.type):
            raise ValueError(
                f"{device.type.upper()} unavailable; check PyTorch build and GPU driver"
            )
        if device.index is not None and device.index >= backend.device_count():
            raise ValueError(f"Device index out of range: {device}")
    return device


def synchronize(device):
    device = torch.device(device)
    if device.type != "cpu":
        getattr(torch, device.type).synchronize(device)
