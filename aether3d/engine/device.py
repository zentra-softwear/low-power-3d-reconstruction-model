"""Hardware auto-detection for Apple Silicon (MLX/MPS), CUDA, and CPU."""

from __future__ import annotations

import platform

import torch


def is_apple_silicon() -> bool:
    return platform.system() == "Darwin" and platform.machine() == "arm64"


def detect_best_device(prefer_mps: bool = True) -> torch.device:
    """Select the fastest available PyTorch compute device."""
    if prefer_mps and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def hardware_summary() -> dict[str, str | bool]:
    """Return a concise summary of the host hardware and available accelerators."""
    try:
        import mlx.core as _mx  # noqa: F401
        mlx_ok = True
    except ImportError:
        mlx_ok = False

    mps_ok = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    cuda_ok = torch.cuda.is_available()

    return {
        "os": platform.system(),
        "arch": platform.machine(),
        "apple_silicon": is_apple_silicon(),
        "mlx_available": mlx_ok,
        "mps_available": mps_ok,
        "cuda_available": cuda_ok,
        "selected_torch_device": str(detect_best_device()),
    }
