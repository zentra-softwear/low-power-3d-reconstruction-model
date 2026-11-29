"""Native Apple MLX 4-Bit Quantized Inference Backend for Mac M1/M2/M3/M4.

On Apple Silicon Macs with `mlx` installed (`pip install ".[mac]"`), this module
converts PyTorch AETHER-3D Linear/SSM weights into MLX 4-bit group-quantized
arrays (`mx.quantize` + `mx.quantized_matmul`) for Zero-Copy Unified Memory
execution. On non-Mac platforms, it gracefully reports unavailable and the
pipeline falls back to PyTorch MPS/CUDA/CPU.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn


def is_mlx_available() -> bool:
    try:
        import mlx.core as _mx  # noqa: F401
        return True
    except ImportError:
        return False


class MLXQuantizedBackend:
    """Zero-copy Apple Silicon MLX weight quantizer and fast linear evaluator."""

    def __init__(self, bits: int = 4, group_size: int = 64) -> None:
        if not is_mlx_available():
            raise RuntimeError(
                "Apple MLX is not installed. On Apple Silicon Mac, run: pip install mlx"
            )
        import mlx.core as mx

        self.mx = mx
        self.bits = bits
        self.group_size = group_size
        self.quantized_weights: dict[str, tuple[Any, Any, Any]] = {}
        self.biases: dict[str, Any] = {}

    def export_from_torch(self, model: nn.Module) -> dict[str, float]:
        """Convert all compatible nn.Linear weights in a PyTorch model to MLX 4-bit arrays."""
        mx = self.mx
        total_fp32_bytes = 0
        total_mlx_bytes = 0

        for name, mod in model.named_modules():
            if isinstance(mod, nn.Linear) and mod.in_features % self.group_size == 0:
                w_np = mod.weight.detach().cpu().float().numpy()
                total_fp32_bytes += w_np.nbytes
                w_mx = mx.array(w_np)
                w_q, scales, biases = mx.quantize(w_mx, group_size=self.group_size, bits=self.bits)
                mx.eval(w_q, scales, biases)
                self.quantized_weights[name] = (w_q, scales, biases)
                total_mlx_bytes += w_q.nbytes + scales.nbytes + biases.nbytes
                if mod.bias is not None:
                    b_mx = mx.array(mod.bias.detach().cpu().float().numpy())
                    mx.eval(b_mx)
                    self.biases[name] = b_mx

        return {
            "converted_layers": float(len(self.quantized_weights)),
            "fp32_mb": total_fp32_bytes / (1024 ** 2),
            "mlx_quantized_mb": total_mlx_bytes / (1024 ** 2),
            "compression_ratio": total_fp32_bytes / max(total_mlx_bytes, 1),
        }

    def quantized_linear(self, layer_name: str, x_np: np.ndarray) -> np.ndarray:
        """Execute a single 4-bit quantized matmul on Apple Silicon Unified Memory."""
        mx = self.mx
        w_q, scales, biases = self.quantized_weights[layer_name]
        x_mx = mx.array(x_np)
        out = mx.quantized_matmul(
            x_mx,
            w_q,
            scales,
            biases,
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
        )
        if layer_name in self.biases:
            out = out + self.biases[layer_name]
        mx.eval(out)
        return np.array(out)
