"""Extreme Weight Compression for Apple Silicon: BitNet b1.58 & Packed INT4.

- TernaryLinear (BitNet b1.58): Quantizes weights to {-1, 0, +1} via absmean
  scaling with Straight-Through Estimator (STE) for Quantization-Aware Training.
- Int4GroupLinear: Symmetric per-group 4-bit quantization with real 2-weights-per-byte
  uint8 bit-packing, reducing weight RAM/disk by ~7.5x compared to FP32.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class TernaryLinear(nn.Module):
    """BitNet b1.58 Ternary Linear layer ({-1, 0, +1} weights + absmean scale)."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    @staticmethod
    def quantize_weights_ste(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        scale = w.abs().mean().clamp(min=1e-5)
        w_scaled = w / scale
        w_ternary = w_scaled.round().clamp(-1.0, 1.0)
        # Straight-through estimator preserves gradients for QAT
        w_ste = w + (w_ternary * scale - w).detach()
        return w_ste, scale

    @staticmethod
    def quantize_activations_ste(x: torch.Tensor) -> torch.Tensor:
        # Per-token 8-bit absmax activation quantization (BitNet b1.58 spec)
        scale = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5)
        x_q = (x * (127.0 / scale)).round().clamp(-128.0, 127.0) * (scale / 127.0)
        return x + (x_q - x).detach()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_q, _ = self.quantize_weights_ste(self.weight)
        x_q = self.quantize_activations_ste(x)
        return F.linear(x_q, w_q, self.bias)

    @classmethod
    def from_linear(cls, linear: nn.Linear) -> "TernaryLinear":
        layer = cls(linear.in_features, linear.out_features, bias=linear.bias is not None)
        with torch.no_grad():
            layer.weight.copy_(linear.weight)
            if linear.bias is not None and layer.bias is not None:
                layer.bias.copy_(linear.bias)
        return layer


class Int4GroupLinear(nn.Module):
    """Real bit-packed 4-bit group-quantized Linear layer (2 weights per uint8 byte)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        group_size: int = 64,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = min(group_size, in_features)
        self.padded_in = math.ceil(in_features / self.group_size) * self.group_size
        if self.padded_in % 2 != 0:
            self.padded_in += 1
        self.num_groups = self.padded_in // self.group_size

        # Packed uint8 buffer: two 4-bit signed ints (stored as unsigned [0..15] with +8 offset)
        self.register_buffer(
            "qweight_packed",
            torch.zeros((out_features, self.padded_in // 2), dtype=torch.uint8),
        )
        self.register_buffer(
            "scales",
            torch.ones((out_features, self.num_groups), dtype=torch.float16),
        )
        if bias:
            self.register_buffer("bias", torch.zeros(out_features, dtype=torch.float16))
        else:
            self.bias = None

    @classmethod
    def from_linear(cls, linear: nn.Linear, group_size: int = 64) -> "Int4GroupLinear":
        layer = cls(
            linear.in_features,
            linear.out_features,
            group_size=group_size,
            bias=linear.bias is not None,
        )
        layer.pack_from_float(linear.weight.detach(), linear.bias.detach() if linear.bias is not None else None)
        return layer

    @torch.no_grad()
    def pack_from_float(self, weight: torch.Tensor, bias: torch.Tensor | None = None) -> None:
        device = weight.device
        out_f, in_f = weight.shape
        if self.padded_in > in_f:
            w_pad = F.pad(weight.float(), (0, self.padded_in - in_f))
        else:
            w_pad = weight.float()

        w_groups = w_pad.view(out_f, self.num_groups, self.group_size)
        scales = w_groups.abs().amax(dim=-1).clamp(min=1e-6) / 7.0  # signed [-7, 7]
        q_int = (w_groups / scales.unsqueeze(-1)).round().clamp(-7, 7).to(torch.int16)
        q_uint = (q_int + 8).to(torch.uint8).view(out_f, self.padded_in)  # [1..15]

        # Bit-pack pairs into uint8: low nibble = even index, high nibble = odd index
        low = q_uint[:, 0::2]
        high = q_uint[:, 1::2]
        packed = (low & 0x0F) | ((high & 0x0F) << 4)

        self.qweight_packed = packed.to(device)
        self.scales = scales.to(device=device, dtype=torch.float16)
        if bias is not None and self.bias is not None:
            self.bias = bias.to(device=device, dtype=torch.float16)

    def dequantize_weight(self, dtype: torch.dtype) -> torch.Tensor:
        packed = self.qweight_packed
        low = (packed & 0x0F).to(torch.int16) - 8
        high = ((packed >> 4) & 0x0F).to(torch.int16) - 8
        unpacked = torch.stack([low, high], dim=-1).view(self.out_features, self.padded_in)
        w_groups = unpacked.to(dtype).view(self.out_features, self.num_groups, self.group_size)
        w_deq = (w_groups * self.scales.to(dtype).unsqueeze(-1)).view(self.out_features, self.padded_in)
        return w_deq[:, : self.in_features]

    @property
    def weight(self) -> torch.Tensor:
        return self.dequantize_weight(torch.float32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.dequantize_weight(x.dtype)
        b = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, w, b)


def quantize_model_linear_layers(
    module: nn.Module,
    mode: str = "int4",
    group_size: int = 64,
    min_features: int = 32,
) -> nn.Module:
    """Recursively replace nn.Linear layers with Int4GroupLinear or TernaryLinear."""
    if mode == "fp32":
        return module
    if mode not in ("int4", "bitnet158"):
        raise ValueError(f"Unsupported quantization mode: {mode}")

    for name, child in list(module.named_children()):
        # Skip nn.MultiheadAttention internals (uses NonDynamicallyQuantizableLinear)
        if isinstance(child, nn.MultiheadAttention):
            continue
        if isinstance(child, nn.Linear) and child.in_features >= min_features and child.out_features >= min_features:
            if mode == "int4":
                setattr(module, name, Int4GroupLinear.from_linear(child, group_size=group_size))
            elif mode == "bitnet158":
                setattr(module, name, TernaryLinear.from_linear(child))
        else:
            quantize_model_linear_layers(child, mode=mode, group_size=group_size, min_features=min_features)
    return module


def model_memory_report(module: nn.Module) -> dict[str, float]:
    """Compute exact parameter + buffer memory footprint in MB."""
    param_bytes = sum(p.numel() * p.element_size() for p in module.parameters())
    buffer_bytes = sum(b.numel() * b.element_size() for b in module.buffers())
    total_params = sum(p.numel() for p in module.parameters())
    packed_int4_weights = sum(
        m.in_features * m.out_features
        for m in module.modules()
        if isinstance(m, Int4GroupLinear)
    )
    ternary_weights = sum(
        m.in_features * m.out_features
        for m in module.modules()
        if isinstance(m, TernaryLinear)
    )
    # Theoretical BitNet 1.58-bit packed size (1.58 bits/weight ≈ 0.2 bytes/weight)
    bitnet_disk_bytes = param_bytes + buffer_bytes - int(ternary_weights * 3.8)
    return {
        "total_params": float(total_params + packed_int4_weights),
        "ram_mb": (param_bytes + buffer_bytes) / (1024 ** 2),
        "bitnet_packed_mb": max(bitnet_disk_bytes, 0) / (1024 ** 2),
        "int4_packed_weights": float(packed_int4_weights),
        "ternary_weights": float(ternary_weights),
    }
