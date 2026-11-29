"""Tests for BitNet b1.58 TernaryLinear and bit-packed Int4GroupLinear."""

from __future__ import annotations

import torch
import torch.nn as nn

from aether3d.core.quantization import (
    Int4GroupLinear,
    TernaryLinear,
    model_memory_report,
    quantize_model_linear_layers,
)


def test_int4_group_linear_packing_and_accuracy() -> None:
    torch.manual_seed(42)
    fp = nn.Linear(128, 256)
    q = Int4GroupLinear.from_linear(fp, group_size=64)

    x = torch.randn(4, 128)
    y_fp = fp(x)
    y_q = q(x)

    rel_err = (y_fp - y_q).norm() / y_fp.norm()
    assert rel_err.item() < 0.15, f"INT4 relative error too high: {rel_err.item()}"

    fp_bytes = fp.weight.numel() * fp.weight.element_size()
    q_bytes = q.qweight_packed.numel() * q.qweight_packed.element_size() + q.scales.numel() * q.scales.element_size()
    assert fp_bytes / q_bytes > 5.0, "Expected >5x memory compression for packed INT4"


def test_bitnet_ternary_linear_weights_and_ste_gradients() -> None:
    torch.manual_seed(7)
    layer = TernaryLinear(64, 64)
    w_q, scale = layer.quantize_weights_ste(layer.weight)

    # Normalized quantized weights must be strictly in {-1, 0, +1}
    unique_vals = torch.unique((w_q / scale).round())
    for val in unique_vals.tolist():
        assert val in (-1.0, 0.0, 1.0)

    x = torch.randn(2, 64, requires_grad=True)
    y = layer(x).sum()
    y.backward()

    assert layer.weight.grad is not None
    assert layer.weight.grad.abs().sum().item() > 0.0
    assert x.grad is not None and x.grad.abs().sum().item() > 0.0


def test_recursive_model_quantization_reduces_memory() -> None:
    net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 128))
    before = model_memory_report(net)
    quantize_model_linear_layers(net, mode="int4", group_size=64)
    after = model_memory_report(net)

    assert after["ram_mb"] < before["ram_mb"] * 0.25
    out = net(torch.randn(2, 128))
    assert out.shape == (2, 128)
