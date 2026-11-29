"""Compare FP32 vs Packed INT4 vs BitNet 1.58-bit footprint and inference speed."""

from __future__ import annotations

import time

import torch

from aether3d.config import AetherConfig
from aether3d.core.quantization import model_memory_report, quantize_model_linear_layers
from aether3d.engine.device import detect_best_device, hardware_summary
from aether3d.models.aether_model import AETHER3DModel


def run_benchmark() -> None:
    print("Hardware:", hardware_summary())
    device = detect_best_device()
    cfg = AetherConfig()
    dummy = torch.rand(1, 1, 3, cfg.model.image_size, cfg.model.image_size, device=device)

    for mode in ("fp32", "int4", "bitnet158"):
        model = AETHER3DModel(cfg.model)
        if mode != "fp32":
            quantize_model_linear_layers(model, mode=mode, group_size=cfg.quantization.group_size)
        model = model.to(device).eval()
        rep = model_memory_report(model)

        with torch.no_grad():
            t0 = time.perf_counter()
            _ = model.generate(dummy, num_steps=4)
            dt = time.perf_counter() - t0

        print(
            f"[{mode:9s}] Params: {int(rep['total_params']):,} | "
            f"RAM: {rep['ram_mb']:.2f} MB | "
            f"BitNet-Disk: {rep['bitnet_packed_mb']:.2f} MB | "
            f"4-Step Flow: {dt:.3f}s"
        )


if __name__ == "__main__":
    run_benchmark()
