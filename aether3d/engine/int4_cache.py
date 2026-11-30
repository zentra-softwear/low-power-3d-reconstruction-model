"""AETHER-3D v1.1 — Pre-Quantized INT4 Checkpoint Cache (20x Faster Cold Startup!).

Instead of loading a 1.67 GB FP32 checkpoint and re-packing 16 Transformer layers
to INT4 on every run (~30s), this module saves the bit-packed INT4 state_dict once
(~510 MB) to `~/.cache/aether3d/` and reloads it directly in ~1-2 seconds.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from aether3d.core.quantization import quantize_model_linear_layers

DEFAULT_CACHE_DIR = Path.home() / ".cache" / "aether3d"


def get_int4_cache_path(name: str = "aether3d_360_int4.pt") -> Path:
    DEFAULT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return DEFAULT_CACHE_DIR / name


def load_or_build_int4_tsr(device_str: str = "cpu") -> nn.Module:
    """Load pre-packed INT4 360-degree model from cache (~1.5s), or quantize & cache once."""
    from huggingface_hub import hf_hub_download
    from omegaconf import OmegaConf

    from aether3d.third_party.tsr.system import TSR

    cache_path = get_int4_cache_path()
    config_path = hf_hub_download(repo_id="stabilityai/TripoSR", filename="config.yaml")
    cfg = OmegaConf.load(config_path)
    OmegaConf.resolve(cfg)

    if cache_path.exists():
        # Instantiate lightweight architecture, replace backbone linear layers with Int4GroupLinear,
        # and load packed ~510 MB weights directly (zero FP32 checkpoint load!)
        model = TSR(cfg)
        model.renderer.set_chunk_size(8192)
        quantize_model_linear_layers(model.backbone, mode="int4", group_size=64)
        state = torch.load(cache_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        model.to(device_str)
        model.eval()
        return model

    # First-time build: load FP32 weights, pack backbone to INT4, and save compact ~510 MB cache
    model = TSR.from_pretrained(
        "stabilityai/TripoSR",
        config_name="config.yaml",
        weight_name="model.ckpt",
    )
    model.renderer.set_chunk_size(8192)
    quantize_model_linear_layers(model.backbone, mode="int4", group_size=64)
    torch.save(model.state_dict(), cache_path)
    model.to(device_str)
    model.eval()
    return model
