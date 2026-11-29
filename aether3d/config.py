"""Configuration dataclasses for AETHER-3D."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ModelConfig:
    """Architecture hyperparameters for AETHER-3D."""

    name: str = "aether3d-nano-16gb"
    # HOWL Sparse Octree-Wavelet hierarchy
    coarse_res: int = 16
    medium_res: int = 32
    fine_res: int = 64
    wavelet_threshold: float = 0.015
    surface_band: float = 0.18

    # Vision encoder (supports 1 or N views via Plücker rays)
    image_size: int = 256
    vision_dim: int = 256
    patch_size: int = 16

    # Hilbert-Mamba-2 3D Backbone
    latent_dim: int = 256
    ssm_state_dim: int = 32
    num_layers: int = 6
    cross_attn_every: int = 2
    num_heads: int = 4

    # 1-to-4 Step Rectified Flow & Intrinsic PBR
    flow_steps: int = 4
    pbr_channels: int = 8  # albedo(3) + roughness(1) + metallic(1) + tangent_normal(3)


@dataclass
class QuantizationConfig:
    """Quantization settings for low-memory Apple Silicon execution."""

    mode: str = "int4"  # "fp32" | "int4" | "bitnet158"
    group_size: int = 64


@dataclass
class RefinementConfig:
    """Differentiable Pixel-Aligned Surface Snap refinement settings."""

    enabled: bool = True
    steps: int = 35
    lr: float = 0.04
    silhouette_weight: float = 2.0
    photometric_weight: float = 0.5
    eikonal_weight: float = 0.1
    smoothness_weight: float = 0.15


@dataclass
class RuntimeConfig:
    """Device and memory budget settings."""

    prefer_mlx: bool = True
    max_memory_gb: float = 3.5


@dataclass
class AetherConfig:
    """Top-level configuration container."""

    model: ModelConfig = field(default_factory=ModelConfig)
    quantization: QuantizationConfig = field(default_factory=QuantizationConfig)
    refinement: RefinementConfig = field(default_factory=RefinementConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "AetherConfig":
        with open(path, "r", encoding="utf-8") as f:
            raw: dict[str, Any] = yaml.safe_load(f) or {}
        return cls(
            model=ModelConfig(**raw.get("model", {})),
            quantization=QuantizationConfig(**raw.get("quantization", {})),
            refinement=RefinementConfig(**raw.get("refinement", {})),
            runtime=RuntimeConfig(**raw.get("runtime", {})),
        )
