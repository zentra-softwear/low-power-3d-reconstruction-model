"""AETHER-3D: Ultra-low-power, high-precision local 3D reconstruction."""

from aether3d.config import (
    AetherConfig,
    ModelConfig,
    QuantizationConfig,
    RefinementConfig,
    RuntimeConfig,
)

__version__ = "0.1.0"

__all__ = [
    "AetherConfig",
    "ModelConfig",
    "QuantizationConfig",
    "RefinementConfig",
    "RuntimeConfig",
    "__version__",
]
