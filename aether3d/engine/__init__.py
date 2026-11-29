"""Local Apple Silicon (MLX/MPS) & cross-platform inference engine."""

from aether3d.engine.device import detect_best_device, hardware_summary
from aether3d.engine.mlx_backend import MLXQuantizedBackend, is_mlx_available
from aether3d.engine.pipeline import Aether3DPipeline, ReconstructionResult

__all__ = [
    "detect_best_device",
    "hardware_summary",
    "is_mlx_available",
    "MLXQuantizedBackend",
    "Aether3DPipeline",
    "ReconstructionResult",
]
