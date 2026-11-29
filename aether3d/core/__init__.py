"""Core mathematical primitives for AETHER-3D: Hilbert curves, Wavelet Octrees, and Quantization."""

from aether3d.core.hilbert3d import (
    coords_to_hilbert3d,
    hilbert3d_order_indices,
    hilbert3d_to_coords,
)
from aether3d.core.quantization import (
    Int4GroupLinear,
    TernaryLinear,
    model_memory_report,
    quantize_model_linear_layers,
)
from aether3d.core.wavelet_octree import (
    SparseWaveletOctree,
    haar_dwt3d,
    haar_idwt3d,
)

__all__ = [
    "coords_to_hilbert3d",
    "hilbert3d_to_coords",
    "hilbert3d_order_indices",
    "haar_dwt3d",
    "haar_idwt3d",
    "SparseWaveletOctree",
    "TernaryLinear",
    "Int4GroupLinear",
    "quantize_model_linear_layers",
    "model_memory_report",
]
