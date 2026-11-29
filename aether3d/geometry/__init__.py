"""Geometry extraction, differentiable pixel-aligned snapping, and 3D asset export."""

from aether3d.geometry.exporter import export_mesh_asset
from aether3d.geometry.mesh_extract import extract_mesh_from_sdf, sample_pbr_at_vertices
from aether3d.geometry.pixel_snap import (
    PixelAlignedRefiner,
    backproject_colors_to_vertices,
    estimate_foreground_mask,
)

__all__ = [
    "extract_mesh_from_sdf",
    "sample_pbr_at_vertices",
    "PixelAlignedRefiner",
    "backproject_colors_to_vertices",
    "estimate_foreground_mask",
    "export_mesh_asset",
]
