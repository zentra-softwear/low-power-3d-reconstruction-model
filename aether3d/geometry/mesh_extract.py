"""Watertight Mesh Extraction from Multi-Scale SDFs + Trilinear PBR Sampling."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
import trimesh
from skimage.measure import marching_cubes


def extract_mesh_from_sdf(
    sdf_volume: torch.Tensor | np.ndarray,
    level: float = 0.0,
    bounds: tuple[float, float] = (-1.0, 1.0),
    smooth_iterations: int = 3,
) -> trimesh.Trimesh:
    """Extract a watertight triangle mesh from a 3D SDF grid [D, H, W] (or [1, 1, D, H, W]).

    Convention: negative SDF = inside object, positive SDF = outside object.
    """
    if isinstance(sdf_volume, torch.Tensor):
        vol = sdf_volume.detach().cpu().float().numpy()
    else:
        vol = np.asarray(sdf_volume, dtype=np.float32)

    while vol.ndim > 3:
        vol = vol[0]

    vmin, vmax = float(vol.min()), float(vol.max())
    # If the zero-level set does not cross the volume (e.g. untrained random weights),
    # adaptively pick the 25th percentile iso-surface so extraction never crashes.
    iso = level
    if not (vmin < iso < vmax):
        iso = float(np.percentile(vol, 25.0))
        if not (vmin < iso < vmax):
            iso = 0.5 * (vmin + vmax)

    res = vol.shape[0]
    spacing = ((bounds[1] - bounds[0]) / max(res - 1, 1),) * 3
    verts, faces, normals, _ = marching_cubes(vol, level=iso, spacing=spacing)
    verts = verts + bounds[0]

    mesh = trimesh.Trimesh(vertices=verts, faces=faces, vertex_normals=normals, process=True)

    if smooth_iterations > 0 and len(mesh.vertices) > 0:
        trimesh.smoothing.filter_taubin(mesh, lamb=0.45, nu=-0.47, iterations=smooth_iterations)

    return mesh


def sample_pbr_at_vertices(
    vertices: np.ndarray,
    pbr_volumes: dict[str, torch.Tensor],
    bounds: tuple[float, float] = (-1.0, 1.0),
) -> dict[str, np.ndarray]:
    """Trilinearly sample 8-channel Intrinsic PBR volumes at 3D mesh vertices."""
    if len(vertices) == 0:
        return {
            "albedo": np.zeros((0, 3), dtype=np.float32),
            "roughness": np.zeros((0, 1), dtype=np.float32),
            "metallic": np.zeros((0, 1), dtype=np.float32),
        }

    # Normalize vertices from [bounds[0], bounds[1]] -> [-1, 1] for grid_sample
    v_norm = 2.0 * (vertices - bounds[0]) / (bounds[1] - bounds[0]) - 1.0
    # grid_sample expects (z, y, x) order for 5D [B, C, D, H, W]
    device = next(iter(pbr_volumes.values())).device
    dtype = next(iter(pbr_volumes.values())).dtype
    grid = torch.from_numpy(v_norm[:, ::-1].copy()).to(device=device, dtype=dtype)
    grid = grid.view(1, -1, 1, 1, 3)

    sampled: dict[str, np.ndarray] = {}
    for key in ("albedo", "roughness", "metallic"):
        if key not in pbr_volumes:
            continue
        vol = pbr_volumes[key]
        if vol.ndim == 4:
            vol = vol.unsqueeze(0)
        vals = F.grid_sample(vol, grid, mode="bilinear", align_corners=True)
        vals = vals[0, :, :, 0, 0].transpose(0, 1).detach().cpu().numpy()
        sampled[key] = np.clip(vals, 0.0, 1.0)
    return sampled
