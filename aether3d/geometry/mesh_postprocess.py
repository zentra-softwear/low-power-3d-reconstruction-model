"""AETHER-3D v0.6 — Mesh Post-Processing: Floating Debris Removal, Auto-Leveling & PBR Polish.

Ensures every reconstructed 360-degree 3D asset is studio-ready for Blender,
macOS QuickLook, Unity, and Unreal Engine:
  1. Removes disconnected floating micro-islands (< min_ratio of main body).
  2. Automatically levels slight elevation pitch so objects sit flat on y = 0.
  3. Applies subtle perceptual micro-contrast enhancement while preserving
     natural PBR dynamic range.
"""

from __future__ import annotations

import math

import numpy as np
import trimesh


def clean_floating_components(
    mesh: trimesh.Trimesh,
    min_face_ratio: float = 0.03,
) -> tuple[trimesh.Trimesh, np.ndarray, int]:
    """Remove tiny disconnected floating islands while preserving vertex colors.

    Returns:
        (cleaned_mesh, cleaned_vertex_colors_rgb01, removed_component_count)
    """
    components = mesh.split(only_watertight=False)
    if len(components) <= 1:
        if hasattr(mesh.visual, "vertex_colors") and mesh.visual.vertex_colors is not None:
            cols = np.asarray(mesh.visual.vertex_colors, dtype=np.float32)[:, :3] / 255.0
        else:
            cols = np.full((len(mesh.vertices), 3), 0.7, dtype=np.float32)
        return mesh, cols, 0

    max_faces = max(len(c.faces) for c in components)
    kept = [c for c in components if len(c.faces) >= max_faces * min_face_ratio]
    removed = len(components) - len(kept)

    if len(kept) == 1:
        cleaned = kept[0]
    else:
        cleaned = trimesh.util.concatenate(kept)

    if hasattr(cleaned.visual, "vertex_colors") and cleaned.visual.vertex_colors is not None:
        cols = np.asarray(cleaned.visual.vertex_colors, dtype=np.float32)[:, :3] / 255.0
    else:
        cols = np.full((len(cleaned.vertices), 3), 0.7, dtype=np.float32)

    return cleaned, cols, removed


def auto_level_and_ground(
    mesh: trimesh.Trimesh,
    detected_elevation_deg: float = 0.0,
) -> trimesh.Trimesh:
    """Correct residual camera pitch and seat the object cleanly on the y = 0 studio floor."""
    # Correct gentle pitch bias introduced by elevated 3/4 input photography
    if abs(detected_elevation_deg) >= 4.0:
        pitch_rad = math.radians(np.clip(-detected_elevation_deg * 0.65, -18.0, 18.0))
        rot_x = trimesh.transformations.rotation_matrix(pitch_rad, [1, 0, 0])
        mesh.apply_transform(rot_x)

    # Center horizontally (X, Z) and rest bottom cleanly on y = 0
    bounds = mesh.bounds  # [[xmin, ymin, zmin], [xmax, ymax, zmax]]
    cx = 0.5 * (bounds[0, 0] + bounds[1, 0])
    cz = 0.5 * (bounds[0, 2] + bounds[1, 2])
    ymin = bounds[0, 1]
    shift = trimesh.transformations.translation_matrix([-cx, -ymin, -cz])
    mesh.apply_transform(shift)
    return mesh


def enhance_pbr_albedo(colors_rgb01: np.ndarray, contrast: float = 1.08, vibrance: float = 1.12) -> np.ndarray:
    """Subtle studio PBR albedo polish (gentle vibrance & contrast without clipping)."""
    c = np.clip(colors_rgb01.astype(np.float32), 0.0, 1.0)
    # Gentle S-curve micro-contrast around midpoint
    mean_c = c.mean(axis=0, keepdims=True)
    c = np.clip((c - mean_c) * contrast + mean_c, 0.0, 1.0)
    # Gentle saturation/vibrance boost
    lum = (0.299 * c[:, 0:1] + 0.587 * c[:, 1:2] + 0.114 * c[:, 2:3])
    c = np.clip(lum + (c - lum) * vibrance, 0.0, 1.0)
    return c
