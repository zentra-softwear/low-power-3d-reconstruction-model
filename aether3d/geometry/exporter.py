"""3D Asset Exporter (.glb, .obj, .ply) with PBR Vertex/Material Attributes."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh


def export_mesh_asset(
    mesh: trimesh.Trimesh,
    output_path: str | Path,
    vertex_colors: np.ndarray | None = None,
    pbr_roughness: float = 0.5,
    pbr_metallic: float = 0.0,
) -> Path:
    """Attach colors/PBR properties and export to .glb, .obj, or .ply."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    if vertex_colors is not None and len(vertex_colors) == len(mesh.vertices):
        rgba = np.ones((len(vertex_colors), 4), dtype=np.uint8) * 255
        rgba[:, :3] = np.clip(vertex_colors * 255.0, 0, 255).astype(np.uint8)
        mesh.visual = trimesh.visual.ColorVisuals(mesh=mesh, vertex_colors=rgba)

    # Attach metallic-roughness metadata for glTF/GLB viewers (Blender, macOS QuickLook, etc.)
    mesh.metadata["pbr_roughness"] = float(pbr_roughness)
    mesh.metadata["pbr_metallic"] = float(pbr_metallic)

    mesh.export(str(out))
    return out
