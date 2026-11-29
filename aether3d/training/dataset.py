"""Datasets for AETHER-3D: Procedural 3D Smoke-Test Dataset & Teacher Latent Loader.

1. Procedural3DDataset: Generates analytical 3D SDF shapes (ellipsoids, tori,
   rounded boxes, capsules) with physically-shaded multi-view renders on the fly.
   Requires ZERO downloads so you can verify training & distillation on Mac immediately.
2. TeacherLatentDataset: Loads pre-extracted (images, c2w, teacher_sdf, teacher_albedo)
   .pt shards distilled from large open-source 3D teachers (TRELLIS / Hunyuan3D / Objaverse).
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
from torch.utils.data import Dataset

from aether3d.core.wavelet_octree import haar_dwt3d
from aether3d.models.vision_encoder import default_turntable_cameras


def _sdf_ellipsoid(pts: torch.Tensor, radii: torch.Tensor) -> torch.Tensor:
    k0 = torch.linalg.norm(pts / radii, dim=-1)
    k1 = torch.linalg.norm(pts / (radii * radii), dim=-1).clamp(min=1e-5)
    return k0 * (k0 - 1.0) / k1


def _sdf_torus(pts: torch.Tensor, major_r: float, minor_r: float) -> torch.Tensor:
    q_x = torch.sqrt(pts[..., 0] ** 2 + pts[..., 2] ** 2 + 1e-8) - major_r
    q_y = pts[..., 1]
    return torch.sqrt(q_x ** 2 + q_y ** 2 + 1e-8) - minor_r


def _sdf_round_box(pts: torch.Tensor, half_extents: torch.Tensor, r: float) -> torch.Tensor:
    q = pts.abs() - half_extents
    outside = torch.linalg.norm(torch.clamp(q, min=0.0), dim=-1)
    inside = torch.clamp(q.max(dim=-1).values, max=0.0)
    return outside + inside - r


def _render_orthographic_turntable(
    sdf_vol: torch.Tensor,
    base_color: torch.Tensor,
    num_views: int,
    image_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fast analytical multi-view silhouette + shaded RGB render from SDF grid."""
    c2w = default_turntable_cameras(1, num_views, radius=2.2, elevation_deg=15.0)[0]  # [V, 4, 4]
    # Build fast depth-projection renders by marching along camera rays
    R = sdf_vol.shape[-1]
    ys, xs = torch.meshgrid(
        torch.linspace(1.0, -1.0, image_size),
        torch.linspace(-1.0, 1.0, image_size),
        indexing="ij",
    )
    imgs = []
    for v in range(num_views):
        rot = c2w[v, :3, :3]
        # Simple fast slice/ray-marching approximation (16 steps across [-1, 1])
        zs = torch.linspace(1.0, -1.0, 16)
        hit_mask = torch.zeros((image_size, image_size), dtype=torch.float32)
        shade = torch.zeros((image_size, image_size), dtype=torch.float32)
        for z_val in zs:
            cam_pts = torch.stack([xs, ys, torch.full_like(xs, float(z_val))], dim=-1)  # [H, W, 3]
            world_pts = torch.einsum("ij,hwj->hwi", rot, cam_pts)
            # Sample SDF at world_pts
            grid = world_pts[..., [2, 1, 0]].view(1, 1, image_size, image_size, 3)
            sdf_val = torch.nn.functional.grid_sample(
                sdf_vol.unsqueeze(0),
                grid,
                mode="bilinear",
                padding_mode="border",
                align_corners=True,
            )[0, 0, 0]
            inside = (sdf_val < 0.0).float()
            new_hits = inside * (1.0 - hit_mask)
            # Depth-based shading
            shade = shade + new_hits * (0.45 + 0.55 * (float(z_val) + 1.0) * 0.5)
            hit_mask = torch.clamp(hit_mask + new_hits, 0.0, 1.0)

        bg = torch.ones((3, image_size, image_size), dtype=torch.float32) * 0.96
        fg = base_color.view(3, 1, 1) * shade.unsqueeze(0)
        img = bg * (1.0 - hit_mask.unsqueeze(0)) + fg * hit_mask.unsqueeze(0)
        imgs.append(img.clamp(0.0, 1.0))

    return torch.stack(imgs, dim=0), c2w  # [V, 3, H, W], [V, 4, 4]


class Procedural3DDataset(Dataset):
    """Zero-download procedural 3D SDF + Multi-View dataset for instant local training."""

    def __init__(
        self,
        num_samples: int = 64,
        num_views: int = 4,
        image_size: int = 128,
        medium_res: int = 32,
        seed: int = 42,
    ) -> None:
        self.num_samples = num_samples
        self.num_views = num_views
        self.image_size = image_size
        self.medium_res = medium_res
        self.seed = seed

        coords = torch.linspace(-1.0, 1.0, medium_res)
        gx, gy, gz = torch.meshgrid(coords, coords, coords, indexing="ij")
        self.pts = torch.stack([gx, gy, gz], dim=-1)  # [R, R, R, 3]

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        gen = torch.Generator().manual_seed(self.seed + idx)
        shape_type = idx % 3

        if shape_type == 0:
            radii = 0.40 + 0.30 * torch.rand(3, generator=gen)
            sdf = _sdf_ellipsoid(self.pts, radii)
        elif shape_type == 1:
            major = 0.42 + 0.18 * float(torch.rand(1, generator=gen))
            minor = 0.16 + 0.10 * float(torch.rand(1, generator=gen))
            sdf = _sdf_torus(self.pts, major, minor)
        else:
            extents = 0.30 + 0.25 * torch.rand(3, generator=gen)
            sdf = _sdf_round_box(self.pts, extents, r=0.08)

        sdf_medium = sdf.unsqueeze(0).clamp(-1.0, 1.0)  # [1, R_med, R_med, R_med]
        coarse_sdf, _ = haar_dwt3d(sdf_medium.unsqueeze(0))
        coarse_sdf = coarse_sdf[0]  # [1, R_coarse, R_coarse, R_coarse]

        base_color = 0.2 + 0.7 * torch.rand(3, generator=gen)
        R_c = coarse_sdf.shape[-1]
        albedo_vol = base_color.view(3, 1, 1, 1).expand(3, R_c, R_c, R_c).clone()

        # Construct 4-channel target coarse latent: [SDF, Albedo_RGB]
        target_coarse_latent = torch.cat([coarse_sdf, albedo_vol], dim=0)  # [4, R_c, R_c, R_c]

        images, c2w = _render_orthographic_turntable(
            sdf_medium, base_color, num_views=self.num_views, image_size=self.image_size
        )
        return {
            "images": images,                         # [V, 3, H, W]
            "c2w": c2w,                               # [V, 4, 4]
            "target_coarse_latent": target_coarse_latent,  # [4, R_c, R_c, R_c]
            "target_sdf_medium": sdf_medium,          # [1, R_m, R_m, R_m]
            "target_albedo": albedo_vol,              # [3, R_c, R_c, R_c]
        }


class TeacherLatentDataset(Dataset):
    """Dataset loader for offline Teacher-Student distillation shards (.pt files).

    Each .pt file in `shard_dir` should be a dict containing:
      - `images`: [V, 3, H, W]
      - `c2w`: [V, 4, 4]
      - `target_coarse_latent`: [4, R_c, R_c, R_c]
      - `target_sdf_medium`: [1, R_m, R_m, R_m]
      - `target_albedo`: [3, R_c, R_c, R_c]
    """

    def __init__(self, shard_dir: str | Path) -> None:
        self.paths = sorted(Path(shard_dir).glob("*.pt"))
        if not self.paths:
            raise FileNotFoundError(f"No .pt teacher shards found in {shard_dir}")

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return torch.load(self.paths[idx], map_location="cpu", weights_only=True)
