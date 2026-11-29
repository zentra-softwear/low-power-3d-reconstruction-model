"""Differentiable Pixel-Aligned Surface Snap & Multi-View Visual-Hull Refinement.

Solves the #1 flaw of lightweight feed-forward 3D models (blurry silhouettes and
lost fine details) by running ultra-fast differentiable surface snapping directly
against the input image(s):
  - Works with 1 image (locks frontal silhouette + depth/normal consistency while
    preserving the neural prior on the unseen back)
  - Works with N images (performs differentiable multi-view visual-hull carving +
    eikonal SDF optimization for hyper-precise 3D reconstruction even zero-shot!)
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from aether3d.config import RefinementConfig


def estimate_foreground_mask(images: torch.Tensor, threshold: float = 0.08) -> torch.Tensor:
    """Fast border-color foreground segmentation [B, V, 1, H, W] in [0, 1].

    Estimates background color from the 4 image corners/borders and computes a
    soft foreground mask. Users can also supply explicit alpha/segmentation masks.
    """
    if images.ndim == 4:
        images = images.unsqueeze(1)
    B, V, C, H, W = images.shape

    # Sample border pixels to estimate uniform/studio background color
    top = images[:, :, :, 0, :]
    bottom = images[:, :, :, -1, :]
    left = images[:, :, :, :, 0]
    right = images[:, :, :, :, -1]
    border = torch.cat([top, bottom, left, right], dim=-1)  # [B, V, 3, 2H+2W]
    bg_color = border.median(dim=-1).values[:, :, :, None, None]  # [B, V, 3, 1, 1]

    dist = (images - bg_color).pow(2).sum(dim=2, keepdim=True).sqrt()
    # Soft sigmoid transition around threshold for smooth gradients
    mask = torch.sigmoid((dist - threshold) * 25.0)
    return mask


def project_points_to_cameras(
    points_world: torch.Tensor,
    c2w: torch.Tensor,
    fov_deg: float = 49.1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project 3D world points [N, 3] into V cameras [V, 4, 4].

    Returns:
        uv_norm: [V, N, 2] normalized coordinates in [-1, 1] for grid_sample
        depth: [V, N] positive depth in front of camera
    """
    V = c2w.shape[0]
    w2c = torch.linalg.inv(c2w)  # [V, 4, 4]
    rot = w2c[:, :3, :3]         # [V, 3, 3]
    trans = w2c[:, :3, 3]        # [V, 3]

    # Transform to camera coordinates (OpenGL: camera looks down -Z)
    pts_cam = torch.einsum("vij,nj->vni", rot, points_world) + trans[:, None, :]
    depth = -pts_cam[..., 2]  # positive in front of camera

    tan_half_fov = math.tan(0.5 * math.radians(fov_deg))
    x_ndc = pts_cam[..., 0] / (depth.clamp(min=1e-4) * tan_half_fov)
    y_ndc = -pts_cam[..., 1] / (depth.clamp(min=1e-4) * tan_half_fov)  # image y goes down

    uv_norm = torch.stack([x_ndc, y_ndc], dim=-1)  # [V, N, 2]
    return uv_norm, depth


def _eikonal_loss(sdf_vol: torch.Tensor) -> torch.Tensor:
    """Enforce |grad(SDF)| == 1 across the 3D volume."""
    dx = sdf_vol[:, :, 1:, :-1, :-1] - sdf_vol[:, :, :-1, :-1, :-1]
    dy = sdf_vol[:, :, :-1, 1:, :-1] - sdf_vol[:, :, :-1, :-1, :-1]
    dz = sdf_vol[:, :, :-1, :-1, 1:] - sdf_vol[:, :, :-1, :-1, :-1]
    res = sdf_vol.shape[-1]
    step = 2.0 / max(res - 1, 1)
    grad_norm = torch.sqrt((dx / step) ** 2 + (dy / step) ** 2 + (dz / step) ** 2 + 1e-6)
    return (grad_norm - 1.0).pow(2).mean()


def _laplacian_smoothness_loss(sdf_vol: torch.Tensor) -> torch.Tensor:
    """3D discrete Laplacian smoothness prior."""
    center = sdf_vol[:, :, 1:-1, 1:-1, 1:-1]
    neighbors = (
        sdf_vol[:, :, :-2, 1:-1, 1:-1]
        + sdf_vol[:, :, 2:, 1:-1, 1:-1]
        + sdf_vol[:, :, 1:-1, :-2, 1:-1]
        + sdf_vol[:, :, 1:-1, 2:, 1:-1]
        + sdf_vol[:, :, 1:-1, 1:-1, :-2]
        + sdf_vol[:, :, 1:-1, 1:-1, 2:]
    ) / 6.0
    return (center - neighbors).pow(2).mean()


class PixelAlignedRefiner:
    """Differentiable Pixel-Aligned Surface Snap optimizer (fast on Apple Silicon MPS/CPU)."""

    def __init__(self, cfg: RefinementConfig | None = None) -> None:
        self.cfg = cfg or RefinementConfig()

    def refine_sdf(
        self,
        initial_sdf: torch.Tensor,
        images: torch.Tensor,
        c2w: torch.Tensor,
        masks: torch.Tensor | None = None,
        fov_deg: float = 49.1,
        bounds: tuple[float, float] = (-1.0, 1.0),
    ) -> torch.Tensor:
        """Refine a 3D SDF [1, 1, R, R, R] so its silhouettes lock to the input image(s).

        Args:
            initial_sdf: [1, 1, R, R, R] starting SDF (negative inside, positive outside).
            images: [1, V, 3, H, W] input view(s) in [0, 1].
            c2w: [1, V, 4, 4] camera-to-world matrices.
            masks: Optional [1, V, 1, H, W] foreground masks in [0, 1].
        """
        if not self.cfg.enabled or self.cfg.steps <= 0:
            return initial_sdf

        device = initial_sdf.device
        dtype = initial_sdf.dtype
        R = initial_sdf.shape[-1]

        if masks is None:
            masks = estimate_foreground_mask(images)
        masks_v = masks[0].to(device=device, dtype=dtype)  # [V, 1, H, W]
        c2w_v = c2w[0].to(device=device, dtype=dtype)      # [V, 4, 4]
        V = c2w_v.shape[0]

        # Build 3D grid coordinates in world space
        coords_1d = torch.linspace(bounds[0], bounds[1], R, device=device, dtype=dtype)
        gx, gy, gz = torch.meshgrid(coords_1d, coords_1d, coords_1d, indexing="ij")
        pts_world = torch.stack([gx, gy, gz], dim=-1).reshape(-1, 3)  # [R^3, 3]

        uv_norm, depth = project_points_to_cameras(pts_world, c2w_v, fov_deg=fov_deg)  # [V, R^3, 2]
        in_bounds = (
            (uv_norm[..., 0].abs() <= 1.0)
            & (uv_norm[..., 1].abs() <= 1.0)
            & (depth > 0.0)
        )

        # Sample silhouette masks at every projected 3D grid point
        grid_sample_uv = uv_norm.view(V, R * R * R, 1, 2)
        sampled_masks = F.grid_sample(
            masks_v,
            grid_sample_uv,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        ).view(V, R * R * R)  # [V, R^3]
        sampled_masks = sampled_masks * in_bounds.to(dtype)

        # Visual-hull consistency across all V views:
        # A 3D point is inside the visual hull only if ALL views see foreground (min across views).
        hull_prob = sampled_masks.min(dim=0).values.view(1, 1, R, R, R)  # [1, 1, R, R, R]
        if V == 1:
            # Bound unseen depth along the single camera ray with a smooth spherical prior
            prior_occ = torch.sigmoid(-10.0 * initial_sdf.detach())
            hull_prob = hull_prob * prior_occ

        # Convert probability in [0, 1] -> soft target SDF sign (-0.15 inside, +0.15 outside)
        target_sign = (0.5 - hull_prob) * 0.4

        sdf_param = initial_sdf.detach().clone().requires_grad_(True)
        prior_sdf = initial_sdf.detach()
        optimizer = torch.optim.Adam([sdf_param], lr=self.cfg.lr)

        # Weight stronger prior preservation for single-view (V=1) vs multi-view (V>1)
        prior_weight = 0.35 if V == 1 else 0.08

        for _ in range(self.cfg.steps):
            optimizer.zero_grad()

            # Differentiable occupancy from SDF: occ = sigmoid(-k * sdf)
            occ = torch.sigmoid(-18.0 * sdf_param)
            sil_loss = F.binary_cross_entropy(occ.clamp(1e-5, 1.0 - 1e-5), hull_prob.clamp(0.0, 1.0))
            sign_loss = F.smooth_l1_loss(sdf_param, target_sign)
            prior_loss = F.mse_loss(sdf_param, prior_sdf)
            eik_loss = _eikonal_loss(sdf_param)
            smooth_loss = _laplacian_smoothness_loss(sdf_param)

            loss = (
                self.cfg.silhouette_weight * (sil_loss + 0.5 * sign_loss)
                + prior_weight * prior_loss
                + self.cfg.eikonal_weight * eik_loss
                + self.cfg.smoothness_weight * smooth_loss
            )
            loss.backward()
            optimizer.step()

        # Guarantee watertight closure by ensuring outer boundary shell is outside (> 0)
        refined = sdf_param.detach().clone()
        refined[:, :, 0, :, :] = refined[:, :, 0, :, :].clamp(min=0.05)
        refined[:, :, -1, :, :] = refined[:, :, -1, :, :].clamp(min=0.05)
        refined[:, :, :, 0, :] = refined[:, :, :, 0, :].clamp(min=0.05)
        refined[:, :, :, -1, :] = refined[:, :, :, -1, :].clamp(min=0.05)
        refined[:, :, :, :, 0] = refined[:, :, :, :, 0].clamp(min=0.05)
        refined[:, :, :, :, -1] = refined[:, :, :, :, -1].clamp(min=0.05)
        return refined


@torch.no_grad()
def backproject_colors_to_vertices(
    vertices: np.ndarray,
    vertex_normals: np.ndarray,
    images: torch.Tensor,
    c2w: torch.Tensor,
    fov_deg: float = 49.1,
) -> np.ndarray:
    """View-weighted pixel-aligned RGB back-projection onto mesh vertices [N, 3] in [0, 1].

    Each vertex samples exact high-resolution colors from the view(s) facing it
    most directly (cosine normal-to-camera weighting), preserving sharp texture detail.
    """
    if len(vertices) == 0:
        return np.zeros((0, 3), dtype=np.float32)

    device = images.device
    dtype = images.dtype
    imgs_v = images[0] if images.ndim == 5 else images  # [V, 3, H, W]
    c2w_v = c2w[0] if c2w.ndim == 4 else c2w           # [V, 4, 4]
    V = imgs_v.shape[0]

    pts = torch.from_numpy(vertices.astype(np.float32)).to(device=device, dtype=dtype)
    nrms = F.normalize(
        torch.from_numpy(vertex_normals.astype(np.float32)).to(device=device, dtype=dtype),
        dim=-1,
    )

    uv_norm, depth = project_points_to_cameras(pts, c2w_v, fov_deg=fov_deg)  # [V, N, 2]
    sampled_rgb = F.grid_sample(
        imgs_v,
        uv_norm.view(V, -1, 1, 2),
        mode="bilinear",
        padding_mode="border",
        align_corners=False,
    ).view(V, 3, -1).permute(0, 2, 1)  # [V, N, 3]

    # View-facing weight: max(dot(normal, dir_to_camera), 0)^2
    cam_pos = c2w_v[:, :3, 3]  # [V, 3]
    view_dirs = F.normalize(cam_pos[:, None, :] - pts[None, :, :], dim=-1)  # [V, N, 3]
    facing = (view_dirs * nrms[None, :, :]).sum(dim=-1).clamp(min=0.05).pow(2)

    in_frame = (
        (uv_norm[..., 0].abs() <= 1.0)
        & (uv_norm[..., 1].abs() <= 1.0)
        & (depth > 0.0)
    ).to(dtype)

    weights = facing * in_frame + 1e-4
    weights = weights / weights.sum(dim=0, keepdim=True)
    blended_rgb = (sampled_rgb * weights.unsqueeze(-1)).sum(dim=0)  # [N, 3]
    return blended_rgb.clamp(0.0, 1.0).cpu().numpy()
