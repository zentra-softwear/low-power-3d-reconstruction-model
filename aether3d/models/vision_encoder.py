"""Multi-View Plücker-Ray-Conditioned Lightweight Vision Encoder.

By concatenating 6-channel Plücker ray coordinates (moment m = o x d, direction d)
directly with RGB pixels, the exact same lightweight encoder seamlessly handles:
  - Single-image mode (V = 1, canonical frontal camera)
  - Multi-image mode (V = N, arbitrary calibrated or turntable cameras)
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_plucker_rays(
    c2w: torch.Tensor,
    height: int,
    width: int,
    fov_deg: float = 49.1,
) -> torch.Tensor:
    """Compute per-pixel 6D Plücker ray coordinates [B, V, 6, H, W].

    Args:
        c2w: Camera-to-world matrices [B, V, 4, 4] (OpenCV/OpenGL right-handed).
        height: Image height.
        width: Image width.
        fov_deg: Vertical field of view in degrees.

    Returns:
        plucker: [B, V, 6, H, W] where channels 0:3 are o x d and 3:6 are unit d.
    """
    B, V = c2w.shape[:2]
    device, dtype = c2w.device, c2w.dtype

    focal = 0.5 * height / math.tan(0.5 * math.radians(fov_deg))
    ys, xs = torch.meshgrid(
        torch.linspace(0.5, height - 0.5, height, device=device, dtype=dtype),
        torch.linspace(0.5, width - 0.5, width, device=device, dtype=dtype),
        indexing="ij",
    )
    dirs_cam = torch.stack(
        [
            (xs - width * 0.5) / focal,
            -(ys - height * 0.5) / focal,
            -torch.ones_like(xs),
        ],
        dim=-1,
    )  # [H, W, 3]
    dirs_cam = F.normalize(dirs_cam, dim=-1)

    rot = c2w[..., :3, :3]  # [B, V, 3, 3]
    origins = c2w[..., :3, 3]  # [B, V, 3]

    # Transform camera-space ray directions into world space
    dirs_world = torch.einsum("bvij,hwj->bvhwi", rot, dirs_cam)
    dirs_world = F.normalize(dirs_world, dim=-1)

    origins_exp = origins[:, :, None, None, :].expand_as(dirs_world)
    moments = torch.linalg.cross(origins_exp, dirs_world, dim=-1)

    plucker = torch.cat([moments, dirs_world], dim=-1)  # [B, V, H, W, 6]
    return plucker.permute(0, 1, 4, 2, 3).contiguous()


def default_turntable_cameras(
    batch_size: int,
    num_views: int,
    radius: float = 2.2,
    elevation_deg: float = 15.0,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Generate canonical orbit camera-to-world matrices [B, V, 4, 4] looking at origin."""
    elev = math.radians(elevation_deg)
    azimuths = torch.linspace(0.0, 2.0 * math.pi, num_views + 1, device=device, dtype=dtype)[:-1]

    mats = []
    up = torch.tensor([0.0, 1.0, 0.0], device=device, dtype=dtype)
    for az in azimuths:
        cx = radius * math.cos(elev) * torch.sin(az)
        cy = torch.tensor(radius * math.sin(elev), device=device, dtype=dtype)
        cz = radius * math.cos(elev) * torch.cos(az)
        pos = torch.stack([cx, cy, cz])
        forward = F.normalize(-pos, dim=-1)  # looking at origin
        right = F.normalize(torch.linalg.cross(forward, up, dim=-1), dim=-1)
        true_up = torch.linalg.cross(right, forward, dim=-1)

        c2w = torch.eye(4, device=device, dtype=dtype)
        c2w[:3, 0] = right
        c2w[:3, 1] = true_up
        c2w[:3, 2] = -forward  # OpenGL convention: camera looks along -Z
        c2w[:3, 3] = pos
        mats.append(c2w)

    c2w_views = torch.stack(mats, dim=0)  # [V, 4, 4]
    return c2w_views.unsqueeze(0).expand(batch_size, -1, -1, -1).contiguous()


class _DepthwiseSeparableBlock(nn.Module):
    """Low-FLOP ConvNeXt-inspired block optimized for Apple Silicon / ANE."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=5, padding=2, groups=dim)
        self.norm = nn.GroupNorm(8, dim)
        self.pw1 = nn.Conv2d(dim, dim * 2, kernel_size=1)
        self.pw2 = nn.Conv2d(dim * 2, dim, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.dwconv(x)
        x = self.norm(x)
        x = F.gelu(self.pw1(x))
        x = self.pw2(x)
        return residual + x


class MultiViewPluckerVisionEncoder(nn.Module):
    """Encodes 1 or N RGB images + 6D Plücker rays into compact 3D-aware tokens."""

    def __init__(self, vision_dim: int = 256, patch_size: int = 16) -> None:
        super().__init__()
        self.vision_dim = vision_dim
        self.patch_size = patch_size

        # 9 input channels: RGB (3) + Plücker (6)
        mid_dim = vision_dim // 2
        self.stem = nn.Sequential(
            nn.Conv2d(9, mid_dim, kernel_size=4, stride=4),  # /4
            nn.GroupNorm(8, mid_dim),
            nn.GELU(),
            _DepthwiseSeparableBlock(mid_dim),
            nn.Conv2d(mid_dim, vision_dim, kernel_size=4, stride=4),  # /16
            nn.GroupNorm(8, vision_dim),
            nn.GELU(),
            _DepthwiseSeparableBlock(vision_dim),
        )
        self.token_norm = nn.LayerNorm(vision_dim)

    def forward(
        self,
        images: torch.Tensor,
        c2w: torch.Tensor | None = None,
        fov_deg: float = 49.1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode single or multi-view images.

        Args:
            images: [B, V, 3, H, W] in [0, 1] (or [B, 3, H, W] for single view).
            c2w: Optional camera-to-world matrices [B, V, 4, 4].
            fov_deg: Camera vertical FOV.

        Returns:
            tokens: [B, V * P, vision_dim] multi-view visual tokens
            global_cond: [B, vision_dim] pooled global visual conditioning vector
        """
        if images.ndim == 4:
            images = images.unsqueeze(1)
        B, V, _, H, W = images.shape

        if c2w is None:
            c2w = default_turntable_cameras(B, V, device=images.device, dtype=images.dtype)

        plucker = compute_plucker_rays(c2w, H, W, fov_deg=fov_deg)  # [B, V, 6, H, W]
        x = torch.cat([images, plucker], dim=2).reshape(B * V, 9, H, W)

        feats = self.stem(x)  # [B*V, D, H/16, W/16]
        _, D, Hp, Wp = feats.shape
        tokens = feats.flatten(2).transpose(1, 2).reshape(B, V * Hp * Wp, D)
        tokens = self.token_norm(tokens)
        global_cond = tokens.mean(dim=1)
        return tokens, global_cond
