"""Loss functions for AETHER-3D Rectified Flow, Wavelet HOWL, and Intrinsic PBR."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from aether3d.core.wavelet_octree import haar_dwt3d
from aether3d.models.pbr_field import DifferentiableGGXShader


class AetherTrainingLoss(nn.Module):
    """Combined multi-objective loss for AETHER-3D training and Teacher-Student distillation."""

    def __init__(
        self,
        wavelet_weight: float = 1.0,
        eikonal_weight: float = 0.1,
        pbr_weight: float = 0.5,
    ) -> None:
        super().__init__()
        self.wavelet_weight = wavelet_weight
        self.eikonal_weight = eikonal_weight
        self.pbr_weight = pbr_weight
        self.ggx_shader = DifferentiableGGXShader()

    @staticmethod
    def rectified_flow_loss(v_pred: torch.Tensor, v_target: torch.Tensor) -> torch.Tensor:
        return F.mse_loss(v_pred, v_target)

    @staticmethod
    def eikonal_loss(sdf: torch.Tensor) -> torch.Tensor:
        dx = sdf[:, :, 1:, :-1, :-1] - sdf[:, :, :-1, :-1, :-1]
        dy = sdf[:, :, :-1, 1:, :-1] - sdf[:, :, :-1, :-1, :-1]
        dz = sdf[:, :, :-1, :-1, 1:] - sdf[:, :, :-1, :-1, :-1]
        step = 2.0 / max(sdf.shape[-1] - 1, 1)
        grad_norm = torch.sqrt((dx / step) ** 2 + (dy / step) ** 2 + (dz / step) ** 2 + 1e-6)
        return (grad_norm - 1.0).pow(2).mean()

    def forward(
        self,
        v_pred: torch.Tensor,
        v_target: torch.Tensor,
        decoded_outputs: dict[str, torch.Tensor],
        target_sdf_medium: torch.Tensor,
        target_albedo: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Compute total loss and individual metric breakdown."""
        flow_loss = self.rectified_flow_loss(v_pred, v_target)

        # Ground-truth Haar wavelet decomposition of medium-res SDF
        _, gt_details = haar_dwt3d(target_sdf_medium)
        wavelet_loss = F.l1_loss(decoded_outputs["wavelet_details"], gt_details)
        sdf_recon_loss = F.l1_loss(decoded_outputs["medium_sdf"], target_sdf_medium)
        eik_loss = self.eikonal_loss(decoded_outputs["medium_sdf"])

        # Intrinsic PBR loss with differentiable GGX shading consistency
        pbr = decoded_outputs["pbr"]
        albedo_pred = pbr["albedo"]  # [B, 3, R, R, R]
        albedo_loss = F.l1_loss(albedo_pred, target_albedo)

        # Evaluate GGX shader on surface samples to ensure physically plausible roughness/metallic
        B = albedo_pred.shape[0]
        a_flat = albedo_pred.flatten(2).transpose(1, 2)             # [B, R^3, 3]
        r_flat = pbr["roughness"].flatten(2).transpose(1, 2)        # [B, R^3, 1]
        m_flat = pbr["metallic"].flatten(2).transpose(1, 2)         # [B, R^3, 1]
        n_flat = pbr["tangent_normal"].flatten(2).transpose(1, 2)   # [B, R^3, 3]
        view_dir = torch.tensor([0.0, 0.0, 1.0], device=a_flat.device, dtype=a_flat.dtype).view(1, 1, 3).expand_as(a_flat)
        light_dir = torch.tensor([0.5, 0.7, 0.5], device=a_flat.device, dtype=a_flat.dtype).view(1, 1, 3).expand_as(a_flat)
        shaded_pred = self.ggx_shader(a_flat, r_flat, m_flat, n_flat, view_dir, light_dir)
        shaded_gt = self.ggx_shader(
            target_albedo.flatten(2).transpose(1, 2),
            torch.full_like(r_flat, 0.5),
            torch.zeros_like(m_flat),
            view_dir,
            view_dir,
            light_dir,
        )
        ggx_loss = F.l1_loss(shaded_pred, shaded_gt)

        total = (
            flow_loss
            + self.wavelet_weight * (wavelet_loss + sdf_recon_loss)
            + self.eikonal_weight * eik_loss
            + self.pbr_weight * (albedo_loss + 0.25 * ggx_loss)
        )
        return {
            "total": total,
            "flow": flow_loss.detach(),
            "wavelet": wavelet_loss.detach(),
            "eikonal": eik_loss.detach(),
            "pbr": (albedo_loss + 0.25 * ggx_loss).detach(),
        }
