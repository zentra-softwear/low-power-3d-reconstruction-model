"""End-to-End AETHER-3D Model.

Combines:
  1. Multi-View Plücker-Ray Vision Encoder (supports 1 or N images seamlessly)
  2. 3D Hilbert-Curve Bidirectional Selective State-Space (Mamba-style) Backbone
  3. 1-to-4 Step Consistency Rectified Flow for coarse topology (Level 0)
  4. Deterministic 1-pass HOWL Sparse Wavelet Up-Sampler (Level 0 -> Level 1 -> Level 2)
  5. Unified 8-channel Intrinsic PBR Field
"""

from __future__ import annotations

import torch
import torch.nn as nn

from aether3d.config import ModelConfig
from aether3d.core.hilbert3d import hilbert3d_order_indices
from aether3d.core.wavelet_octree import SparseWaveletOctree, haar_idwt3d
from aether3d.models.hilbert_ssm import HilbertSSMBackbone
from aether3d.models.pbr_field import IntrinsicPBRField
from aether3d.models.rectified_flow import RectifiedFlow3DScheduler
from aether3d.models.vision_encoder import MultiViewPluckerVisionEncoder


class WaveletDetailUpSampler(nn.Module):
    """Deterministic 1-pass predictor for sparse 7-subband 3D Haar wavelet details."""

    def __init__(self, latent_dim: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv3d(latent_dim + 1, latent_dim // 2, kernel_size=3, padding=1),
            nn.GroupNorm(8, latent_dim // 2),
            nn.SiLU(),
            nn.Conv3d(latent_dim // 2, 7, kernel_size=1),
        )

    def forward(self, coarse_sdf: torch.Tensor, coarse_feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict 7 Haar wavelet detail subbands and reconstruct 2x higher resolution SDF."""
        x = torch.cat([coarse_sdf, coarse_feat], dim=1)  # [B, D+1, R, R, R]
        details = self.conv(x).unsqueeze(1)  # [B, 1, 7, R, R, R]
        fine_sdf = haar_idwt3d(coarse_sdf, details)  # [B, 1, 2R, 2R, 2R]
        return fine_sdf, details


class AETHER3DModel(nn.Module):
    """Complete AETHER-3D low-power image-to-3D neural architecture."""

    def __init__(self, cfg: ModelConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or ModelConfig()
        R = self.cfg.coarse_res
        D = self.cfg.latent_dim

        # Precompute exact 3D Hilbert Space-Filling Curve permutations for coarse grid
        fwd_perm, inv_perm = hilbert3d_order_indices(R)
        self.register_buffer("hilbert_fwd", fwd_perm)
        self.register_buffer("hilbert_inv", inv_perm)

        # Learned 3D positional embeddings on the coarse grid
        self.pos_embed = nn.Parameter(torch.randn(1, R ** 3, D) * 0.02)

        # 1. Multi-view Plücker Vision Encoder
        self.vision_encoder = MultiViewPluckerVisionEncoder(
            vision_dim=self.cfg.vision_dim,
            patch_size=self.cfg.patch_size,
        )
        self.vision_to_latent = (
            nn.Linear(self.cfg.vision_dim, D)
            if self.cfg.vision_dim != D
            else nn.Identity()
        )

        # 2. Latent projection for Rectified Flow (coarse SDF + 3D latent channels)
        self.flow_channels = 4  # 1 SDF channel + 3 compact geometric/appearance latent channels
        self.in_latent_proj = nn.Linear(self.flow_channels, D)

        # 3. O(N) Bidirectional Hilbert-SSM Backbone
        self.backbone = HilbertSSMBackbone(
            dim=D,
            state_dim=self.cfg.ssm_state_dim,
            num_layers=self.cfg.num_layers,
            cross_attn_every=self.cfg.cross_attn_every,
            num_heads=self.cfg.num_heads,
        )

        # Velocity head for Rectified Flow
        self.velocity_head = nn.Linear(D, self.flow_channels)

        # Feature lift for deterministic Wavelet upsampling & PBR decoding
        self.latent_to_feat = nn.Sequential(
            nn.Linear(self.flow_channels, D),
            nn.SiLU(),
            nn.Linear(D, D),
        )
        self.wavelet_up1 = WaveletDetailUpSampler(D)
        self.pbr_field = IntrinsicPBRField(latent_dim=D)
        self.scheduler = RectifiedFlow3DScheduler(num_inference_steps=self.cfg.flow_steps)

    def encode_views(
        self,
        images: torch.Tensor,
        c2w: torch.Tensor | None = None,
        fov_deg: float = 49.1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        tokens, global_cond = self.vision_encoder(images, c2w=c2w, fov_deg=fov_deg)
        return self.vision_to_latent(tokens), self.vision_to_latent(global_cond)

    def predict_velocity(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        vision_tokens: torch.Tensor,
        global_cond: torch.Tensor,
    ) -> torch.Tensor:
        """Predict Rectified Flow velocity field v_theta(x_t, t) in Hilbert-serialized order.

        Args:
            x_t: [B, flow_channels, R, R, R] noisy coarse 3D volume.
            t: [B] continuous timesteps in [0, 1].
        """
        B, C, R, _, _ = x_t.shape
        # Flatten raster [B, R^3, C] -> reorder along 3D Hilbert curve
        flat = x_t.flatten(2).transpose(1, 2)  # [B, R^3, C]
        hilbert_seq = flat[:, self.hilbert_fwd, :]

        h = self.in_latent_proj(hilbert_seq) + self.pos_embed[:, self.hilbert_fwd, :]
        h = self.backbone(h, t=t, global_cond=global_cond, vision_tokens=vision_tokens)
        v_hilbert = self.velocity_head(h)

        # Map back from 3D Hilbert curve -> 3D raster grid
        v_raster = v_hilbert[:, self.hilbert_inv, :]
        return v_raster.transpose(1, 2).view(B, C, R, R, R)

    def decode_geometry_and_pbr(
        self,
        coarse_latent: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Decode coarse 3D latent into multi-scale HOWL SDF + intrinsic PBR volume."""
        B, C, R, _, _ = coarse_latent.shape
        coarse_sdf = coarse_latent[:, 0:1]  # [B, 1, R, R, R]

        flat = coarse_latent.flatten(2).transpose(1, 2)  # [B, R^3, C]
        feats = self.latent_to_feat(flat)  # [B, R^3, D]
        feat_vol = feats.transpose(1, 2).view(B, -1, R, R, R)

        # Deterministic 1-pass wavelet upsampling (R -> 2R)
        medium_sdf, wavelet_details = self.wavelet_up1(coarse_sdf, feat_vol)

        # Unified 8-channel Intrinsic PBR field
        pbr_flat = self.pbr_field(feats)
        pbr_vols = {
            k: v.transpose(1, 2).view(B, -1, R, R, R)
            for k, v in pbr_flat.items()
        }

        return {
            "coarse_sdf": coarse_sdf,
            "medium_sdf": medium_sdf,
            "wavelet_details": wavelet_details,
            "pbr": pbr_vols,
        }

    @torch.no_grad()
    def generate(
        self,
        images: torch.Tensor,
        c2w: torch.Tensor | None = None,
        num_steps: int | None = None,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        """End-to-end 1-to-4 step local 3D generation from 1 or N images."""
        vision_tokens, global_cond = self.encode_views(images, c2w=c2w)
        B = vision_tokens.shape[0]
        R = self.cfg.coarse_res

        def velocity_fn(x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
            return self.predict_velocity(x_t, t, vision_tokens, global_cond)

        coarse_latent = self.scheduler.sample(
            velocity_fn=velocity_fn,
            shape=(B, self.flow_channels, R, R, R),
            device=vision_tokens.device,
            dtype=vision_tokens.dtype,
            num_steps=num_steps or self.cfg.flow_steps,
            generator=generator,
        )
        outputs = self.decode_geometry_and_pbr(coarse_latent)
        outputs["coarse_latent"] = coarse_latent
        return outputs

    def compress_sdf_to_howl(self, sdf: torch.Tensor) -> SparseWaveletOctree:
        """Compress generated SDF into narrow-band sparse HOWL octree representation."""
        band = self.cfg.surface_band
        narrow_sdf = sdf[0:1].clamp(-band, band)
        return SparseWaveletOctree.from_dense_sdf(
            narrow_sdf,
            num_levels=1,
            threshold=self.cfg.wavelet_threshold,
        )
