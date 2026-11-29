"""Unified 8-Channel Intrinsic PBR Neural Field & Differentiable Cook-Torrance GGX Shader.

Decodes clean, de-lit physically-based materials directly from the sparse 3D latent:
  - Albedo (3 ch, [0, 1])
  - Roughness (1 ch, [0.05, 1.0])
  - Metallic (1 ch, [0, 1])
  - Tangent-space micro-normal perturbation (3 ch, unit vector)

Using a differentiable GGX shader during training/distillation prevents baked-in
shadows and highlights, producing studio-ready .glb / .usdz assets.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class IntrinsicPBRField(nn.Module):
    """Decodes 8-channel intrinsic PBR attributes from 3D surface latent features."""

    def __init__(self, latent_dim: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, latent_dim // 2),
            nn.SiLU(),
            nn.Linear(latent_dim // 2, 8),
        )

    def forward(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        """Map [..., latent_dim] -> dict of intrinsic PBR maps."""
        raw = self.net(features)
        albedo = torch.sigmoid(raw[..., 0:3])
        roughness = 0.05 + 0.95 * torch.sigmoid(raw[..., 3:4])
        metallic = torch.sigmoid(raw[..., 4:5])
        tangent_normal = F.normalize(raw[..., 5:8] + torch.tensor([0.0, 0.0, 1.0], device=raw.device, dtype=raw.dtype), dim=-1)
        return {
            "albedo": albedo,
            "roughness": roughness,
            "metallic": metallic,
            "tangent_normal": tangent_normal,
        }


class DifferentiableGGXShader(nn.Module):
    """Physically-based differentiable Cook-Torrance GGX microfacet BRDF shader."""

    def __init__(self, ambient_strength: float = 0.18) -> None:
        super().__init__()
        self.ambient_strength = ambient_strength

    def forward(
        self,
        albedo: torch.Tensor,
        roughness: torch.Tensor,
        metallic: torch.Tensor,
        normal: torch.Tensor,
        view_dir: torch.Tensor,
        light_dir: torch.Tensor,
        light_color: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Evaluate physically-based RGB radiance [..., 3] in [0, 1]."""
        N = F.normalize(normal, dim=-1)
        V = F.normalize(view_dir, dim=-1)
        L = F.normalize(light_dir, dim=-1)
        H = F.normalize(V + L, dim=-1)

        if light_color is None:
            light_color = torch.ones_like(albedo)

        NdotL = (N * L).sum(dim=-1, keepdim=True).clamp(min=1e-4)
        NdotV = (N * V).sum(dim=-1, keepdim=True).clamp(min=1e-4)
        NdotH = (N * H).sum(dim=-1, keepdim=True).clamp(min=1e-4)
        HdotV = (H * V).sum(dim=-1, keepdim=True).clamp(min=1e-4)

        # GGX Normal Distribution Function (Trowbridge-Reitz)
        alpha = roughness * roughness
        alpha2 = (alpha * alpha).clamp(min=1e-4)
        denom = (NdotH * NdotH) * (alpha2 - 1.0) + 1.0
        D = alpha2 / (math.pi * denom * denom + 1e-6)

        # Schlick-GGX Geometry Attenuation
        k = ((roughness + 1.0) ** 2) / 8.0
        G_v = NdotV / (NdotV * (1.0 - k) + k + 1e-6)
        G_l = NdotL / (NdotL * (1.0 - k) + k + 1e-6)
        G = G_v * G_l

        # Fresnel-Schlick
        F0 = 0.04 * (1.0 - metallic) + albedo * metallic
        F_term = F0 + (1.0 - F0) * ((1.0 - HdotV).clamp(min=0.0) ** 5)

        specular = (D * G * F_term) / (4.0 * NdotV * NdotL + 1e-5)
        k_d = (1.0 - F_term) * (1.0 - metallic)
        diffuse = k_d * albedo / math.pi

        radiance = (diffuse + specular) * light_color * NdotL + self.ambient_strength * albedo
        # Reinhard tone mapping
        return (radiance / (1.0 + radiance)).clamp(0.0, 1.0)
