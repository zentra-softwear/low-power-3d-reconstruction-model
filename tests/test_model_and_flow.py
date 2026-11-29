"""Tests for AETHER3DModel (Single-View & Multi-View), Rectified Flow, and PBR GGX."""

from __future__ import annotations

import torch

from aether3d.config import ModelConfig
from aether3d.models.aether_model import AETHER3DModel
from aether3d.models.pbr_field import DifferentiableGGXShader


def _tiny_cfg() -> ModelConfig:
    return ModelConfig(
        coarse_res=8,
        medium_res=16,
        fine_res=32,
        image_size=64,
        vision_dim=64,
        latent_dim=64,
        ssm_state_dim=16,
        num_layers=2,
        cross_attn_every=2,
        num_heads=4,
        flow_steps=2,
    )


def test_single_view_and_multi_view_generation() -> None:
    cfg = _tiny_cfg()
    model = AETHER3DModel(cfg).eval()

    # Single-view [B=1, V=1, 3, 64, 64]
    img_single = torch.rand(1, 1, 3, 64, 64)
    out1 = model.generate(img_single, num_steps=2)
    assert out1["coarse_sdf"].shape == (1, 1, 8, 8, 8)
    assert out1["medium_sdf"].shape == (1, 1, 16, 16, 16)
    assert out1["pbr"]["albedo"].shape == (1, 3, 8, 8, 8)
    assert out1["pbr"]["roughness"].min().item() >= 0.049
    assert out1["pbr"]["metallic"].min().item() >= 0.0

    # Multi-view [B=1, V=4, 3, 64, 64] — exact same weights!
    img_multi = torch.rand(1, 4, 3, 64, 64)
    out4 = model.generate(img_multi, num_steps=2)
    assert out4["medium_sdf"].shape == (1, 1, 16, 16, 16)


def test_differentiable_ggx_shader() -> None:
    shader = DifferentiableGGXShader()
    albedo = torch.rand(2, 16, 3, requires_grad=True)
    roughness = torch.full((2, 16, 1), 0.3, requires_grad=True)
    metallic = torch.full((2, 16, 1), 0.8, requires_grad=True)
    normal = torch.tensor([0.0, 0.0, 1.0]).view(1, 1, 3).expand(2, 16, 3)
    view = torch.tensor([0.0, 0.0, 1.0]).view(1, 1, 3).expand(2, 16, 3)
    light = torch.tensor([0.3, 0.4, 0.85]).view(1, 1, 3).expand(2, 16, 3)

    rgb = shader(albedo, roughness, metallic, normal, view, light)
    assert rgb.shape == (2, 16, 3)
    assert rgb.min().item() >= 0.0 and rgb.max().item() <= 1.0
    rgb.sum().backward()
    assert albedo.grad is not None and roughness.grad is not None and metallic.grad is not None
