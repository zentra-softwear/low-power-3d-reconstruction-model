"""End-to-end integration tests: Multi-view reconstruction -> GLB export & Distillation + QAT."""

from __future__ import annotations

from pathlib import Path

import torch

from aether3d.config import AetherConfig, ModelConfig, QuantizationConfig, RefinementConfig
from aether3d.engine.pipeline import Aether3DPipeline
from aether3d.models.aether_model import AETHER3DModel
from aether3d.training.dataset import Procedural3DDataset
from aether3d.training.distill import AetherDistillationTrainer


def test_end_to_end_multiview_reconstruction_and_glb_export(tmp_path: Path) -> None:
    cfg = AetherConfig(
        model=ModelConfig(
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
        ),
        quantization=QuantizationConfig(mode="int4", group_size=32),
        refinement=RefinementConfig(enabled=True, steps=12, lr=0.05),
    )

    ds = Procedural3DDataset(num_samples=2, num_views=4, image_size=64, medium_res=16)
    sample = ds[0]

    pipeline = Aether3DPipeline(cfg=cfg, device=torch.device("cpu"))
    out_glb = tmp_path / "reconstructed.glb"
    res = pipeline.reconstruct_tensors(
        images=sample["images"].unsqueeze(0),
        c2w=sample["c2w"].unsqueeze(0),
        output_path=out_glb,
        hybrid_zero_shot=True,
    )

    assert out_glb.exists() and out_glb.stat().st_size > 0
    assert len(res.mesh.vertices) > 20
    assert len(res.mesh.faces) > 20
    assert res.vertex_colors.shape == (len(res.mesh.vertices), 3)
    assert res.timings_sec["total_sec"] > 0.0


def test_distillation_trainer_with_bitnet_qat_and_checkpoint(tmp_path: Path) -> None:
    cfg = ModelConfig(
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
    model = AETHER3DModel(cfg)
    ds = Procedural3DDataset(num_samples=4, num_views=2, image_size=64, medium_res=16)
    trainer = AetherDistillationTrainer(model=model, lr=1e-3, device=torch.device("cpu"))

    ckpt = tmp_path / "aether_qat.pt"
    history = trainer.fit(dataset=ds, epochs=2, batch_size=2, qat_start_epoch=2, save_path=ckpt)

    assert len(history) == 2
    assert all(torch.isfinite(torch.tensor(h["total"])) for h in history)
    assert ckpt.exists() and ckpt.stat().st_size > 0
