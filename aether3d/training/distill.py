"""Teacher-Student Rectified Flow + BitNet 1.58-bit QAT Distillation Trainer."""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from aether3d.core.quantization import quantize_model_linear_layers
from aether3d.engine.device import detect_best_device
from aether3d.models.aether_model import AETHER3DModel
from aether3d.training.losses import AetherTrainingLoss


class AetherDistillationTrainer:
    """Trains or distills AETHER-3D using Rectified Flow + HOWL Wavelet + PBR + QAT."""

    def __init__(
        self,
        model: AETHER3DModel,
        lr: float = 3e-4,
        weight_decay: float = 1e-2,
        grad_clip: float = 1.0,
        device: torch.device | None = None,
    ) -> None:
        self.device = device or detect_best_device()
        self.model = model.to(self.device)
        self.criterion = AetherTrainingLoss().to(self.device)
        self.lr = lr
        self.weight_decay = weight_decay
        self.grad_clip = grad_clip
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=lr, weight_decay=weight_decay
        )
        self._qat_enabled = False

    def enable_bitnet_qat(self) -> None:
        """Convert nn.Linear layers to BitNet b1.58 TernaryLinear for QAT fine-tuning."""
        if self._qat_enabled:
            return
        quantize_model_linear_layers(self.model, mode="bitnet158")
        self.model.to(self.device)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=self.lr * 0.5, weight_decay=self.weight_decay
        )
        self._qat_enabled = True

    def train_step(self, batch: dict[str, torch.Tensor]) -> dict[str, float]:
        self.model.train()
        images = batch["images"].to(self.device)
        c2w = batch["c2w"].to(self.device)
        x1 = batch["target_coarse_latent"].to(self.device)
        target_sdf_med = batch["target_sdf_medium"].to(self.device)
        target_albedo = batch["target_albedo"].to(self.device)

        B = x1.shape[0]
        x0 = torch.randn_like(x1)
        t = self.model.scheduler.sample_timesteps(B, device=self.device)
        x_t, v_target = self.model.scheduler.interpolate(x0, x1, t)

        vision_tokens, global_cond = self.model.encode_views(images, c2w=c2w)
        v_pred = self.model.predict_velocity(x_t, t, vision_tokens, global_cond)

        # Predict clean x1 estimate from velocity: x1_hat = x_t + (1 - t) * v_pred
        t_view = t.view(B, 1, 1, 1, 1)
        x1_hat = x_t + (1.0 - t_view) * v_pred
        decoded = self.model.decode_geometry_and_pbr(x1_hat)

        losses = self.criterion(
            v_pred=v_pred,
            v_target=v_target,
            decoded_outputs=decoded,
            target_sdf_medium=target_sdf_med,
            target_albedo=target_albedo,
        )

        self.optimizer.zero_grad()
        losses["total"].backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
        self.optimizer.step()

        return {k: float(v.item()) for k, v in losses.items()}

    def fit(
        self,
        dataset: Dataset,
        epochs: int = 5,
        batch_size: int = 4,
        qat_start_epoch: int | None = None,
        save_path: str | Path | None = None,
    ) -> list[dict[str, float]]:
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        history: list[dict[str, float]] = []

        for epoch in range(1, epochs + 1):
            if qat_start_epoch is not None and epoch == qat_start_epoch:
                self.enable_bitnet_qat()

            epoch_totals: dict[str, float] = {}
            num_batches = 0
            for batch in loader:
                metrics = self.train_step(batch)
                for k, v in metrics.items():
                    epoch_totals[k] = epoch_totals.get(k, 0.0) + v
                num_batches += 1

            avg_metrics = {k: v / max(num_batches, 1) for k, v in epoch_totals.items()}
            avg_metrics["epoch"] = float(epoch)
            history.append(avg_metrics)

        if save_path is not None:
            out = Path(save_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model_state_dict": self.model.state_dict(),
                    "config": self.model.cfg.__dict__,
                    "history": history,
                },
                out,
            )
        return history
