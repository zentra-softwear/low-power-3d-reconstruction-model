"""1-to-4 Step Consistency Rectified Flow 3D Scheduler.

Rectified Flow learns straight ODE trajectories from Gaussian noise x_0 ~ N(0, I)
to target 3D HOWL latents x_1:
    x_t = (1 - t) * x_0 + t * x_1
    v_target = x_1 - x_0

Because trajectories are straight, sampling converges in just 1 to 4 Euler/Heun
steps instead of 30-50 DDPM diffusion steps — a 10x+ speedup on Apple Silicon.
"""

from __future__ import annotations

from typing import Callable

import torch


class RectifiedFlow3DScheduler:
    """Straight-path Rectified Flow interpolation, training target, and 1-4 step ODE sampler."""

    def __init__(self, num_inference_steps: int = 4) -> None:
        self.num_inference_steps = max(1, num_inference_steps)

    @staticmethod
    def sample_timesteps(batch_size: int, device: torch.device, logit_normal: bool = True) -> torch.Tensor:
        """Sample continuous timesteps t in (0, 1). Logit-normal focuses capacity on mid-trajectories."""
        if logit_normal:
            u = torch.randn(batch_size, device=device)
            return torch.sigmoid(u).clamp(1e-4, 1.0 - 1e-4)
        return torch.rand(batch_size, device=device).clamp(1e-4, 1.0 - 1e-4)

    @staticmethod
    def interpolate(x0: torch.Tensor, x1: torch.Tensor, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute noisy state x_t and exact velocity target v = x_1 - x_0."""
        view_shape = [t.shape[0]] + [1] * (x1.ndim - 1)
        t_view = t.view(*view_shape)
        x_t = (1.0 - t_view) * x0 + t_view * x1
        v_target = x1 - x0
        return x_t, v_target

    @torch.no_grad()
    def sample(
        self,
        velocity_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        shape: tuple[int, ...],
        device: torch.device,
        dtype: torch.dtype = torch.float32,
        num_steps: int | None = None,
        use_heun: bool = True,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Integrate dx/dt = v_theta(x_t, t) from t=0 to t=1 in 1..4 steps."""
        steps = num_steps or self.num_inference_steps
        x = torch.randn(shape, device=device, dtype=dtype, generator=generator)
        ts = torch.linspace(0.0, 1.0, steps + 1, device=device, dtype=dtype)
        batch_size = shape[0]

        for i in range(steps):
            t_cur = ts[i]
            t_next = ts[i + 1]
            dt = t_next - t_cur

            t_vec = torch.full((batch_size,), float(t_cur), device=device, dtype=dtype)
            v1 = velocity_fn(x, t_vec)

            if use_heun and i < steps - 1:
                x_euler = x + dt * v1
                t_next_vec = torch.full((batch_size,), float(t_next), device=device, dtype=dtype)
                v2 = velocity_fn(x_euler, t_next_vec)
                x = x + 0.5 * dt * (v1 + v2)
            else:
                x = x + dt * v1

        return x
