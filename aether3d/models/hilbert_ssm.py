"""Bidirectional Hilbert-Curve Selective State-Space Model (Mamba-style O(N) 3D Backbone).

Instead of O(N^2) 3D self-attention over thousands of voxels, AETHER-3D serializes
3D tokens along a 3D Hilbert Space-Filling Curve and processes them with a
hardware-portable Bidirectional Selective State-Space Layer (pure PyTorch / MPS / MLX
compatible, zero CUDA-only extensions required) interleaved with sparse cross-attention
to multi-view visual tokens.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SelectiveStateSpace1D(nn.Module):
    """Hardware-portable Selective State-Space (Mamba-style) O(N) sequence mixer.

    Uses input-dependent gating (delta, decay, B, C) with a fast chunked parallel
    prefix formulation that runs efficiently on Apple MPS, MLX, CPU, and CUDA.
    """

    def __init__(self, dim: int, state_dim: int = 32, chunk_size: int = 64) -> None:
        super().__init__()
        self.dim = dim
        self.state_dim = state_dim
        self.chunk_size = chunk_size

        self.in_proj = nn.Linear(dim, dim * 2)
        self.conv1d = nn.Conv1d(dim, dim, kernel_size=3, padding=1, groups=dim)

        # Input-dependent selective parameters: decay gate (dt), input proj (B), output proj (C)
        self.dt_proj = nn.Linear(dim, dim)
        self.b_proj = nn.Linear(dim, state_dim)
        self.c_proj = nn.Linear(dim, state_dim)
        self.d_skip = nn.Parameter(torch.ones(dim))
        self.out_proj = nn.Linear(dim, dim)

    def _selective_scan(self, u: torch.Tensor) -> torch.Tensor:
        """Vectorized chunked linear recurrence: h_t = a_t * h_{t-1} + (1 - a_t) * x_t."""
        B, L, D = u.shape
        # Decay factor a_t in (0, 1) via sigmoid (unconditionally stable)
        decay = torch.sigmoid(self.dt_proj(u))  # [B, L, D]
        b_gate = torch.tanh(self.b_proj(u))     # [B, L, S]
        c_gate = torch.tanh(self.c_proj(u))     # [B, L, S]

        # Project input into compact selective modulation
        mod = torch.einsum("bls,bls->bl", b_gate, c_gate).unsqueeze(-1)  # [B, L, 1]
        x_in = u * (1.0 - decay) * (1.0 + 0.1 * mod)

        # Process in chunks for fast vectorized prefix-sum on MPS/CPU/CUDA
        pad_len = (self.chunk_size - (L % self.chunk_size)) % self.chunk_size
        if pad_len > 0:
            decay = F.pad(decay, (0, 0, 0, pad_len), value=1.0)
            x_in = F.pad(x_in, (0, 0, 0, pad_len), value=0.0)

        num_chunks = decay.shape[1] // self.chunk_size
        decay_c = decay.view(B, num_chunks, self.chunk_size, D)
        x_c = x_in.view(B, num_chunks, self.chunk_size, D)

        # Within-chunk recurrence (parallel over B and num_chunks!)
        h_chunks = []
        h_local = torch.zeros((B, num_chunks, D), device=u.device, dtype=u.dtype)
        for step in range(self.chunk_size):
            h_local = decay_c[:, :, step] * h_local + x_c[:, :, step]
            h_chunks.append(h_local)
        h_within = torch.stack(h_chunks, dim=2)  # [B, C, K, D]

        # Propagate carry state across chunks (only num_chunks steps!)
        chunk_decay = decay_c.prod(dim=2)  # [B, C, D]
        cum_decay_within = torch.cumprod(decay_c, dim=2)  # [B, C, K, D]

        carries = [torch.zeros((B, D), device=u.device, dtype=u.dtype)]
        carry = carries[0]
        for c_idx in range(num_chunks - 1):
            carry = chunk_decay[:, c_idx] * carry + h_within[:, c_idx, -1]
            carries.append(carry)
        carry_tensor = torch.stack(carries, dim=1).unsqueeze(2)  # [B, C, 1, D]

        h_full = h_within + cum_decay_within * carry_tensor
        h_full = h_full.view(B, num_chunks * self.chunk_size, D)[:, :L]
        return h_full + u * self.d_skip

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xz = self.in_proj(x)
        x_branch, gate = xz.chunk(2, dim=-1)
        x_conv = self.conv1d(x_branch.transpose(1, 2)).transpose(1, 2)
        x_conv = F.silu(x_conv)
        y = self._selective_scan(x_conv)
        y = y * F.silu(gate)
        return self.out_proj(y)


class BidirectionalHilbertSSMBlock(nn.Module):
    """Bidirectional Hilbert-Curve SSM block + optional Cross-Attention + AdaLN."""

    def __init__(
        self,
        dim: int,
        state_dim: int = 32,
        use_cross_attn: bool = False,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.ssm_fwd = SelectiveStateSpace1D(dim, state_dim=state_dim)
        self.ssm_bwd = SelectiveStateSpace1D(dim, state_dim=state_dim)

        # AdaLN timestep & global conditioning modulation (scale, shift)
        self.ada_ln = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, dim * 2),
        )

        self.use_cross_attn = use_cross_attn
        if use_cross_attn:
            self.norm_ca = nn.LayerNorm(dim)
            self.cross_attn = nn.MultiheadAttention(
                embed_dim=dim, num_heads=num_heads, batch_first=True
            )

        self.norm_ffn = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim),
        )

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        vision_tokens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Process Hilbert-ordered 3D tokens [B, N, D]."""
        scale, shift = self.ada_ln(cond).chunk(2, dim=-1)
        h = self.norm1(x) * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)

        # Bidirectional Hilbert scan: forward + reversed curve pass
        y_fwd = self.ssm_fwd(h)
        y_bwd = torch.flip(self.ssm_bwd(torch.flip(h, dims=[1])), dims=[1])
        x = x + 0.5 * (y_fwd + y_bwd)

        if self.use_cross_attn and vision_tokens is not None:
            q = self.norm_ca(x)
            attn_out, _ = self.cross_attn(q, vision_tokens, vision_tokens, need_weights=False)
            x = x + attn_out

        x = x + self.ffn(self.norm_ffn(x))
        return x


class SinusoidalTimeEmbedding(nn.Module):
    """Continuous timestep embedding for Rectified Flow t in [0, 1]."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=t.dtype) / max(half - 1, 1)
        )
        args = t.unsqueeze(-1) * freqs.unsqueeze(0) * 1000.0
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return self.mlp(emb)


class HilbertSSMBackbone(nn.Module):
    """Full O(N) Bidirectional Hilbert-Mamba-2 3D Backbone."""

    def __init__(
        self,
        dim: int = 256,
        state_dim: int = 32,
        num_layers: int = 6,
        cross_attn_every: int = 2,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        self.time_embed = SinusoidalTimeEmbedding(dim)
        self.layers = nn.ModuleList(
            [
                BidirectionalHilbertSSMBlock(
                    dim=dim,
                    state_dim=state_dim,
                    use_cross_attn=((i + 1) % cross_attn_every == 0),
                    num_heads=num_heads,
                )
                for i in range(num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(dim)

    def forward(
        self,
        x_hilbert: torch.Tensor,
        t: torch.Tensor,
        global_cond: torch.Tensor,
        vision_tokens: torch.Tensor,
    ) -> torch.Tensor:
        cond = self.time_embed(t) + global_cond
        h = x_hilbert
        for layer in self.layers:
            h = layer(h, cond=cond, vision_tokens=vision_tokens)
        return self.final_norm(h)
