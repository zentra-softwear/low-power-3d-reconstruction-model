"""Exact vectorized 3D Hilbert Space-Filling Curve (Skilling's Algorithm).

Why 3D Hilbert curves?
Standard 3D transformers use quadratic O(N^2) attention or raster/Z-order flattening
that introduces massive spatial discontinuities. Serializing active sparse octree
voxels along a 3D Hilbert curve guarantees that consecutive tokens are strictly
1-voxel neighbors in 3D space (Euclidean distance = 1), enabling O(N) linear-time
Bidirectional State-Space Models (Mamba-2) to model 3D geometry accurately.
"""

from __future__ import annotations

import numpy as np
import torch


def _axes_to_transpose(X: np.ndarray, bits: int) -> np.ndarray:
    """Convert 3D integer coordinates X (shape [N, 3]) to Hilbert transpose form.

    Implements John Skilling's algorithm (2004), "Programming the Hilbert curve".
    """
    X = X.astype(np.int64, copy=True)
    n = 3
    m = 1 << (bits - 1)

    q = m
    while q > 1:
        p = q - 1
        for i in range(n):
            mask = (X[:, i] & q) != 0
            # Invert
            X[mask, 0] ^= p
            # Exchange
            t = (X[~mask, 0] ^ X[~mask, i]) & p
            X[~mask, 0] ^= t
            X[~mask, i] ^= t
        q >>= 1

    # Gray encode
    for i in range(1, n):
        X[:, i] ^= X[:, i - 1]

    t = np.zeros(X.shape[0], dtype=np.int64)
    q = m
    while q > 1:
        mask = (X[:, n - 1] & q) != 0
        t[mask] ^= q - 1
        q >>= 1

    for i in range(n):
        X[:, i] ^= t

    return X


def _transpose_to_axes(X: np.ndarray, bits: int) -> np.ndarray:
    """Inverse of Skilling's algorithm: Hilbert transpose form -> 3D coordinates."""
    X = X.astype(np.int64, copy=True)
    n = 3
    m = 2 << (bits - 1)

    # Gray decode by H ^ (H/2)
    t = X[:, n - 1] >> 1
    for i in range(n - 1, 0, -1):
        X[:, i] ^= X[:, i - 1]
    X[:, 0] ^= t

    # Undo excess work
    q = 2
    while q != m:
        p = q - 1
        for i in range(n - 1, -1, -1):
            mask = (X[:, i] & q) != 0
            X[mask, 0] ^= p
            t = (X[~mask, 0] ^ X[~mask, i]) & p
            X[~mask, 0] ^= t
            X[~mask, i] ^= t
        q <<= 1

    return X


def coords_to_hilbert3d(coords: np.ndarray, bits: int) -> np.ndarray:
    """Map 3D integer coordinates [N, 3] in [0, 2^bits)^3 to 1D Hilbert indices [N]."""
    if coords.ndim != 2 or coords.shape[1] != 3:
        raise ValueError(f"Expected coords of shape [N, 3], got {coords.shape}")
    if bits < 1:
        raise ValueError("bits must be >= 1")

    transposed = _axes_to_transpose(coords, bits)
    h = np.zeros(coords.shape[0], dtype=np.int64)
    for b in range(bits - 1, -1, -1):
        for axis in range(3):
            bit = (transposed[:, axis] >> b) & 1
            h = (h << 1) | bit
    return h


def hilbert3d_to_coords(indices: np.ndarray, bits: int) -> np.ndarray:
    """Map 1D Hilbert indices [N] in [0, 8^bits) back to 3D coordinates [N, 3]."""
    indices = np.asarray(indices, dtype=np.int64)
    transposed = np.zeros((indices.shape[0], 3), dtype=np.int64)
    for b in range(bits):
        for axis in range(2, -1, -1):
            shift = 3 * b + (2 - axis)
            transposed[:, axis] |= ((indices >> shift) & 1) << b
    return _transpose_to_axes(transposed, bits)


def hilbert3d_order_indices(resolution: int, device: torch.device | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute forward and inverse Hilbert permutation tensors for a cubic grid.

    Args:
        resolution: Power-of-2 grid size (e.g., 8, 16, 32).
        device: Optional PyTorch device.

    Returns:
        (fwd_perm, inv_perm):
            fwd_perm: [R^3] indices mapping raster order -> Hilbert order
            inv_perm: [R^3] indices mapping Hilbert order -> raster order
    """
    if resolution < 2 or (resolution & (resolution - 1)) != 0:
        raise ValueError(f"resolution must be a power of 2 >= 2, got {resolution}")
    bits = int(np.log2(resolution))
    total = resolution ** 3

    h_indices = np.arange(total, dtype=np.int64)
    coords = hilbert3d_to_coords(h_indices, bits)  # [R^3, 3]
    raster_idx = coords[:, 0] * (resolution * resolution) + coords[:, 1] * resolution + coords[:, 2]

    fwd_perm = torch.from_numpy(raster_idx).long()
    inv_perm = torch.empty_like(fwd_perm)
    inv_perm[fwd_perm] = torch.arange(total, dtype=torch.long)

    if device is not None:
        fwd_perm = fwd_perm.to(device)
        inv_perm = inv_perm.to(device)
    return fwd_perm, inv_perm
