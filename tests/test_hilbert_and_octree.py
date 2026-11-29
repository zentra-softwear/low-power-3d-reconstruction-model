"""Tests for 3D Hilbert Space-Filling Curve and HOWL Sparse Wavelet Octree."""

from __future__ import annotations

import numpy as np
import torch

from aether3d.core.hilbert3d import (
    coords_to_hilbert3d,
    hilbert3d_order_indices,
    hilbert3d_to_coords,
)
from aether3d.core.wavelet_octree import SparseWaveletOctree, haar_dwt3d, haar_idwt3d


def test_hilbert3d_bijection_and_strict_locality() -> None:
    for bits in (2, 3, 4):
        res = 1 << bits
        total = res ** 3
        indices = np.arange(total, dtype=np.int64)
        coords = hilbert3d_to_coords(indices, bits)

        # 1. Round-trip bijection
        reconstructed = coords_to_hilbert3d(coords, bits)
        assert np.array_equal(indices, reconstructed), f"Bijection failed for bits={bits}"

        # 2. Every consecutive step along the 3D Hilbert curve must be an exact 1-voxel neighbor!
        diffs = np.abs(coords[1:] - coords[:-1])
        manhattan = diffs.sum(axis=-1)
        assert np.all(manhattan == 1), f"3D Hilbert locality violated for bits={bits}"


def test_hilbert3d_permutation_tensors() -> None:
    fwd, inv = hilbert3d_order_indices(8)
    x = torch.arange(8 ** 3)
    assert torch.equal(x[fwd][inv], x)


def test_haar_dwt3d_exact_invertibility() -> None:
    torch.manual_seed(0)
    vol = torch.randn(2, 3, 16, 16, 16)
    coarse, details = haar_dwt3d(vol)
    assert coarse.shape == (2, 3, 8, 8, 8)
    assert details.shape == (2, 3, 7, 8, 8, 8)

    recon = haar_idwt3d(coarse, details)
    max_err = (vol - recon).abs().max().item()
    assert max_err < 1e-5, f"Haar 3D IDWT error too high: {max_err}"


def test_howl_sparse_wavelet_octree_compression() -> None:
    res = 32
    coords = torch.linspace(-1.0, 1.0, res)
    gx, gy, gz = torch.meshgrid(coords, coords, coords, indexing="ij")
    sdf = (torch.sqrt(gx ** 2 + gy ** 2 + gz ** 2) - 0.6).clamp(-0.2, 0.2)

    octree = SparseWaveletOctree.from_dense_sdf(sdf, num_levels=2, threshold=0.01)
    stats = octree.compression_stats()
    recon = octree.to_dense_sdf()[0, 0]

    assert stats["compression_ratio"] > 2.0
    assert stats["active_node_ratio"] < 0.5
    mae = (sdf - recon).abs().mean().item()
    assert mae < 0.01, f"HOWL reconstruction MAE too high: {mae}"
