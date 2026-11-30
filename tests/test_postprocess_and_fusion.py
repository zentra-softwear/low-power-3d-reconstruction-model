"""Unit tests for v0.5/v0.6/v0.7 texture fusion, mesh cleanup, and auto-leveling."""

from __future__ import annotations

import numpy as np
import trimesh
from PIL import Image

from aether3d.geometry.mesh_postprocess import (
    auto_level_and_ground,
    clean_floating_components,
    enhance_pbr_albedo,
)
from aether3d.geometry.texture_fusion import fuse_1k_photo_onto_360_mesh


def test_clean_floating_components_removes_debris() -> None:
    main_box = trimesh.creation.icosphere(subdivisions=3, radius=0.8)
    debris = trimesh.creation.box(extents=[0.05, 0.05, 0.05])
    debris.apply_translation([2.0, 0.0, 0.0])
    combined = trimesh.util.concatenate([main_box, debris])

    cleaned, cols, removed = clean_floating_components(combined, min_face_ratio=0.05)
    assert removed == 1
    assert len(cleaned.faces) == len(main_box.faces)
    assert cols.shape == (len(cleaned.vertices), 3)


def test_auto_level_and_ground_seats_on_zero() -> None:
    mesh = trimesh.creation.box(extents=[1.0, 0.6, 0.8])
    mesh.apply_translation([0.5, 1.2, -0.3])
    leveled = auto_level_and_ground(mesh, detected_elevation_deg=10.0)
    assert abs(leveled.bounds[0, 1]) < 1e-4
    assert abs(0.5 * (leveled.bounds[0, 0] + leveled.bounds[1, 0])) < 1e-4


def test_fuse_1k_photo_onto_360_mesh_preserves_unseen_back() -> None:
    sphere = trimesh.creation.icosphere(subdivisions=3, radius=0.6)
    neural_cols = np.full((len(sphere.vertices), 3), 0.2, dtype=np.float32)

    # Bright red circle on white background
    img = Image.new("RGB", (256, 256), (255, 255, 255))
    arr = np.asarray(img, dtype=np.uint8).copy()
    yy, xx = np.mgrid[0:256, 0:256]
    mask = ((xx - 128) ** 2 + (yy - 128) ** 2) < (80 ** 2)
    arr[mask] = [230, 40, 40]
    photo = Image.fromarray(arr, mode="RGB")

    fused_mesh, fused_cols, stats = fuse_1k_photo_onto_360_mesh(
        mesh=sphere,
        neural_vertex_colors=neural_cols,
        photo_rgb=photo,
        fg_mask=mask,
        micro_relief_strength=0.002,
    )
    assert stats["align_iou"] > 0.75
    assert fused_cols.shape == (len(fused_mesh.vertices), 3)
    # Front vertices should adopt bright red photo color while unseen back remains distinct & calibrated
    z = np.asarray(fused_mesh.vertices)[:, 2]
    front_red = float(fused_cols[z > 0.4, 0].mean())
    back_red = float(fused_cols[z < -0.4, 0].mean())
    assert front_red > 0.80
    assert front_red - back_red > 0.15


def test_enhance_pbr_albedo_bounds() -> None:
    cols = np.random.rand(100, 3).astype(np.float32)
    out = enhance_pbr_albedo(cols)
    assert out.shape == cols.shape
    assert out.min() >= 0.0 and out.max() <= 1.0


def test_bake_studio_pbr_atlas() -> None:
    from aether3d.geometry.pbr_baker import bake_studio_pbr_atlas

    sphere = trimesh.creation.icosphere(subdivisions=2, radius=0.6)
    neural_cols = np.full((len(sphere.vertices), 3), 0.3, dtype=np.float32)
    img = Image.new("RGB", (128, 128), (255, 255, 255))
    arr = np.asarray(img, dtype=np.uint8).copy()
    yy, xx = np.mgrid[0:128, 0:128]
    mask = ((xx - 64) ** 2 + (yy - 64) ** 2) < (42 ** 2)
    arr[mask] = [210, 165, 55]  # Metallic gold
    photo = Image.fromarray(arr, mode="RGB")

    baked = bake_studio_pbr_atlas(
        mesh=sphere,
        neural_vertex_colors=neural_cols,
        photo_rgb=photo,
        fg_mask=mask,
        tex_size=128,
    )
    assert baked.albedo_map.size == (128, 128)
    assert baked.metallic_roughness_map.size == (128, 128)
    assert baked.normal_map.size == (128, 128)
    assert baked.stats["uv_coverage_pct"] > 20.0


def test_bake_multiview_360_pbr_atlas() -> None:
    from aether3d.geometry.pbr_baker import bake_studio_pbr_atlas

    sphere = trimesh.creation.icosphere(subdivisions=2, radius=0.6)
    neural_cols = np.full((len(sphere.vertices), 3), 0.3, dtype=np.float32)

    yy, xx = np.mgrid[0:128, 0:128]
    mask = ((xx - 64) ** 2 + (yy - 64) ** 2) < (42 ** 2)

    front_arr = np.full((128, 128, 3), 255, dtype=np.uint8)
    front_arr[mask] = [220, 50, 50]
    back_arr = np.full((128, 128, 3), 255, dtype=np.uint8)
    back_arr[mask] = [40, 120, 230]

    front_img = Image.fromarray(front_arr, mode="RGB")
    back_img = Image.fromarray(back_arr, mode="RGB")

    single = bake_studio_pbr_atlas(sphere, neural_cols, front_img, mask, tex_size=128)
    multi = bake_studio_pbr_atlas(
        sphere,
        neural_cols,
        front_img,
        mask,
        tex_size=128,
        extra_views=[(back_img, mask, 180.0)],
    )
    assert multi.stats["num_views_fused"] == 2.0
    assert multi.stats["photo_covered_surface_pct"] > single.stats["photo_covered_surface_pct"] + 20.0


def test_symmetry_and_bilateral_sharpening() -> None:
    from aether3d.geometry.symmetry_transfer import bilateral_mesh_sharpen, measure_bilateral_symmetry

    sym_mesh = trimesh.creation.box(extents=[1.0, 0.8, 0.6])
    score = measure_bilateral_symmetry(sym_mesh)
    assert score > 0.85

    sharpened = bilateral_mesh_sharpen(sym_mesh.copy(), iterations=2, strength=0.2)
    assert len(sharpened.vertices) == len(sym_mesh.vertices)


def test_harmonic_3d_color_propagation() -> None:
    from aether3d.engine.generative_3d import _anisotropic_harmonic_color_propagation

    sphere = trimesh.creation.icosphere(subdivisions=2, radius=0.6)
    yy, xx = np.mgrid[0:128, 0:128]
    mask = ((xx - 64) ** 2 + (yy - 64) ** 2) < (42 ** 2)
    arr = np.full((128, 128, 3), 255, dtype=np.uint8)
    arr[mask] = [200, 150, 50]  # Warm brass
    photo = Image.fromarray(arr, mode="RGB")

    prop, pose = _anisotropic_harmonic_color_propagation(sphere, photo, mask)
    assert prop.shape == (len(sphere.vertices), 3)
    # Even the unseen back (z < -0.4) should smoothly inherit the warm brass hue
    back_cols = prop[np.asarray(sphere.vertices)[:, 2] < -0.4]
    assert back_cols[:, 0].mean() > back_cols[:, 2].mean() + 0.3



