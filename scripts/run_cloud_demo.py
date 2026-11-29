"""Cloud Demo & Visual Verification Script for AETHER-3D.

1. Generates 4 studio-lit multi-view test images of a 3D procedural sci-fi object
   (a ringed orb / reactor core with distinct colors per component) and saves them
   to `examples/test_images/`.
2. Runs the real AETHER-3D pipeline (INT4 quantized + Differentiable Pixel-Aligned
   Surface Snap + View-Weighted RGB Back-Projection) in both:
     - 4-View Hyper-Precise mode -> `outputs/cloud_demo_4view.glb`
     - 1-View Single-Image mode  -> `outputs/cloud_demo_1view.glb`
3. Renders studio-lit multi-angle 3D turntable proof sheets (color shaded, normal
   shaded, and wireframe) using a pure NumPy vectorized z-buffer rasterizer
   (works 100% headless on cloud Linux & macOS).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
import trimesh
from PIL import Image, ImageDraw

from aether3d.config import AetherConfig, ModelConfig, QuantizationConfig, RefinementConfig
from aether3d.engine.pipeline import Aether3DPipeline
from aether3d.models.vision_encoder import default_turntable_cameras


def _sdf_scifi_core(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Analytical SDF + per-point albedo for a stylized 3D sci-fi ringed core."""
    x, y, z = pts[..., 0], pts[..., 1], pts[..., 2]

    # 1. Central orb (cobalt blue)
    d_orb = np.sqrt(x**2 + y**2 + z**2 + 1e-8) - 0.44
    # 2. Tilted equatorial torus ring (warm gold/orange)
    ct, st = math.cos(0.35), math.sin(0.35)
    yr = ct * y - st * z
    zr = st * y + ct * z
    q_x = np.sqrt(x**2 + zr**2 + 1e-8) - 0.66
    d_ring = np.sqrt(q_x**2 + yr**2 + 1e-8) - 0.13
    # 3. Top & bottom thruster caps (crimson red)
    d_top = np.sqrt(x**2 + (y - 0.50) ** 2 + z**2 + 1e-8) - 0.19
    d_bot = np.sqrt(x**2 + (y + 0.50) ** 2 + z**2 + 1e-8) - 0.19
    d_caps = np.minimum(d_top, d_bot)

    sdf = np.minimum(np.minimum(d_orb, d_ring), d_caps)

    # Assign crisp RGB albedo per component
    albedo = np.zeros(pts.shape[:-1] + (3,), dtype=np.float32)
    is_orb = (d_orb <= d_ring) & (d_orb <= d_caps)
    is_ring = (d_ring < d_orb) & (d_ring <= d_caps)
    is_caps = ~(is_orb | is_ring)

    albedo[is_orb] = np.array([0.16, 0.52, 0.92], dtype=np.float32)   # Electric blue
    albedo[is_ring] = np.array([0.96, 0.62, 0.14], dtype=np.float32)  # Metallic gold
    albedo[is_caps] = np.array([0.90, 0.22, 0.28], dtype=np.float32)  # Crimson red
    return sdf, albedo


def raymarch_test_views(
    num_views: int = 4,
    size: int = 256,
    fov_deg: float = 49.1,
) -> tuple[list[Image.Image], torch.Tensor]:
    """Ray-march crisp RGBA studio renders of the ground-truth 3D object."""
    c2w = default_turntable_cameras(1, num_views, radius=2.2, elevation_deg=15.0)[0]  # [V, 4, 4]
    tan_half = math.tan(0.5 * math.radians(fov_deg))

    ys, xs = np.meshgrid(
        np.linspace(1.0, -1.0, size, dtype=np.float32),
        np.linspace(-1.0, 1.0, size, dtype=np.float32),
        indexing="ij",
    )
    dirs_cam = np.stack([xs * tan_half, ys * tan_half, -np.ones_like(xs)], axis=-1)
    dirs_cam /= np.linalg.norm(dirs_cam, axis=-1, keepdims=True)

    light_dir = np.array([0.55, 0.72, 0.42], dtype=np.float32)
    light_dir /= np.linalg.norm(light_dir)

    pil_images: list[Image.Image] = []
    for v in range(num_views):
        mat = c2w[v].numpy()
        rot = mat[:3, :3]
        orig = mat[:3, 3]
        dirs = np.einsum("ij,hwj->hwi", rot, dirs_cam)

        t = np.zeros((size, size), dtype=np.float32)
        hit = np.zeros((size, size), dtype=bool)
        for _ in range(48):
            pts = orig[None, None, :] + dirs * t[..., None]
            d, _ = _sdf_scifi_core(pts)
            newly_hit = (~hit) & (d < 0.0025)
            hit |= newly_hit
            t = np.where(~hit, t + np.clip(d, 0.005, 0.25), t)

        pts = orig[None, None, :] + dirs * t[..., None]
        _, albedo = _sdf_scifi_core(pts)

        # Finite-difference surface normals
        eps = 0.004
        nx = _sdf_scifi_core(pts + np.array([eps, 0, 0], dtype=np.float32))[0] - _sdf_scifi_core(pts - np.array([eps, 0, 0], dtype=np.float32))[0]
        ny = _sdf_scifi_core(pts + np.array([0, eps, 0], dtype=np.float32))[0] - _sdf_scifi_core(pts - np.array([0, eps, 0], dtype=np.float32))[0]
        nz = _sdf_scifi_core(pts + np.array([0, 0, eps], dtype=np.float32))[0] - _sdf_scifi_core(pts - np.array([0, 0, eps], dtype=np.float32))[0]
        nrm = np.stack([nx, ny, nz], axis=-1)
        nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True) + 1e-8

        ndotl = np.clip((nrm * light_dir[None, None, :]).sum(axis=-1, keepdims=True), 0.0, 1.0)
        view_dir = -dirs
        half_v = view_dir + light_dir[None, None, :]
        half_v /= np.linalg.norm(half_v, axis=-1, keepdims=True) + 1e-8
        spec = np.clip((nrm * half_v).sum(axis=-1, keepdims=True), 0.0, 1.0) ** 28

        rgb = albedo * (0.28 + 0.72 * ndotl) + 0.35 * spec
        rgb = np.clip(rgb, 0.0, 1.0)

        # Clean studio light-gray background with alpha channel
        rgba = np.zeros((size, size, 4), dtype=np.uint8)
        bg = np.array([242, 244, 248], dtype=np.uint8)
        rgba[..., :3] = np.where(hit[..., None], (rgb * 255).astype(np.uint8), bg)
        rgba[..., 3] = np.where(hit, 255, 0)
        pil_images.append(Image.fromarray(rgba, mode="RGBA"))

    return pil_images, c2w.unsqueeze(0)


def render_mesh_view(
    mesh: trimesh.Trimesh,
    vertex_colors: np.ndarray,
    azimuth_deg: float,
    elevation_deg: float = 18.0,
    size: int = 320,
    mode: str = "color",
) -> Image.Image:
    """Fast pure-NumPy headless triangle z-buffer rasterizer with Phong shading."""
    verts = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.int32)
    v_nrms = np.asarray(mesh.vertex_normals, dtype=np.float32)
    v_cols = np.asarray(vertex_colors, dtype=np.float32)

    # Center and normalize mesh for consistent framing
    center = verts.mean(axis=0)
    verts = verts - center
    scale = np.max(np.linalg.norm(verts, axis=1)) + 1e-6
    verts = verts / scale * 0.85

    az = math.radians(azimuth_deg)
    el = math.radians(elevation_deg)
    cam_pos = np.array(
        [2.3 * math.cos(el) * math.sin(az), 2.3 * math.sin(el), 2.3 * math.cos(el) * math.cos(az)],
        dtype=np.float32,
    )
    fwd = -cam_pos / np.linalg.norm(cam_pos)
    up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    right = np.cross(fwd, up)
    right /= np.linalg.norm(right) + 1e-8
    true_up = np.cross(right, fwd)

    # World -> Camera
    rel = verts - cam_pos[None, :]
    xc = rel @ right
    yc = rel @ true_up
    zc = -(rel @ fwd)  # negative in front of camera -> use depth = -zc

    depth = -zc
    focal = 1.9 * (size * 0.5)
    u = (xc / np.clip(depth, 0.1, None)) * focal + size * 0.5
    v = (-yc / np.clip(depth, 0.1, None)) * focal + size * 0.5

    # Per-face attributes
    f_u = u[faces]          # [F, 3]
    f_v = v[faces]          # [F, 3]
    f_d = depth[faces]      # [F, 3]
    f_n = v_nrms[faces].mean(axis=1)
    f_n /= np.linalg.norm(f_n, axis=-1, keepdims=True) + 1e-8

    # Back-face culling (screen-space signed area)
    area = (f_u[:, 1] - f_u[:, 0]) * (f_v[:, 2] - f_v[:, 0]) - (f_v[:, 1] - f_v[:, 0]) * (f_u[:, 2] - f_u[:, 0])
    visible = (f_d.min(axis=1) > 0.2) & (np.abs(area) > 1e-3)

    # Sort back-to-front (painter's algorithm) for fast clean rendering via PIL
    order = np.argsort(-f_d.mean(axis=1))
    order = order[visible[order]]

    light = np.array([0.5, 0.75, 0.45], dtype=np.float32)
    light /= np.linalg.norm(light)
    f_col = v_cols[faces].mean(axis=1)

    img = Image.new("RGB", (size, size), (18, 22, 30))
    draw = ImageDraw.Draw(img)

    for fi in order:
        n = f_n[fi]
        ndotl = float(np.clip(np.dot(n, light), 0.0, 1.0))
        if mode == "normal":
            c = np.clip(n * 0.5 + 0.5, 0.0, 1.0)
        else:
            c = np.clip(f_col[fi] * (0.30 + 0.70 * ndotl), 0.0, 1.0)
        rgb_t = (int(c[0] * 255), int(c[1] * 255), int(c[2] * 255))
        poly = [(float(f_u[fi, 0]), float(f_v[fi, 0])), (float(f_u[fi, 1]), float(f_v[fi, 1])), (float(f_u[fi, 2]), float(f_v[fi, 2]))]
        if mode == "wireframe":
            draw.polygon(poly, fill=(28, 36, 48), outline=(72, 210, 255))
        else:
            draw.polygon(poly, fill=rgb_t)

    return img


def make_grid(tiles: list[tuple[str, Image.Image]], cols: int, title: str, subtitle: str) -> Image.Image:
    """Assemble labeled tiles into a clean studio presentation sheet."""
    tw, th = tiles[0][1].size
    pad = 16
    header_h = 68
    label_h = 26
    rows = math.ceil(len(tiles) / cols)

    W = cols * tw + (cols + 1) * pad
    H = header_h + rows * (th + label_h + pad) + pad
    canvas = Image.new("RGB", (W, H), (13, 17, 23))
    draw = ImageDraw.Draw(canvas)

    draw.text((pad, 14), title, fill=(240, 246, 252))
    draw.text((pad, 38), subtitle, fill=(139, 148, 158))

    for idx, (label, tile) in enumerate(tiles):
        r, c = divmod(idx, cols)
        x = pad + c * (tw + pad)
        y = header_h + r * (th + label_h + pad)
        # Composite RGBA tiles onto light studio card
        if tile.mode == "RGBA":
            bg = Image.new("RGB", tile.size, (242, 244, 248))
            bg.paste(tile, mask=tile.split()[3])
            tile_rgb = bg
        else:
            tile_rgb = tile
        canvas.paste(tile_rgb, (x, y))
        draw.text((x + 4, y + th + 6), label, fill=(201, 209, 217))

    return canvas


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    img_dir = root / "examples" / "test_images"
    out_dir = root / "outputs"
    img_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("1. Generating 4 studio multi-view test images...")
    pil_views, c2w = raymarch_test_views(num_views=4, size=256)
    view_names = ["view_0_front.png", "view_1_right.png", "view_2_back.png", "view_3_left.png"]
    saved_paths: list[Path] = []
    for name, pil in zip(view_names, pil_views):
        p = img_dir / name
        pil.save(p)
        saved_paths.append(p)

    input_sheet = make_grid(
        [(n.replace(".png", "").replace("_", " ").title(), im) for n, im in zip(view_names, pil_views)],
        cols=4,
        title="AETHER-3D Cloud Test - Input Multi-View Test Images",
        subtitle="Procedural 3D Sci-Fi Ringed Core (256x256 RGBA, 4 canonical turntable views)",
    )
    input_sheet_path = out_dir / "aether3d_test_inputs.png"
    input_sheet.save(input_sheet_path)

    print("2. Running AETHER-3D Pipeline (INT4 Quantized + Differentiable Pixel-Aligned Snap)...")
    cfg = AetherConfig(
        model=ModelConfig(
            coarse_res=8,
            medium_res=48,   # High-res SDF grid for crisp cloud demo geometry
            fine_res=64,
            image_size=128,
            vision_dim=128,
            latent_dim=128,
            ssm_state_dim=16,
            num_layers=4,
            cross_attn_every=2,
            num_heads=4,
            flow_steps=4,
        ),
        quantization=QuantizationConfig(mode="int4", group_size=64),
        refinement=RefinementConfig(
            enabled=True,
            steps=55,
            lr=0.055,
            silhouette_weight=2.5,
            eikonal_weight=0.08,
            smoothness_weight=0.10,
        ),
    )
    pipeline = Aether3DPipeline(cfg=cfg)

    # 4-View Hyper-Precise Reconstruction
    res_4v = pipeline.reconstruct_files(
        image_paths=saved_paths,
        output_path=out_dir / "cloud_demo_4view.glb",
        c2w=c2w,
    )

    # 1-View Single-Image Reconstruction
    res_1v = pipeline.reconstruct_files(
        image_paths=[saved_paths[0]],
        output_path=out_dir / "cloud_demo_1view.glb",
        c2w=c2w[:, 0:1],
    )

    print("3. Rendering 3D turntable proof sheets of the reconstructed .glb meshes...")
    tiles_4v = [
        ("4-View Mesh (Front 0 deg)", render_mesh_view(res_4v.mesh, res_4v.vertex_colors, 0)),
        ("4-View Mesh (Orbit 65 deg)", render_mesh_view(res_4v.mesh, res_4v.vertex_colors, 65)),
        ("4-View Mesh (Orbit 145 deg)", render_mesh_view(res_4v.mesh, res_4v.vertex_colors, 145)),
        ("4-View Surface Normals", render_mesh_view(res_4v.mesh, res_4v.vertex_colors, 35, mode="normal")),
        ("4-View Wireframe Topology", render_mesh_view(res_4v.mesh, res_4v.vertex_colors, 35, mode="wireframe")),
        ("1-View Mode (Front 0 deg)", render_mesh_view(res_1v.mesh, res_1v.vertex_colors, 0)),
    ]
    subtitle = (
        f"4-View GLB: {len(res_4v.mesh.vertices):,} verts, {len(res_4v.mesh.faces):,} faces | "
        f"Model RAM (INT4): {res_4v.memory_stats['ram_mb']:.2f} MB | "
        f"HOWL Compression: {res_4v.howl_stats['compression_ratio']:.2f}x | "
        f"Cloud CPU Time: {res_4v.timings_sec['total_sec']:.2f}s"
    )
    recon_sheet = make_grid(
        tiles_4v,
        cols=3,
        title="AETHER-3D Cloud Reconstruction Proof - Reconstructed 3D Meshes (.glb)",
        subtitle=subtitle,
    )
    recon_sheet_path = out_dir / "aether3d_3d_reconstruction_results.png"
    recon_sheet.save(recon_sheet_path)

    report = {
        "input_images": [str(p) for p in saved_paths],
        "input_sheet": str(input_sheet_path),
        "recon_sheet": str(recon_sheet_path),
        "4view": {
            "glb": str(res_4v.export_path),
            "vertices": len(res_4v.mesh.vertices),
            "faces": len(res_4v.mesh.faces),
            "timings_sec": {k: round(v, 3) for k, v in res_4v.timings_sec.items()},
            "howl_compression_ratio": round(res_4v.howl_stats["compression_ratio"], 2),
            "model_ram_mb": round(res_4v.memory_stats["ram_mb"], 2),
        },
        "1view": {
            "glb": str(res_1v.export_path),
            "vertices": len(res_1v.mesh.vertices),
            "faces": len(res_1v.mesh.faces),
            "timings_sec": {k: round(v, 3) for k, v in res_1v.timings_sec.items()},
        },
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
