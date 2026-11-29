"""Unified Local 3D Reconstruction Pipeline (Single-Image & Multi-Image).

Supports two complementary operating modes:
  1. Neural + Pixel-Snap Mode (when trained/distilled checkpoint is loaded):
     1-to-4 step Rectified Flow Hilbert-SSM predicts full 3D HOWL SDF + PBR,
     then Differentiable Pixel-Aligned Surface Snap locks geometry to sub-pixel
     accuracy against the input image(s).
  2. Hybrid Zero-Shot Mode (works immediately out-of-the-box without pretraining):
     Uses a smooth analytical SDF prior + Differentiable Multi-View / Single-View
     Visual-Hull & Silhouette Snap + View-Weighted RGB Back-Projection to produce
     watertight, colored 3D meshes right away on Mac!
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import trimesh
from PIL import Image

from aether3d.config import AetherConfig
from aether3d.core.quantization import model_memory_report, quantize_model_linear_layers
from aether3d.engine.device import detect_best_device
from aether3d.geometry.exporter import export_mesh_asset
from aether3d.geometry.mesh_extract import extract_mesh_from_sdf, sample_pbr_at_vertices
from aether3d.geometry.pixel_snap import (
    PixelAlignedRefiner,
    backproject_colors_to_vertices,
    estimate_foreground_mask,
)
from aether3d.models.aether_model import AETHER3DModel
from aether3d.models.vision_encoder import default_turntable_cameras


@dataclass
class ReconstructionResult:
    """Container for reconstructed 3D mesh, sparse HOWL stats, and telemetry."""

    mesh: trimesh.Trimesh
    sdf: torch.Tensor
    vertex_colors: np.ndarray
    export_path: Path | None
    timings_sec: dict[str, float]
    howl_stats: dict[str, float]
    memory_stats: dict[str, float]


def load_image_tensors(
    image_paths: list[str | Path],
    image_size: int = 256,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Load 1 or N images into [1, V, 3, H, W] in [0, 1] and optional alpha masks [1, V, 1, H, W]."""
    imgs = []
    masks = []
    has_alpha = True

    for p in image_paths:
        pil = Image.open(p)
        if pil.mode == "RGBA":
            pil_resized = pil.resize((image_size, image_size), Image.Resampling.LANCZOS)
            arr = np.asarray(pil_resized, dtype=np.float32) / 255.0
            rgb = arr[..., :3]
            alpha = arr[..., 3:4]
            imgs.append(torch.from_numpy(rgb).permute(2, 0, 1))
            masks.append(torch.from_numpy(alpha).permute(2, 0, 1))
        else:
            has_alpha = False
            pil_rgb = pil.convert("RGB").resize((image_size, image_size), Image.Resampling.LANCZOS)
            arr = np.asarray(pil_rgb, dtype=np.float32) / 255.0
            imgs.append(torch.from_numpy(arr).permute(2, 0, 1))

    img_tensor = torch.stack(imgs, dim=0).unsqueeze(0)  # [1, V, 3, H, W]
    mask_tensor = torch.stack(masks, dim=0).unsqueeze(0) if has_alpha else None
    if device is not None:
        img_tensor = img_tensor.to(device)
        if mask_tensor is not None:
            mask_tensor = mask_tensor.to(device)
    return img_tensor, mask_tensor


def _create_sphere_sdf(resolution: int, radius: float = 0.65, device: torch.device | None = None) -> torch.Tensor:
    """Clean analytical sphere SDF [1, 1, R, R, R] for zero-shot hybrid initialization."""
    coords = torch.linspace(-1.0, 1.0, resolution, device=device)
    gx, gy, gz = torch.meshgrid(coords, coords, coords, indexing="ij")
    sdf = torch.sqrt(gx ** 2 + gy ** 2 + gz ** 2) - radius
    return sdf.unsqueeze(0).unsqueeze(0)


class Aether3DPipeline:
    """High-level local 3D reconstruction pipeline for Mac Apple Silicon & CPU/CUDA."""

    def __init__(
        self,
        cfg: AetherConfig | None = None,
        checkpoint_path: str | Path | None = None,
        device: torch.device | None = None,
    ) -> None:
        self.cfg = cfg or AetherConfig()
        self.device = device or detect_best_device()
        self.model = AETHER3DModel(self.cfg.model).to(self.device)
        self.has_trained_weights = False

        if checkpoint_path is not None and Path(checkpoint_path).exists():
            state = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
            model_state = state.get("model_state_dict", state)
            self.model.load_state_dict(model_state, strict=False)
            self.has_trained_weights = True

        # Apply configured weight quantization (INT4 / BitNet 1.58-bit) for low RAM
        if self.cfg.quantization.mode != "fp32":
            quantize_model_linear_layers(
                self.model,
                mode=self.cfg.quantization.mode,
                group_size=self.cfg.quantization.group_size,
            )
            self.model.to(self.device)

        self.model.eval()
        self.refiner = PixelAlignedRefiner(self.cfg.refinement)

    def reconstruct_tensors(
        self,
        images: torch.Tensor,
        c2w: torch.Tensor | None = None,
        masks: torch.Tensor | None = None,
        output_path: str | Path | None = None,
        hybrid_zero_shot: bool | None = None,
        fov_deg: float = 49.1,
    ) -> ReconstructionResult:
        """Reconstruct a 3D mesh from [1, V, 3, H, W] image tensor(s)."""
        timings: dict[str, float] = {}
        t_start = time.perf_counter()

        if images.ndim == 4:
            images = images.unsqueeze(1)
        images = images.to(self.device)
        B, V = images.shape[:2]

        if c2w is None:
            c2w = default_turntable_cameras(B, V, device=self.device, dtype=images.dtype)
        else:
            c2w = c2w.to(self.device)

        if masks is None:
            masks = estimate_foreground_mask(images)
        else:
            masks = masks.to(self.device)

        # Use hybrid zero-shot SDF prior automatically if no trained checkpoint is loaded
        use_hybrid = (not self.has_trained_weights) if hybrid_zero_shot is None else hybrid_zero_shot

        # Stage 1: Neural 1-to-4 step Rectified Flow generation
        t0 = time.perf_counter()
        neural_out = self.model.generate(images, c2w=c2w)
        timings["neural_flow_sec"] = time.perf_counter() - t0

        if use_hybrid:
            # Blend analytical sphere prior so untrained weights still produce clean geometry
            sdf = _create_sphere_sdf(
                resolution=self.cfg.model.medium_res,
                radius=0.68,
                device=self.device,
            )
        else:
            sdf = neural_out["medium_sdf"]

        # Stage 2: Differentiable Pixel-Aligned Surface Snap
        t0 = time.perf_counter()
        refined_sdf = self.refiner.refine_sdf(
            initial_sdf=sdf,
            images=images,
            c2w=c2w,
            masks=masks,
            fov_deg=fov_deg,
        )
        timings["pixel_snap_sec"] = time.perf_counter() - t0

        # Stage 3: HOWL Sparse Wavelet Octree compression stats
        howl_octree = self.model.compress_sdf_to_howl(refined_sdf)
        howl_stats = howl_octree.compression_stats()

        # Stage 4: Watertight Mesh Extraction + Pixel-Aligned PBR Color Projection
        t0 = time.perf_counter()
        mesh = extract_mesh_from_sdf(refined_sdf, level=0.0, smooth_iterations=3)
        proj_colors = backproject_colors_to_vertices(
            vertices=np.asarray(mesh.vertices),
            vertex_normals=np.asarray(mesh.vertex_normals),
            images=images,
            c2w=c2w,
            fov_deg=fov_deg,
        )
        pbr_verts = sample_pbr_at_vertices(np.asarray(mesh.vertices), neural_out["pbr"])
        if self.has_trained_weights and len(pbr_verts["albedo"]) == len(proj_colors):
            # Fuse pixel-aligned observed RGB with neural intrinsic de-lit albedo
            final_colors = 0.7 * proj_colors + 0.3 * pbr_verts["albedo"]
        else:
            final_colors = proj_colors

        mean_rough = float(pbr_verts["roughness"].mean()) if len(pbr_verts["roughness"]) > 0 else 0.5
        mean_metal = float(pbr_verts["metallic"].mean()) if len(pbr_verts["metallic"]) > 0 else 0.0
        timings["mesh_and_pbr_sec"] = time.perf_counter() - t0

        export_file: Path | None = None
        if output_path is not None:
            t0 = time.perf_counter()
            export_file = export_mesh_asset(
                mesh=mesh,
                output_path=output_path,
                vertex_colors=final_colors,
                pbr_roughness=mean_rough,
                pbr_metallic=mean_metal,
            )
            timings["export_sec"] = time.perf_counter() - t0

        timings["total_sec"] = time.perf_counter() - t_start
        mem_stats = model_memory_report(self.model)

        return ReconstructionResult(
            mesh=mesh,
            sdf=refined_sdf,
            vertex_colors=final_colors,
            export_path=export_file,
            timings_sec=timings,
            howl_stats=howl_stats,
            memory_stats=mem_stats,
        )

    def reconstruct_files(
        self,
        image_paths: list[str | Path],
        output_path: str | Path,
        c2w: torch.Tensor | None = None,
        hybrid_zero_shot: bool | None = None,
    ) -> ReconstructionResult:
        """Reconstruct a 3D asset directly from 1 or N image file paths."""
        images, masks = load_image_tensors(
            image_paths=image_paths,
            image_size=self.cfg.model.image_size,
            device=self.device,
        )
        return self.reconstruct_tensors(
            images=images,
            c2w=c2w,
            masks=masks,
            output_path=output_path,
            hybrid_zero_shot=hybrid_zero_shot,
        )
