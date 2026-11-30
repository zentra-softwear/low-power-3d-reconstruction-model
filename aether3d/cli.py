"""Command-line interface for AETHER-3D."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from aether3d.config import AetherConfig, ModelConfig, QuantizationConfig
from aether3d.core.quantization import model_memory_report, quantize_model_linear_layers
from aether3d.engine.device import detect_best_device, hardware_summary
from aether3d.engine.pipeline import Aether3DPipeline
from aether3d.models.aether_model import AETHER3DModel
from aether3d.training.dataset import Procedural3DDataset
from aether3d.training.distill import AetherDistillationTrainer


def _cmd_info(_args: argparse.Namespace) -> None:
    print(json.dumps(hardware_summary(), indent=2))


def _cmd_benchmark(args: argparse.Namespace) -> None:
    cfg = AetherConfig.from_yaml(args.config) if args.config else AetherConfig()
    device = detect_best_device()
    print(f"AETHER-3D Benchmark | Device: {device} | Mode: {args.quant}")

    model_fp32 = AETHER3DModel(cfg.model)
    fp32_rep = model_memory_report(model_fp32)

    model = AETHER3DModel(cfg.model)
    if args.quant != "fp32":
        quantize_model_linear_layers(model, mode=args.quant, group_size=cfg.quantization.group_size)
    model = model.to(device).eval()
    q_rep = model_memory_report(model)

    dummy_imgs = torch.rand(1, args.views, 3, cfg.model.image_size, cfg.model.image_size, device=device)
    # Warmup
    with torch.no_grad():
        _ = model.generate(dummy_imgs, num_steps=cfg.model.flow_steps)

    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(dummy_imgs, num_steps=cfg.model.flow_steps)
    elapsed = time.perf_counter() - t0

    howl = model.compress_sdf_to_howl(out["medium_sdf"]).compression_stats()
    result = {
        "device": str(device),
        "views": args.views,
        "flow_steps": cfg.model.flow_steps,
        "quant_mode": args.quant,
        "total_params": int(fp32_rep["total_params"]),
        "fp32_ram_mb": round(fp32_rep["ram_mb"], 2),
        "quantized_ram_mb": round(q_rep["ram_mb"], 2),
        "bitnet_packed_mb": round(q_rep["bitnet_packed_mb"], 2),
        "neural_latency_sec": round(elapsed, 3),
        "howl_compression_ratio": round(howl["compression_ratio"], 2),
        "howl_active_node_ratio": round(howl["active_node_ratio"], 4),
    }
    print(json.dumps(result, indent=2))


def _cmd_reconstruct(args: argparse.Namespace) -> None:
    if args.mode_v2 and len(args.images) >= 1:
        from aether3d.engine.generative_3d import reconstruct_generative_3d

        res_v2 = reconstruct_generative_3d(
            image_path=args.images[0],
            output_path=args.output,
            num_inference_steps=5,
            octree_resolution=args.mc_res,
            quantize_int4=(args.quant != "fp32"),
            bake_pbr_uv=args.bake_pbr,
            device=detect_best_device(),
        )
        summary = {
            "mode": "aether3d_v2.0_generative_flow_dit",
            "output_path": str(res_v2.export_path),
            "vertices": len(res_v2.mesh.vertices),
            "faces": len(res_v2.mesh.faces),
            "glb_mb": round(res_v2.export_path.stat().st_size / (1024 * 1024), 2) if res_v2.export_path else 0.0,
            "dit_ram_mb": round(res_v2.memory_stats["ram_mb"], 2),
            "timings_sec": {k: round(v, 3) for k, v in res_v2.timings_sec.items()},
        }
        print(json.dumps(summary, indent=2))
        return

    if args.mode_360 and len(args.images) >= 1:
        from aether3d.engine.neural_360 import reconstruct_360_single_image

        extra_imgs = args.images[1:] if len(args.images) > 1 else None
        res_360 = reconstruct_360_single_image(
            image_path=args.images[0],
            output_path=args.output,
            mc_resolution=args.mc_res,
            quantize_int4=(args.quant != "fp32"),
            bake_pbr_uv=(args.bake_pbr or bool(extra_imgs)),
            extra_image_paths=extra_imgs,
            device=detect_best_device(),
        )
        summary = {
            "mode": "aether3d_v1.2_multiview_360_orm_pbr" if extra_imgs else ("aether3d_v1.1_studio_orm_pbr_360" if args.bake_pbr else "aether3d_v1.1_true_360_neural"),
            "output_path": str(res_360.export_path),
            "vertices": len(res_360.mesh.vertices),
            "faces": len(res_360.mesh.faces),
            "glb_mb": round(res_360.export_path.stat().st_size / (1024 * 1024), 2) if res_360.export_path else 0.0,
            "model_ram_mb": round(res_360.memory_stats["ram_mb"], 2),
            "timings_sec": {k: round(v, 3) for k, v in res_360.timings_sec.items()},
        }
        print(json.dumps(summary, indent=2))
        return

    if args.highres and len(args.images) == 1:
        from aether3d.geometry.highres_reconstruct import reconstruct_highres_single_image

        res_hr = reconstruct_highres_single_image(
            image_path=args.images[0],
            output_path=args.output,
            grid_res=args.grid_res,
            device=detect_best_device(),
        )
        summary = {
            "mode": "highres_depth_sculpted_v0.3",
            "output_path": str(res_hr.export_path),
            "vertices": len(res_hr.mesh.vertices),
            "faces": len(res_hr.mesh.faces),
            "glb_mb": round(res_hr.export_path.stat().st_size / (1024 * 1024), 2) if res_hr.export_path else 0.0,
            "timings_sec": {k: round(v, 3) for k, v in res_hr.timings_sec.items()},
        }
        print(json.dumps(summary, indent=2))
        return

    cfg = AetherConfig.from_yaml(args.config) if args.config else AetherConfig()
    cfg.quantization = QuantizationConfig(mode=args.quant)
    cfg.refinement.steps = args.refine_steps

    pipeline = Aether3DPipeline(cfg=cfg, checkpoint_path=args.checkpoint)
    res = pipeline.reconstruct_files(
        image_paths=args.images,
        output_path=args.output,
    )
    summary = {
        "mode": "neural_howl_pixel_snap",
        "output_path": str(res.export_path),
        "vertices": len(res.mesh.vertices),
        "faces": len(res.mesh.faces),
        "timings_sec": {k: round(v, 3) for k, v in res.timings_sec.items()},
        "howl_compression_ratio": round(res.howl_stats["compression_ratio"], 2),
        "model_ram_mb": round(res.memory_stats["ram_mb"], 2),
    }
    print(json.dumps(summary, indent=2))


def _cmd_train_demo(args: argparse.Namespace) -> None:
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
    )
    model = AETHER3DModel(cfg)
    dataset = Procedural3DDataset(
        num_samples=args.samples,
        num_views=2,
        image_size=cfg.image_size,
        medium_res=cfg.medium_res,
    )
    trainer = AetherDistillationTrainer(model=model, lr=1e-3)
    history = trainer.fit(
        dataset=dataset,
        epochs=args.epochs,
        batch_size=args.batch_size,
        qat_start_epoch=max(2, args.epochs // 2) if args.qat else None,
        save_path=args.save_path,
    )
    print(json.dumps({"history": history, "saved_to": str(args.save_path)}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="aether3d",
        description="AETHER-3D: Ultra-low-power local 3D reconstruction for Apple Silicon.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="Show host hardware and Apple MLX/MPS availability.")
    p_info.set_defaults(func=_cmd_info)

    p_bench = sub.add_parser("benchmark", help="Benchmark memory footprint and inference latency.")
    p_bench.add_argument("--config", type=str, default=None, help="Path to YAML config.")
    p_bench.add_argument("--quant", type=str, default="int4", choices=["fp32", "int4", "bitnet158"])
    p_bench.add_argument("--views", type=int, default=1, help="Number of input views (1 or N).")
    p_bench.set_defaults(func=_cmd_benchmark)

    p_rec = sub.add_parser("reconstruct", help="Reconstruct a 3D mesh (.glb/.obj) from 1 or N images.")
    p_rec.add_argument("--images", nargs="+", required=True, help="1 or more input image paths.")
    p_rec.add_argument("--output", type=str, required=True, help="Output path (.glb, .obj, .ply).")
    p_rec.add_argument("--config", type=str, default=None, help="Optional YAML config path.")
    p_rec.add_argument("--checkpoint", type=str, default=None, help="Optional trained checkpoint .pt path.")
    p_rec.add_argument("--quant", type=str, default="int4", choices=["fp32", "int4", "bitnet158"])
    p_rec.add_argument("--refine-steps", type=int, default=35, help="Pixel-Aligned Snap iterations.")
    p_rec.add_argument("--highres", action="store_true", help="Use v0.3 High-Res Depth-Sculpted 1K PBR mode (single real photo).")
    p_rec.add_argument("--grid-res", type=int, default=320, help="Surface grid resolution for --highres mode (default: 320).")
    p_rec.add_argument("--360", dest="mode_360", action="store_true", help="Use True 360-Degree Coherent Neural 3D mode (reconstructs unseen sides & back!).")
    p_rec.add_argument("--v2", dest="mode_v2", action="store_true", help="Use AETHER-3D v2.0 Generative 3D Flow-Matching DiT (Hunyuan3D-2mini-Turbo + INT4 + Harmonic 3D PBR!).")
    p_rec.add_argument("--mc-res", type=int, default=256, help="Marching Cubes / Octree resolution (default: 256).")
    p_rec.add_argument("--bake-pbr", action="store_true", help="Unwrap UVs (xatlas) & bake 1K De-Lit BaseColor + ORM (AO/Rough/Metal) + Normal PBR maps into .glb.")
    p_rec.set_defaults(func=_cmd_reconstruct)

    p_train = sub.add_parser("train-demo", help="Run a fast zero-download distillation + QAT smoke test.")
    p_train.add_argument("--samples", type=int, default=16)
    p_train.add_argument("--epochs", type=int, default=3)
    p_train.add_argument("--batch-size", type=int, default=4)
    p_train.add_argument("--qat", action="store_true", help="Enable BitNet 1.58-bit QAT mid-training.")
    p_train.add_argument("--save-path", type=str, default="checkpoints/demo_aether3d.pt")
    p_train.set_defaults(func=_cmd_train_demo)

    p_studio = sub.add_parser("studio", help="Launch local interactive 3D Web Studio (Three.js PBR viewer).")
    p_studio.add_argument("--host", type=str, default="127.0.0.1")
    p_studio.add_argument("--port", type=int, default=7860)
    p_studio.set_defaults(func=lambda a: __import__("aether3d.studio.server", fromlist=["run_studio_server"]).run_studio_server(host=a.host, port=a.port))

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
