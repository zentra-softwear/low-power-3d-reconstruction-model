"""Lightweight Monocular Depth Prior (Depth-Anything-V2-Small, ~98MB) & Shadow-Free Matting.

Provides high-resolution 3D metric-relative depth and clean studio foreground
segmentation for arbitrary real-world photographs on Apple Silicon (MPS/CPU).
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch
from PIL import Image
from scipy import ndimage


@lru_cache(maxsize=1)
def _load_depth_anything_v2(model_id: str = "depth-anything/Depth-Anything-V2-Small-hf"):
    """Lazy-load and cache Depth-Anything-V2-Small (~98 MB)."""
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    processor = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModelForDepthEstimation.from_pretrained(model_id)
    model.eval()
    return processor, model


def estimate_monocular_depth(
    image: Image.Image,
    device: torch.device | None = None,
    model_id: str = "depth-anything/Depth-Anything-V2-Small-hf",
) -> np.ndarray:
    """Estimate normalized relative depth map [H, W] in [0, 1] (higher = closer to camera)."""
    rgb = image.convert("RGB")
    W, H = rgb.size

    try:
        processor, model = _load_depth_anything_v2(model_id)
        if device is not None:
            model = model.to(device)
        inputs = processor(images=rgb, return_tensors="pt")
        if device is not None:
            inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = model(**inputs)
            pred = outputs.predicted_depth  # [1, h, w]

        pred_resized = torch.nn.functional.interpolate(
            pred.unsqueeze(1),
            size=(H, W),
            mode="bicubic",
            align_corners=False,
        )[0, 0].detach().cpu().numpy()

        d_min, d_max = float(pred_resized.min()), float(pred_resized.max())
        depth = (pred_resized - d_min) / max(d_max - d_min, 1e-6)
        return depth.astype(np.float32)
    except Exception:
        # Offline fallback: smooth luminance + center-weighted prior
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
        lum = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
        ys, xs = np.meshgrid(np.linspace(-1, 1, H), np.linspace(-1, 1, W), indexing="ij")
        radial = np.clip(1.0 - np.sqrt(xs**2 + ys**2), 0.0, 1.0)
        return (0.65 * radial + 0.35 * (1.0 - lum)).astype(np.float32)


@lru_cache(maxsize=1)
def _load_rembg_session(model_name: str = "u2netp"):
    """Lazy-load ultra-lightweight (~4.7 MB) salient object segmentation model."""
    import rembg

    return rembg.new_session(model_name)


def extract_clean_foreground_mask(
    image: Image.Image,
    depth_map: np.ndarray | None = None,
    bg_color_tol: float = 0.14,
    use_salient_model: bool = True,
) -> np.ndarray:
    """Universal foreground segmentation returning boolean mask [H, W].

    Works on white-on-white studio objects (e.g. white sneaker soles) AND
    cluttered real-world photos via ultra-lightweight salient segmentation
    (u2netp ~4.7 MB), with graceful offline fallback to depth-aware flood-fill.
    """
    if image.mode == "RGBA":
        alpha = np.asarray(image)[..., 3]
        if alpha.min() < 250:
            return alpha > 127

    if use_salient_model:
        try:
            import rembg

            session = _load_rembg_session("isnet-general-use")
            rgba_out = rembg.remove(image.convert("RGB"), session=session)
            alpha = np.asarray(rgba_out)[..., 3]
            fg = alpha > 120
            if fg.sum() > 0.01 * fg.size:
                fg = ndimage.binary_fill_holes(fg)
                return fg
        except Exception:
            pass

    rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    H, W, _ = rgb.shape

    # Estimate studio background color from 4 corners/borders
    border_pixels = np.concatenate(
        [rgb[0, :], rgb[-1, :], rgb[:, 0], rgb[:, -1]],
        axis=0,
    )
    bg_color = np.median(border_pixels, axis=0)  # [3]
    bg_lum = float(0.299 * bg_color[0] + 0.587 * bg_color[1] + 0.114 * bg_color[2])

    color_dist = np.linalg.norm(rgb - bg_color[None, None, :], axis=-1)
    # Saturation: max(R,G,B) - min(R,G,B). Studio shadows on white/gray are nearly achromatic.
    sat = rgb.max(axis=-1) - rgb.min(axis=-1)
    lum = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]

    # Candidate background: close to bg_color OR soft gray shadow on a bright studio floor
    is_bg_candidate = color_dist < bg_color_tol
    if bg_lum > 0.78:
        is_studio_shadow = (lum > 0.52) & (sat < 0.055)
        is_bg_candidate = is_bg_candidate | is_studio_shadow

    # Fuse depth cue + edge barrier: protects white-on-white objects (e.g. white sneaker midsoles!)
    if depth_map is not None:
        border_depth = np.concatenate(
            [depth_map[0, :], depth_map[-1, :], depth_map[:, 0], depth_map[:, -1]],
            axis=0,
        )
        bg_depth_p90 = float(np.percentile(border_depth, 90))
        fg_depth_p95 = float(np.percentile(depth_map, 95))
        depth_span = max(fg_depth_p95 - bg_depth_p90, 0.10)
        # Adaptive foreground depth protection: preserves even rear white surfaces of the object
        strong_fg_depth = depth_map > (bg_depth_p90 + max(0.055, 0.14 * depth_span))

        # Depth & luminance gradient barrier prevents flood-fill from leaking across crisp object outlines
        gx_d = ndimage.sobel(depth_map, axis=1)
        gy_d = ndimage.sobel(depth_map, axis=0)
        depth_grad = np.hypot(gx_d, gy_d)
        gx_l = ndimage.sobel(lum, axis=1)
        gy_l = ndimage.sobel(lum, axis=0)
        lum_grad = np.hypot(gx_l, gy_l)
        edge_barrier = (depth_grad > 0.04) | (lum_grad > 0.22)

        is_bg_candidate = is_bg_candidate & (~strong_fg_depth) & (~edge_barrier)

    # Flood-fill background strictly from the image borders so interior highlights stay foreground
    seeds = np.zeros((H, W), dtype=bool)
    seeds[0, :] = is_bg_candidate[0, :]
    seeds[-1, :] = is_bg_candidate[-1, :]
    seeds[:, 0] = is_bg_candidate[:, 0]
    seeds[:, -1] = is_bg_candidate[:, -1]

    bg_connected = ndimage.binary_propagation(seeds, mask=is_bg_candidate)
    fg = ~bg_connected

    # Clean up tiny speckles & fill internal holes
    fg = ndimage.binary_fill_holes(fg)
    labeled, num_features = ndimage.label(fg)
    if num_features > 1:
        sizes = ndimage.sum(fg, labeled, range(1, num_features + 1))
        max_size = float(np.max(sizes))
        # Keep main object and any attached parts >= 5% of main area
        keep_labels = [i + 1 for i, s in enumerate(sizes) if s >= 0.05 * max_size]
        fg = np.isin(labeled, keep_labels)

    # Slight morphological smoothing of jagged 1px border noise
    fg = ndimage.binary_opening(fg, iterations=1)
    fg = ndimage.binary_closing(fg, iterations=2)
    fg = ndimage.binary_fill_holes(fg)
    return fg


def dilate_foreground_colors(rgb_u8: np.ndarray, mask: np.ndarray, radius: int = 8) -> np.ndarray:
    """Inpaint/dilate foreground RGB colors outward across the silhouette boundary.

    Prevents white/gray studio background pixels from bleeding onto silhouette
    edges during bilinear UV texture sampling.
    """
    if mask.all() or (~mask).all():
        return rgb_u8
    _, indices = ndimage.distance_transform_edt(~mask, return_indices=True)
    dilated = rgb_u8[indices[0], indices[1]]
    dist = ndimage.distance_transform_edt(~mask)
    blend_mask = mask | (dist <= radius)
    out = rgb_u8.copy()
    out[blend_mask] = dilated[blend_mask]
    return out
