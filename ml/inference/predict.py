"""
Patch-based super-resolution inference preserving CRS and affine transform.
Never substitutes bicubic interpolation for a trained checkpoint.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from rasterio.transform import Affine

from ml.evaluation.metrics import (
    compute_ergas,
    compute_psnr,
    compute_residual_trust_map,
    compute_sam_degrees,
    compute_ssim,
    save_residual_heatmap_png,
    save_rgb_preview_png,
)
from ml.models.edsr import EDSR

try:
    import rasterio
except ImportError:
    rasterio = None  # type: ignore


def run_super_resolution_inference(
    input_path: str,
    checkpoint_path: str,
    output_path: str,
    reference_path: Optional[str] = None,
    previews_dir: Optional[str] = None,
    device_pref: str = "auto",
    tile_size: int = 128,
    overlap: int = 16,
) -> dict:
    if rasterio is None:
        raise RuntimeError("Rasterio is required for georeferenced super-resolution inference.")

    ckpt_file = Path(checkpoint_path)
    if not ckpt_file.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {checkpoint_path}")

    device = torch.device("cuda" if device_pref in ("auto", "cuda") and torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_file, map_location=device)
    meta = ckpt.get("meta", {})
    scale = int(meta.get("scale", 2))
    in_channels = int(meta.get("in_channels", 4))
    out_channels = int(meta.get("out_channels", in_channels))

    model = EDSR(
        in_channels=in_channels,
        out_channels=out_channels,
        n_resblocks=int(meta.get("n_resblocks", 16)),
        n_feats=int(meta.get("n_feats", 64)),
        scale=scale,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    t0 = time.time()
    with rasterio.open(input_path) as src:
        profile = src.profile.copy()
        data = src.read().astype(np.float32)
        src_transform: Affine = src.transform
        input_gsd_x = abs(float(src_transform.a)) if src_transform else None

    if data.shape[0] < in_channels:
        raise ValueError(
            f"Incompatible band count: checkpoint expects {in_channels} bands, input raster has {data.shape[0]}."
        )
    data = data[:in_channels]
    scaled_flag = data.max() > 2.0
    if scaled_flag:
        data = data / 10000.0
    data = np.clip(np.nan_to_num(data, nan=0.0), 0.0, 1.0)

    _, h, w = data.shape
    out_h, out_w = h * scale, w * scale
    out_arr = np.zeros((out_channels, out_h, out_w), dtype=np.float32)
    weight = np.zeros((1, out_h, out_w), dtype=np.float32)

    stride = max(1, tile_size - overlap)
    with torch.no_grad():
        for y in range(0, h, stride):
            for x in range(0, w, stride):
                y2 = min(y + tile_size, h)
                x2 = min(x + tile_size, w)
                y1 = max(0, y2 - tile_size)
                x1 = max(0, x2 - tile_size)

                patch = data[:, y1:y2, x1:x2]
                tensor = torch.from_numpy(patch).unsqueeze(0).to(device)
                pred = torch.clamp(model(tensor), 0.0, 1.0).squeeze(0).cpu().numpy()

                out_arr[:, y1 * scale : y2 * scale, x1 * scale : x2 * scale] += pred
                weight[:, y1 * scale : y2 * scale, x1 * scale : x2 * scale] += 1.0

    out_arr = out_arr / np.maximum(weight, 1e-6)

    # Preserve CRS and scale affine transform pixel dimensions
    new_transform = Affine(
        src_transform.a / scale,
        src_transform.b,
        src_transform.c,
        src_transform.d,
        src_transform.e / scale,
        src_transform.f,
    )
    out_write = (out_arr * 10000.0).astype(np.uint16) if scaled_flag else out_arr.astype(np.float32)

    profile.update(
        driver="GTiff",
        height=out_h,
        width=out_w,
        count=out_channels,
        transform=new_transform,
        dtype=out_write.dtype,
    )
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(output_path, "w", **profile) as dst:
        dst.write(out_write)

    metrics = {
        "psnrDb": None,
        "ssim": None,
        "samDeg": None,
        "ergas": None,
        "referenceAvailable": False,
        "referenceDescription": "No co-registered high-resolution reference supplied.",
        "evaluatedAt": None,
        "method": "Reference-based validation unavailable",
    }
    trust_summary = {
        "method": "Not evaluated (no reference or ensemble available)",
        "highConfidencePct": None,
        "moderateConfidencePct": None,
        "lowerConfidencePct": None,
        "notEvaluatedPct": 100.0,
    }

    orig_preview_name = None
    out_preview_name = None
    trust_heatmap_name = None
    if previews_dir:
        pdir = Path(previews_dir)
        pdir.mkdir(parents=True, exist_ok=True)
        stem = Path(output_path).stem
        if save_rgb_preview_png(data, str(pdir / f"{stem}_orig.png")):
            orig_preview_name = f"{stem}_orig.png"
        if save_rgb_preview_png(out_arr, str(pdir / f"{stem}_sr.png")):
            out_preview_name = f"{stem}_sr.png"

    if reference_path and Path(reference_path).exists():
        with rasterio.open(reference_path) as ref_src:
            ref = ref_src.read().astype(np.float32)[:out_channels]
        if ref.max() > 2.0:
            ref = ref / 10000.0
        ref = np.clip(np.nan_to_num(ref, nan=0.0), 0.0, 1.0)
        if ref.shape == out_arr.shape:
            ssim_val = compute_ssim(out_arr, ref)
            metrics = {
                "psnrDb": round(compute_psnr(out_arr, ref), 3),
                "ssim": round(ssim_val, 4) if ssim_val is not None else None,
                "samDeg": round(compute_sam_degrees(out_arr, ref), 3),
                "ergas": round(compute_ergas(out_arr, ref, scale=scale), 3),
                "referenceAvailable": True,
                "referenceDescription": f"Validated against co-registered reference: {Path(reference_path).name}",
                "evaluatedAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "method": "PSNR / SSIM / SAM / ERGAS against co-registered reference",
            }
            trust_summary = compute_residual_trust_map(out_arr, ref)
            if previews_dir:
                stem = Path(output_path).stem
                if save_residual_heatmap_png(out_arr, ref, str(Path(previews_dir) / f"{stem}_trust.png")):
                    trust_heatmap_name = f"{stem}_trust.png"

    duration_ms = int((time.time() - t0) * 1000)
    output_sampling_m = round(input_gsd_x / scale, 3) if input_gsd_x else None

    return {
        "outputPath": str(output_path),
        "outputFilename": Path(output_path).name,
        "inputResolutionM": round(input_gsd_x, 3) if input_gsd_x else None,
        "trainingRefResolutionM": 5.0 if scale == 2 else None,
        "outputSamplingResolutionM": output_sampling_m,
        "validatedEffectiveDetail": (
            f"Validated against {Path(reference_path).name}"
            if metrics["referenceAvailable"]
            else "Not validated against sub-4 m or 5 m ground truth"
        ),
        "durationMs": duration_ms,
        "metrics": metrics,
        "trustSummary": trust_summary,
        "originalPreviewUrl": f"/api/previews/{orig_preview_name}" if orig_preview_name else None,
        "previewUrl": f"/api/previews/{out_preview_name}" if out_preview_name else None,
        "trustHeatmapUrl": f"/api/previews/{trust_heatmap_name}" if trust_heatmap_name else None,
    }
