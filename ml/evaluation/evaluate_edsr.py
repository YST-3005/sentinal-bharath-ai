"""
Held-out Test Set Evaluator for Trained EDSR Super-Resolution Checkpoints.
Computes real PSNR, SSIM, SAM, ERGAS, residual trust distribution, and saves
visual comparison PNGs + JSON report. Never fabricates metrics.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from ml.datasets.sen2venus_loader import Sen2VenusPair, load_pair_arrays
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


def _bicubic_upsample(lr: np.ndarray, scale: int) -> np.ndarray:
    t = torch.from_numpy(lr).unsqueeze(0)
    up = torch.nn.functional.interpolate(t, scale_factor=scale, mode="bicubic", align_corners=False)
    return torch.clamp(up.squeeze(0), 0.0, 1.0).numpy()


def evaluate_checkpoint_on_pairs(
    checkpoint_path: str,
    test_pairs: list[Sen2VenusPair],
    output_dir: str,
    device_pref: str = "auto",
    max_samples: int = 100,
) -> dict:
    ckpt_file = Path(checkpoint_path)
    if not ckpt_file.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    if not test_pairs:
        raise ValueError("Held-out test split is empty; cannot compute test evaluation metrics.")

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

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    edsr_metrics = {"psnr": [], "ssim": [], "sam": [], "ergas": []}
    bicubic_metrics = {"psnr": [], "ssim": [], "sam": [], "ergas": []}
    trust_agg = {"high": [], "mod": [], "low": []}

    selected = test_pairs[:max_samples]
    saved_preview = None

    with torch.no_grad():
        for idx, pair in enumerate(selected):
            lr, hr = load_pair_arrays(pair)
            if lr.shape[0] != in_channels or hr.shape[0] != out_channels:
                continue
            inp = torch.from_numpy(lr).unsqueeze(0).to(device)
            pred = torch.clamp(model(inp), 0.0, 1.0).squeeze(0).cpu().numpy()
            if pred.shape != hr.shape:
                continue

            edsr_metrics["psnr"].append(compute_psnr(pred, hr))
            s_val = compute_ssim(pred, hr)
            if s_val is not None:
                edsr_metrics["ssim"].append(s_val)
            edsr_metrics["sam"].append(compute_sam_degrees(pred, hr))
            edsr_metrics["ergas"].append(compute_ergas(pred, hr, scale=scale))

            bic = _bicubic_upsample(lr, scale)
            bicubic_metrics["psnr"].append(compute_psnr(bic, hr))
            b_ssim = compute_ssim(bic, hr)
            if b_ssim is not None:
                bicubic_metrics["ssim"].append(b_ssim)
            bicubic_metrics["sam"].append(compute_sam_degrees(bic, hr))
            bicubic_metrics["ergas"].append(compute_ergas(bic, hr, scale=scale))

            tm = compute_residual_trust_map(pred, hr)
            trust_agg["high"].append(tm["highConfidencePct"])
            trust_agg["mod"].append(tm["moderateConfidencePct"])
            trust_agg["low"].append(tm["lowerConfidencePct"])

            if idx == 0:
                save_rgb_preview_png(lr, str(out_path / "test_sample0_lr.png"))
                save_rgb_preview_png(pred, str(out_path / "test_sample0_edsr.png"))
                save_rgb_preview_png(hr, str(out_path / "test_sample0_ref5m.png"))
                save_residual_heatmap_png(pred, hr, str(out_path / "test_sample0_trust.png"))
                saved_preview = {
                    "lr": str(out_path / "test_sample0_lr.png"),
                    "edsr": str(out_path / "test_sample0_edsr.png"),
                    "ref": str(out_path / "test_sample0_ref5m.png"),
                    "trust": str(out_path / "test_sample0_trust.png"),
                }

    def _mean(xs: list[float]) -> float | None:
        return round(float(np.mean(xs)), 4) if xs else None

    report = {
        "evaluatedAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "checkpoint": str(ckpt_file),
        "samplesEvaluated": len(edsr_metrics["psnr"]),
        "testSites": sorted({p.site for p in selected}),
        "trainingReferenceResolutionM": 5.0 if scale == 2 else None,
        "sub4mValidated": False,
        "scientificNote": (
            "Evaluated against registered VENuS 5 m reference imagery. Does NOT validate sub-4 m effective spatial detail."
        ),
        "edsr": {
            "psnrDb": _mean(edsr_metrics["psnr"]),
            "ssim": _mean(edsr_metrics["ssim"]),
            "samDeg": _mean(edsr_metrics["sam"]),
            "ergas": _mean(edsr_metrics["ergas"]),
        },
        "bicubicBaseline": {
            "psnrDb": _mean(bicubic_metrics["psnr"]),
            "ssim": _mean(bicubic_metrics["ssim"]),
            "samDeg": _mean(bicubic_metrics["sam"]),
            "ergas": _mean(bicubic_metrics["ergas"]),
        },
        "trustDistributionPct": {
            "higherConfidence": _mean(trust_agg["high"]),
            "moderateConfidence": _mean(trust_agg["mod"]),
            "lowerConfidence": _mean(trust_agg["low"]),
        },
        "visualPreviews": saved_preview,
    }

    report_file = out_path / "evaluation_report.json"
    report_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
