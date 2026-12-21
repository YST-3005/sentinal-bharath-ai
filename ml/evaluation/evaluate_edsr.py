"""
Held-out Test Set Evaluator for Trained EDSR Super-Resolution Checkpoints.

Evaluates EDSR and bicubic interpolation on the EXACT SAME individual held-out
patches (expanding stacked (N, C, H, W) tensor files rather than only patch 0).
Computes real PSNR, SSIM, SAM, ERGAS, an uncalibrated L1 residual-based
diagnostic, and saves visual comparison PNGs + JSON report. Never fabricates metrics.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from ml.datasets.sen2venus_loader import (
    PairStackCache,
    Sen2VenusPair,
    Sen2VenusPatchRef,
    build_patch_index,
)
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
    max_samples: Optional[int] = 100,
    test_patch_refs: Optional[list[Sen2VenusPatchRef]] = None,
    max_cached_files: int = 4,
    reflectance_scale: float = 10000.0,
) -> dict:
    ckpt_file = Path(checkpoint_path)
    if not ckpt_file.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    if not test_pairs and not test_patch_refs:
        raise ValueError("Held-out test split is empty; cannot compute test evaluation metrics.")
    if max_samples is not None and max_samples <= 0:
        raise ValueError(f"max_samples must be positive or None, got {max_samples}.")

    device = torch.device("cuda" if device_pref in ("auto", "cuda") and torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_file, map_location=device, weights_only=False)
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

    if test_patch_refs is not None:
        all_patch_refs = list(test_patch_refs)
        all_test_files = sorted({(r.pair.site, str(r.pair.lr_path)) for r in all_patch_refs})
        all_test_sites = sorted({r.pair.site for r in all_patch_refs})
        for r in all_patch_refs:
            if r.pair.scale != scale:
                raise ValueError(
                    f"Test patch scale mismatch for {r.pair.lr_path.name}: expected {scale}x, got {r.pair.scale}x."
                )
    else:
        all_patch_refs, idx_summary = build_patch_index(
            test_pairs,
            scale=scale,
            expected_channels=in_channels,
        )
        all_test_files = sorted({(p.site, str(p.lr_path)) for p in test_pairs})
        all_test_sites = idx_summary["sites"]

    if not all_patch_refs:
        raise ValueError("Held-out test split contains 0 individual patches.")

    selected = all_patch_refs[:max_samples] if max_samples is not None else all_patch_refs
    cache = PairStackCache(
        max_cached_files=max_cached_files,
        reflectance_scale=reflectance_scale,
        expected_channels=in_channels,
    )

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    edsr_metrics: dict[str, list[float]] = {"psnr": [], "ssim": [], "sam": [], "ergas": []}
    bicubic_metrics: dict[str, list[float]] = {"psnr": [], "ssim": [], "sam": [], "ergas": []}
    residual_agg: dict[str, list[float]] = {"low": [], "mod": [], "high": []}
    evaluated_site_patches: dict[str, int] = {}
    evaluated_files: set[str] = set()

    saved_preview = None
    sample0_source = None

    with torch.no_grad():
        for idx, ref in enumerate(selected):
            lr_stack, hr_stack = cache.get(ref.pair)
            if ref.patch_idx < 0 or ref.patch_idx >= lr_stack.shape[0]:
                raise IndexError(
                    f"Test patch index {ref.patch_idx} out of range for {ref.pair.lr_path.name} "
                    f"(patch count: {lr_stack.shape[0]})."
                )
            lr = lr_stack[ref.patch_idx]
            hr = hr_stack[ref.patch_idx]

            if lr.shape[0] != in_channels or hr.shape[0] != out_channels:
                raise ValueError(
                    f"Incompatible channel count at {ref.pair.lr_path.name}[{ref.patch_idx}]: "
                    f"checkpoint expects ({in_channels}->{out_channels}), got ({lr.shape[0]}->{hr.shape[0]})."
                )

            inp = torch.from_numpy(np.ascontiguousarray(lr, dtype=np.float32)).unsqueeze(0).to(device)
            pred = torch.clamp(model(inp), 0.0, 1.0).squeeze(0).cpu().numpy()
            if pred.shape != hr.shape:
                raise ValueError(
                    f"Model output shape {pred.shape} does not match reference shape {hr.shape} "
                    f"at {ref.pair.lr_path.name}[{ref.patch_idx}]."
                )

            edsr_metrics["psnr"].append(compute_psnr(pred, hr))
            s_val = compute_ssim(pred, hr)
            if s_val is not None:
                edsr_metrics["ssim"].append(s_val)
            edsr_metrics["sam"].append(compute_sam_degrees(pred, hr))
            edsr_metrics["ergas"].append(compute_ergas(pred, hr, scale=scale))

            # Bicubic evaluated on the EXACT same individual LR/HR patch
            bic = _bicubic_upsample(lr, scale)
            bicubic_metrics["psnr"].append(compute_psnr(bic, hr))
            b_ssim = compute_ssim(bic, hr)
            if b_ssim is not None:
                bicubic_metrics["ssim"].append(b_ssim)
            bicubic_metrics["sam"].append(compute_sam_degrees(bic, hr))
            bicubic_metrics["ergas"].append(compute_ergas(bic, hr, scale=scale))

            tm = compute_residual_trust_map(pred, hr)
            residual_agg["low"].append(tm["lowResidualPct"])
            residual_agg["mod"].append(tm["moderateResidualPct"])
            residual_agg["high"].append(tm["highResidualPct"])

            evaluated_site_patches[ref.pair.site] = evaluated_site_patches.get(ref.pair.site, 0) + 1
            evaluated_files.add(str(ref.pair.lr_path))

            if idx == 0:
                save_rgb_preview_png(lr, str(out_path / "test_sample0_lr.png"))
                save_rgb_preview_png(pred, str(out_path / "test_sample0_edsr.png"))
                save_rgb_preview_png(hr, str(out_path / "test_sample0_ref5m.png"))
                save_residual_heatmap_png(pred, hr, str(out_path / "test_sample0_residual_diag.png"))
                saved_preview = {
                    "lr": str(out_path / "test_sample0_lr.png"),
                    "edsr": str(out_path / "test_sample0_edsr.png"),
                    "ref": str(out_path / "test_sample0_ref5m.png"),
                    "residual": str(out_path / "test_sample0_residual_diag.png"),
                    "trust": str(out_path / "test_sample0_residual_diag.png"),
                }
                sample0_source = {
                    "site": ref.pair.site,
                    "lrFile": ref.pair.lr_path.name,
                    "hrFile": ref.pair.hr_path.name,
                    "patchIndex": ref.patch_idx,
                }

    def _mean(xs: list[float]) -> float | None:
        return round(float(np.mean(xs)), 4) if xs else None

    diagnostic_note = (
        "Computed strictly from per-pixel L1 reconstruction residuals against the registered "
        "reference imagery. This is an uncalibrated residual-based diagnostic, NOT calibrated "
        "predictive uncertainty."
    )

    report = {
        "evaluatedAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "checkpoint": str(ckpt_file),
        "checkpointEpoch": ckpt.get("epoch"),
        "samplesEvaluated": len(edsr_metrics["psnr"]),
        "totalTestPatches": len(all_patch_refs),
        "totalTestFiles": len(all_test_files),
        "filesEvaluated": len(evaluated_files),
        "maxSamplesLimit": max_samples,
        "testSites": sorted(evaluated_site_patches.keys()),
        "allTestSites": all_test_sites,
        "sitePatchCounts": dict(sorted(evaluated_site_patches.items())),
        "sample0Source": sample0_source,
        "trainingReferenceResolutionM": 5.0 if scale == 2 else None,
        "sub4mValidated": False,
        "scientificNote": (
            "Evaluated against registered VENuS 5 m reference imagery. Does NOT validate "
            "sub-4 m effective spatial detail."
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
        "residualDiagnostic": {
            "label": "Uncalibrated L1 residual-based diagnostic (not predictive uncertainty)",
            "isCalibratedUncertainty": False,
            "lowResidualPct": _mean(residual_agg["low"]),
            "moderateResidualPct": _mean(residual_agg["mod"]),
            "highResidualPct": _mean(residual_agg["high"]),
            "note": diagnostic_note,
        },
        # Backward-compatible summary key with explicit uncalibrated labeling
        "trustDistributionPct": {
            "label": "Uncalibrated L1 residual-based diagnostic (not predictive uncertainty)",
            "isCalibratedUncertainty": False,
            "higherConfidence": _mean(residual_agg["low"]),
            "moderateConfidence": _mean(residual_agg["mod"]),
            "lowerConfidence": _mean(residual_agg["high"]),
            "note": diagnostic_note,
        },
        "visualPreviews": saved_preview,
    }

    report_file = out_path / "evaluation_report.json"
    report_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
