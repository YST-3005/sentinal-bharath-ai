"""
Scientific evaluation and uncertainty metrics for multispectral super-resolution.
All metrics require a genuine co-registered ground-truth reference raster.
If no reference is available, callers must report reference_available = False.
"""

from __future__ import annotations

import numpy as np

try:
    from skimage.metrics import structural_similarity as skimage_ssim
except ImportError:
    skimage_ssim = None  # type: ignore


def compute_psnr(pred: np.ndarray, ref: np.ndarray, data_range: float = 1.0) -> float:
    mse = float(np.mean((pred.astype(np.float64) - ref.astype(np.float64)) ** 2))
    if mse <= 1e-12:
        return 100.0
    return float(20.0 * np.log10(data_range / np.sqrt(mse)))


def compute_ssim(pred: np.ndarray, ref: np.ndarray, data_range: float = 1.0) -> float | None:
    if skimage_ssim is None:
        return None
    # pred/ref shape: (C, H, W)
    scores = []
    for c in range(pred.shape[0]):
        s = skimage_ssim(ref[c], pred[c], data_range=data_range)
        scores.append(float(s))
    return float(np.mean(scores))


def compute_sam_degrees(pred: np.ndarray, ref: np.ndarray, eps: float = 1e-8) -> float:
    """Spectral Angle Mapper (SAM) in degrees across bands."""
    dot = np.sum(pred * ref, axis=0)
    norm_p = np.linalg.norm(pred, axis=0)
    norm_r = np.linalg.norm(ref, axis=0)
    cos_angle = np.clip(dot / (norm_p * norm_r + eps), -1.0, 1.0)
    angles = np.arccos(cos_angle)
    return float(np.degrees(np.mean(angles)))


def compute_ergas(pred: np.ndarray, ref: np.ndarray, scale: int = 2, eps: float = 1e-8) -> float:
    """Erreur Relative Globale Adimensionnelle de Synthese (ERGAS)."""
    n_bands = pred.shape[0]
    acc = 0.0
    for c in range(n_bands):
        rmse = float(np.sqrt(np.mean((pred[c] - ref[c]) ** 2)))
        mean_ref = float(np.mean(ref[c]))
        acc += (rmse / (mean_ref + eps)) ** 2
    return float(100.0 * (1.0 / scale) * np.sqrt(acc / n_bands))


def compute_residual_trust_map(pred: np.ndarray, ref: np.ndarray) -> dict:
    """
    Derives documented pixel-wise confidence classes strictly from reconstruction
    residuals against a co-registered reference image.
    """
    residual = np.mean(np.abs(pred - ref), axis=0)
    high = float(np.mean(residual < 0.03) * 100.0)
    moderate = float(np.mean((residual >= 0.03) & (residual < 0.08)) * 100.0)
    lower = float(np.mean(residual >= 0.08) * 100.0)
    return {
        "method": "Per-pixel L1 reconstruction residual against co-registered reference",
        "highConfidencePct": round(high, 2),
        "moderateConfidencePct": round(moderate, 2),
        "lowerConfidencePct": round(lower, 2),
        "notEvaluatedPct": 0.0,
    }


def save_rgb_preview_png(arr: np.ndarray, output_path: str) -> str | None:
    """
    Renders a genuine RGB quick-look PNG from a normalized (C, H, W) reflectance array.
    Uses 2–98 percentile stretch for visualization only; GeoTIFF outputs retain raw reflectance.
    """
    try:
        from PIL import Image
    except ImportError:
        return None

    if arr.ndim != 3 or arr.shape[0] == 0:
        return None

    if arr.shape[0] >= 3:
        # Assume Sentinel-2 ordering (B02=Blue, B03=Green, B04=Red) when >= 3 bands
        rgb = np.stack([arr[2], arr[1], arr[0]], axis=-1).astype(np.float32)
    else:
        rgb = np.repeat(arr[0:1].transpose(1, 2, 0), 3, axis=-1).astype(np.float32)

    rgb = np.nan_to_num(rgb, nan=0.0, posinf=1.0, neginf=0.0)
    p2, p98 = np.percentile(rgb, (2, 98))
    if p98 > p2 + 1e-6:
        stretched = np.clip((rgb - p2) / (p98 - p2), 0.0, 1.0)
    else:
        stretched = np.clip(rgb, 0.0, 1.0)

    img = Image.fromarray((stretched * 255.0).astype(np.uint8), mode="RGB")
    img.save(output_path, format="PNG")
    return output_path


def save_residual_heatmap_png(pred: np.ndarray, ref: np.ndarray, output_path: str) -> str | None:
    """
    Saves a documented per-pixel L1 residual trust map PNG:
    - Emerald: < 0.03 (higher confidence)
    - Cyan: 0.03–0.08 (moderate confidence)
    - Amber: >= 0.08 (lower confidence)
    """
    try:
        from PIL import Image
    except ImportError:
        return None

    residual = np.mean(np.abs(pred - ref), axis=0)
    h, w = residual.shape
    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    high = residual < 0.03
    mod = (residual >= 0.03) & (residual < 0.08)
    low = residual >= 0.08

    canvas[high] = [16, 185, 129]
    canvas[mod] = [34, 211, 238]
    canvas[low] = [245, 158, 11]

    Image.fromarray(canvas, mode="RGB").save(output_path, format="PNG")
    return output_path
