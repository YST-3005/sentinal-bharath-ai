"""
Real SEN2VENuS paired dataset loader (Sentinel-2 10 m -> VENuS 5 m reference).
Official dataset: https://zenodo.org/records/6514159 (DOI: 10.5281/zenodo.6514159)

Supports BOTH official formats:
1. Official SEN2VENuS PyTorch tensor pairs inside extracted site folders:
     *_10m_b2b3b4b8.pt  <->  *_05m_b2b3b4b8.pt  (2x scale, 4 bands: B2/B3/B4/B8)
   (Also supports optional *_20m_b5b6b7b8a.pt <-> *_05m_b5b6b7b8a.pt at 4x scale.)
2. Co-registered GeoTIFF pairs:
     *_s2_*.tif / *_vs_*.tif  or  *_10m.tif / *_5m.tif

Important scientific rules:
- Splits strictly by SITE directory when multiple sites exist to prevent patch data leakage.
- BigEarthNet-S2 is NOT a paired high-resolution SR dataset and must not be loaded here.
- SpaceNet imagery must NOT be mixed here without verified co-registration.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List

import numpy as np
import torch
from torch.utils.data import Dataset

try:
    import rasterio
except ImportError:
    rasterio = None  # type: ignore


@dataclass(frozen=True)
class Sen2VenusPair:
    lr_path: Path
    hr_path: Path
    site: str
    fmt: str  # "pt" or "tif"
    scale: int


def _infer_site(path: Path, root: Path) -> str:
    try:
        rel_parts = path.relative_to(root).parts
        # e.g. sites/KUDALIAR/... -> KUDALIAR
        if len(rel_parts) >= 2 and rel_parts[0] == "sites":
            return rel_parts[1]
        if len(rel_parts) >= 1:
            return rel_parts[0]
    except ValueError:
        pass
    return path.parent.name


def discover_sen2venus_pairs(root_dir: str, scale: int = 2) -> List[Sen2VenusPair]:
    """
    Discovers verified paired LR/HR samples from official SEN2VENuS .pt archives
    or co-registered GeoTIFF pairs.
    """
    base = Path(root_dir)
    if not base.exists() or not base.is_dir():
        return []

    pairs: List[Sen2VenusPair] = []

    # 1. Official SEN2VENuS PyTorch tensor format
    if scale == 2:
        lr_tag, hr_tag = "_10m_b2b3b4b8", "_05m_b2b3b4b8"
    elif scale == 4:
        lr_tag, hr_tag = "_20m_b5b6b7b8a", "_05m_b5b6b7b8a"
    else:
        lr_tag, hr_tag = "", ""

    if lr_tag:
        for lr_path in sorted(base.rglob(f"*{lr_tag}.pt")):
            hr_path = lr_path.with_name(lr_path.name.replace(lr_tag, hr_tag))
            if hr_path.exists():
                pairs.append(
                    Sen2VenusPair(
                        lr_path=lr_path,
                        hr_path=hr_path,
                        site=_infer_site(lr_path, base),
                        fmt="pt",
                        scale=scale,
                    )
                )

    # 2. GeoTIFF paired format fallback
    if not pairs:
        tifs = sorted(base.rglob("*.tif")) + sorted(base.rglob("*.tiff"))
        lr_candidates = [p for p in tifs if any(tag in p.stem.lower() for tag in ["_s2_", "_10m", "lr_"])]
        for lr_path in lr_candidates:
            stem = lr_path.stem
            hr_candidates = [
                lr_path.with_name(stem.replace("_s2_", "_vs_") + lr_path.suffix),
                lr_path.with_name(stem.replace("_10m", "_5m") + lr_path.suffix),
                lr_path.with_name(stem.replace("lr_", "hr_") + lr_path.suffix),
                lr_path.with_name(stem.replace("_S2_", "_VS_") + lr_path.suffix),
            ]
            for hr_path in hr_candidates:
                if hr_path.exists() and hr_path != lr_path:
                    pairs.append(
                        Sen2VenusPair(
                            lr_path=lr_path,
                            hr_path=hr_path,
                            site=_infer_site(lr_path, base),
                            fmt="tif",
                            scale=scale,
                        )
                    )
                    break

    return pairs


def split_pairs_leak_free(
    pairs: List[Sen2VenusPair],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    seed: int = 42,
    holdout_test_sites: list[str] | None = None,
) -> tuple[List[Sen2VenusPair], List[Sen2VenusPair], List[Sen2VenusPair], str]:
    """
    Reproducible split with ZERO data leakage across sites when >= 3 sites exist.
    If only 1–2 sites are present, falls back to deterministic patch-level split
    and explicitly records that warning in the returned split_strategy string.
    """
    sites = sorted({p.site for p in pairs})
    rng = np.random.default_rng(seed)

    if holdout_test_sites:
        holdout_set = {s.upper() for s in holdout_test_sites}
        test_pairs = [p for p in pairs if p.site.upper() in holdout_set]
        rem = [p for p in pairs if p.site.upper() not in holdout_set]
        if test_pairs and len(rem) >= 2:
            rem_idx = np.arange(len(rem))
            rng.shuffle(rem_idx)
            n_train = max(1, int(len(rem) * (train_ratio / (train_ratio + val_ratio))))
            train_pairs = [rem[i] for i in rem_idx[:n_train]]
            val_pairs = [rem[i] for i in rem_idx[n_train:]]
            return train_pairs, val_pairs, test_pairs, f"explicit-site-holdout ({sorted(holdout_set)})"

    if len(sites) >= 3:
        site_arr = np.array(sites)
        rng.shuffle(site_arr)
        n_s = len(site_arr)
        n_train_s = max(1, int(round(n_s * train_ratio)))
        n_val_s = max(1, int(round(n_s * val_ratio)))
        if n_train_s + n_val_s >= n_s:
            n_train_s = max(1, n_s - 2)
            n_val_s = 1
        train_sites = set(site_arr[:n_train_s])
        val_sites = set(site_arr[n_train_s : n_train_s + n_val_s])
        test_sites = set(site_arr[n_train_s + n_val_s :])
        return (
            [p for p in pairs if p.site in train_sites],
            [p for p in pairs if p.site in val_sites],
            [p for p in pairs if p.site in test_sites],
            f"site-level-leak-free (train={sorted(train_sites)}, val={sorted(val_sites)}, test={sorted(test_sites)})",
        )

    # Fallback when fewer than 3 sites exist
    idx = np.arange(len(pairs))
    rng.shuffle(idx)
    n = len(pairs)
    n_train = max(1, int(n * train_ratio)) if n >= 3 else max(1, n)
    n_val = max(1, int(n * val_ratio)) if n >= 3 else 0
    return (
        [pairs[i] for i in idx[:n_train]],
        [pairs[i] for i in idx[n_train : n_train + n_val]],
        [pairs[i] for i in idx[n_train + n_val :]],
        f"patch-level-fallback (WARNING: only {len(sites)} site(s) available — site-level isolation requires >= 3 sites)",
    )


def _normalize_array(arr: np.ndarray, reflectance_scale: float = 10000.0) -> np.ndarray:
    arr = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=reflectance_scale, neginf=0.0)
    if arr.max() > 2.0:
        arr = arr / reflectance_scale
    return np.clip(arr, 0.0, 1.0)


def load_pair_arrays(pair: Sen2VenusPair, reflectance_scale: float = 10000.0) -> tuple[np.ndarray, np.ndarray]:
    if pair.fmt == "pt":
        lr_t = torch.load(pair.lr_path, map_location="cpu", weights_only=True)
        hr_t = torch.load(pair.hr_path, map_location="cpu", weights_only=True)
        # Handle official SEN2VENuS stacked patch tensors (N, C, H, W) vs single (C, H, W)
        lr_np = lr_t.numpy() if isinstance(lr_t, torch.Tensor) else np.asarray(lr_t)
        hr_np = hr_t.numpy() if isinstance(hr_t, torch.Tensor) else np.asarray(hr_t)
        if lr_np.ndim == 4:
            lr_np = lr_np[0]
        if hr_np.ndim == 4:
            hr_np = hr_np[0]
    else:
        if rasterio is None:
            raise RuntimeError("Rasterio is required to load GeoTIFF SEN2VENuS pairs.")
        with rasterio.open(pair.lr_path) as src:
            lr_np = src.read()
        with rasterio.open(pair.hr_path) as src:
            hr_np = src.read()

    lr_np = _normalize_array(lr_np, reflectance_scale)
    hr_np = _normalize_array(hr_np, reflectance_scale)

    min_bands = min(lr_np.shape[0], hr_np.shape[0], 4)
    return lr_np[:min_bands], hr_np[:min_bands]


def verify_pair_integrity(pair: Sen2VenusPair) -> dict:
    """Verifies spatial alignment ratio, band count, and reflectance range."""
    lr, hr = load_pair_arrays(pair)
    c_lr, h_lr, w_lr = lr.shape
    c_hr, h_hr, w_hr = hr.shape
    valid_ratio = (h_hr == h_lr * pair.scale) and (w_hr == w_lr * pair.scale)
    return {
        "site": pair.site,
        "format": pair.fmt,
        "lrShape": [c_lr, h_lr, w_lr],
        "hrShape": [c_hr, h_hr, w_hr],
        "scaleMatches": bool(valid_ratio),
        "bandsMatch": bool(c_lr == c_hr),
        "valid": bool(valid_ratio and c_lr == c_hr and np.isfinite(lr).all() and np.isfinite(hr).all()),
    }


class Sen2VenusPairedDataset(Dataset):
    """Loads paired Sentinel-2 (LR) and VENuS 5 m (HR) patches with reproducible cropping."""

    def __init__(
        self,
        pairs: List[Sen2VenusPair],
        patch_size_lr: int = 64,
        scale: int = 2,
        reflectance_scale: float = 10000.0,
        augment: bool = False,
    ) -> None:
        self.pairs = pairs
        self.patch_size_lr = patch_size_lr
        self.scale = scale
        self.reflectance_scale = reflectance_scale
        self.augment = augment

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        pair = self.pairs[index]
        lr, hr = load_pair_arrays(pair, self.reflectance_scale)

        _, h_lr, w_lr = lr.shape
        ps = min(self.patch_size_lr, h_lr, w_lr)
        if h_lr > ps and w_lr > ps:
            if self.augment:
                top = int(np.random.randint(0, h_lr - ps))
                left = int(np.random.randint(0, w_lr - ps))
            else:
                top = (h_lr - ps) // 2
                left = (w_lr - ps) // 2
            lr = lr[:, top : top + ps, left : left + ps]
            hr = hr[
                :,
                top * self.scale : (top + ps) * self.scale,
                left * self.scale : (left + ps) * self.scale,
            ]

        if self.augment and np.random.rand() > 0.5:
            lr = np.flip(lr, axis=2).copy()
            hr = np.flip(hr, axis=2).copy()
        if self.augment and np.random.rand() > 0.5:
            lr = np.flip(lr, axis=1).copy()
            hr = np.flip(hr, axis=1).copy()

        return torch.from_numpy(lr), torch.from_numpy(hr)
