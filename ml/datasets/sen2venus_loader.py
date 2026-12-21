"""
Real SEN2VENuS paired dataset loader (Sentinel-2 10 m -> VENuS 5 m reference).
Official dataset: https://zenodo.org/records/6514159 (DOI: 10.5281/zenodo.6514159)

Supports BOTH official formats:
1. Official SEN2VENuS PyTorch tensor pairs inside extracted site folders:
     *_10m_b2b3b4b8.pt  <->  *_05m_b2b3b4b8.pt  (2x scale, 4 bands: B2/B3/B4/B8)
   (Also supports optional *_20m_b5b6b7b8a.pt <-> *_05m_b5b6b7b8a.pt at 4x scale.)
2. Co-registered GeoTIFF pairs:
     *_s2_*.tif / *_vs_*.tif  or  *_10m.tif / *_5m.tif

Key scientific guarantees:
- Official stacked .pt tensors of shape (N, C, H, W) are indexed per individual
  patch — never truncated to patch 0. Single-patch (C, H, W) tensors are also supported.
- Dataset length equals total individual patches across assigned files, not file count.
- Strict validation of tensor rank, patch count equality, channel equality, spatial
  scale ratio, and finite values. Corrupt or mismatched files raise ValueError.
- Site-level splitting happens BEFORE expanding files into individual patches.
  No site may appear in more than one split when site isolation is enforced.
- Lazy loading with a small bounded LRU file cache avoids loading full datasets into RAM.
- BigEarthNet-S2 is NOT a paired high-resolution SR dataset and must not be loaded here.
- SpaceNet imagery must NOT be mixed here without verified co-registration.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional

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


@dataclass(frozen=True)
class Sen2VenusPatchRef:
    pair: Sen2VenusPair
    patch_idx: int
    file_patch_count: int


def _infer_site(path: Path, root: Path) -> str:
    try:
        rel_parts = path.relative_to(root).parts
        # e.g. sites/ESTUAMAR/... -> ESTUAMAR
        if len(rel_parts) >= 2 and rel_parts[0] == "sites":
            return rel_parts[1]
        if len(rel_parts) >= 1:
            return rel_parts[0]
    except ValueError:
        pass
    return path.parent.name


def discover_sen2venus_pairs(root_dir: str, scale: int = 2) -> List[Sen2VenusPair]:
    """
    Discovers paired LR/HR files from official SEN2VENuS .pt archives
    or co-registered GeoTIFF pairs. Fails explicitly if an official LR/HR
    tensor file is missing its counterpart rather than silently discarding it.
    """
    if scale <= 0:
        raise ValueError(f"Scale must be a positive integer, got {scale}.")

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
        lr_files = sorted(base.rglob(f"*{lr_tag}.pt"))
        hr_files = sorted(base.rglob(f"*{hr_tag}.pt"))
        missing_hr: list[str] = []
        missing_lr: list[str] = []

        for lr_path in lr_files:
            hr_path = lr_path.with_name(lr_path.name.replace(lr_tag, hr_tag))
            if not hr_path.exists():
                missing_hr.append(str(lr_path))
                continue
            pairs.append(
                Sen2VenusPair(
                    lr_path=lr_path,
                    hr_path=hr_path,
                    site=_infer_site(lr_path, base),
                    fmt="pt",
                    scale=scale,
                )
            )

        for hr_path in hr_files:
            lr_path = hr_path.with_name(hr_path.name.replace(hr_tag, lr_tag))
            if not lr_path.exists():
                missing_lr.append(str(hr_path))

        if missing_hr or missing_lr:
            details = []
            if missing_hr:
                details.append(f"LR file(s) missing HR partner: {missing_hr}")
            if missing_lr:
                details.append(f"HR file(s) missing LR partner: {missing_lr}")
            raise ValueError("Unpaired SEN2VENuS tensor file(s) detected — " + "; ".join(details))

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

    return sorted(pairs, key=lambda p: (p.site, str(p.lr_path), str(p.hr_path)))


def _assert_disjoint_sites(
    train_pairs: List[Sen2VenusPair],
    val_pairs: List[Sen2VenusPair],
    test_pairs: List[Sen2VenusPair],
) -> None:
    train_sites = {p.site for p in train_pairs}
    val_sites = {p.site for p in val_pairs}
    test_sites = {p.site for p in test_pairs}
    if (train_sites & val_sites) or (train_sites & test_sites) or (val_sites & test_sites):
        raise AssertionError(
            f"Site leakage detected! train={sorted(train_sites)}, "
            f"val={sorted(val_sites)}, test={sorted(test_sites)}"
        )


def split_pairs_leak_free(
    pairs: List[Sen2VenusPair],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    seed: int = 42,
    holdout_test_sites: list[str] | None = None,
    require_site_isolation: bool = True,
) -> tuple[List[Sen2VenusPair], List[Sen2VenusPair], List[Sen2VenusPair], str]:
    """
    Reproducible site-level split performed BEFORE expanding files into individual patches.

    Guarantees:
    - For 4 sites with default settings and no explicit holdout: exactly 2 train, 1 val, 1 test site.
    - When `holdout_test_sites` is specified, every requested site must exist, and the
      remaining sites are split strictly at the SITE level (never by file or patch).
    - No site may appear in more than one split.
    - Raises ValueError clearly when fewer than 3 sites exist (unless require_site_isolation=False).
    """
    if not pairs:
        raise ValueError("Cannot split an empty list of SEN2VENuS pairs.")

    sites = sorted({p.site for p in pairs})
    site_lookup = {s.upper(): s for s in sites}
    rng = np.random.default_rng(seed)

    if holdout_test_sites:
        requested = [s.strip() for s in holdout_test_sites if s and s.strip()]
        missing = sorted({s for s in requested if s.upper() not in site_lookup})
        if missing:
            raise ValueError(
                f"Requested holdout test site(s) not found in dataset: {missing}. "
                f"Available sites: {sites}"
            )
        test_sites = {site_lookup[s.upper()] for s in requested}
        rem_sites = np.array([s for s in sites if s not in test_sites])
        if len(rem_sites) < 2:
            raise ValueError(
                f"Site-level holdout requires at least 2 remaining sites for train/val, "
                f"but only {len(rem_sites)} remain after holding out {sorted(test_sites)}."
            )
        rng.shuffle(rem_sites)
        denom = train_ratio + val_ratio
        if denom <= 0:
            raise ValueError(f"train_ratio + val_ratio must be positive, got {denom}.")
        n_val_s = int(round(len(rem_sites) * (val_ratio / denom)))
        n_val_s = max(1, min(n_val_s, len(rem_sites) - 1))
        n_train_s = len(rem_sites) - n_val_s
        train_sites = set(rem_sites[:n_train_s])
        val_sites = set(rem_sites[n_train_s:])
        train_pairs = [p for p in pairs if p.site in train_sites]
        val_pairs = [p for p in pairs if p.site in val_sites]
        test_pairs = [p for p in pairs if p.site in test_sites]
        _assert_disjoint_sites(train_pairs, val_pairs, test_pairs)
        return (
            train_pairs,
            val_pairs,
            test_pairs,
            (
                f"explicit-site-holdout-leak-free "
                f"(seed={seed}, train={sorted(train_sites)}, val={sorted(val_sites)}, test={sorted(test_sites)})"
            ),
        )

    if len(sites) >= 3:
        site_arr = np.array(sites)
        rng.shuffle(site_arr)
        n_s = len(site_arr)
        if n_s == 4:
            # Explicit 2 train / 1 val / 1 test geographical isolation for 4-site dataset
            n_train_s, n_val_s = 2, 1
        elif n_s == 3:
            n_train_s, n_val_s = 1, 1
        else:
            n_train_s = max(1, int(round(n_s * train_ratio)))
            n_val_s = max(1, int(round(n_s * val_ratio)))
            if n_train_s + n_val_s >= n_s:
                n_train_s = max(1, n_s - 2)
                n_val_s = 1
        train_sites = set(site_arr[:n_train_s])
        val_sites = set(site_arr[n_train_s : n_train_s + n_val_s])
        test_sites = set(site_arr[n_train_s + n_val_s :])
        train_pairs = [p for p in pairs if p.site in train_sites]
        val_pairs = [p for p in pairs if p.site in val_sites]
        test_pairs = [p for p in pairs if p.site in test_sites]
        _assert_disjoint_sites(train_pairs, val_pairs, test_pairs)
        return (
            train_pairs,
            val_pairs,
            test_pairs,
            (
                f"site-level-leak-free "
                f"(seed={seed}, train={sorted(train_sites)}, val={sorted(val_sites)}, test={sorted(test_sites)})"
            ),
        )

    if require_site_isolation:
        raise ValueError(
            f"Site-level geographical isolation requires at least 3 distinct sites, "
            f"but only {len(sites)} found: {sites}. Refusing to create a leaky split."
        )

    # Explicit opt-in fallback only when require_site_isolation=False
    idx = np.arange(len(pairs))
    rng.shuffle(idx)
    n = len(pairs)
    n_train = max(1, int(n * train_ratio)) if n >= 3 else max(1, n)
    n_val = max(1, int(n * val_ratio)) if n >= 3 else 0
    return (
        [pairs[i] for i in idx[:n_train]],
        [pairs[i] for i in idx[n_train : n_train + n_val]],
        [pairs[i] for i in idx[n_train + n_val :]],
        f"file-level-fallback (WARNING: only {len(sites)} site(s) available — site-level isolation disabled)",
    )


def _load_raw_array(path: Path, fmt: str) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"Missing dataset file: {path}")
    if fmt == "pt":
        obj = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(obj, torch.Tensor):
            if obj.is_floating_point() and not bool(torch.isfinite(obj).all().item()):
                raise ValueError(f"Non-finite values (NaN/Inf) detected in tensor file: {path}")
            arr = obj.detach().cpu().numpy()
        else:
            arr = np.asarray(obj)
    elif fmt == "tif":
        if rasterio is None:
            raise RuntimeError("Rasterio is required to load GeoTIFF SEN2VENuS pairs.")
        with rasterio.open(path) as src:
            arr = src.read()
    else:
        raise ValueError(f"Unsupported pair format '{fmt}' for file: {path}")
    return arr


def _validate_and_promote_4d(arr: np.ndarray, path: Path, label: str) -> np.ndarray:
    if arr.ndim == 3:
        arr = arr[np.newaxis, ...]
    elif arr.ndim != 4:
        raise ValueError(
            f"Invalid {label} tensor rank in {path}: expected 3D (C,H,W) or 4D (N,C,H,W), got shape {tuple(arr.shape)}."
        )
    if arr.shape[0] < 1 or arr.shape[1] < 1 or arr.shape[2] < 1 or arr.shape[3] < 1:
        raise ValueError(f"Empty {label} tensor dimension in {path}: shape {tuple(arr.shape)}.")
    arr_f = arr.astype(np.float32, copy=False)
    if not np.isfinite(arr_f).all():
        bad = int(np.size(arr_f) - np.count_nonzero(np.isfinite(arr_f)))
        raise ValueError(f"Non-finite values ({bad} NaN/Inf entries) detected in {label} file: {path}")
    return arr_f


def _validate_pair_geometry(
    lr_4d: np.ndarray,
    hr_4d: np.ndarray,
    pair: Sen2VenusPair,
    expected_channels: int | None = None,
) -> None:
    n_lr, c_lr, h_lr, w_lr = lr_4d.shape
    n_hr, c_hr, h_hr, w_hr = hr_4d.shape

    if n_lr != n_hr:
        raise ValueError(
            f"Patch count mismatch for site '{pair.site}': LR {pair.lr_path.name} has {n_lr} patch(es), "
            f"HR {pair.hr_path.name} has {n_hr} patch(es)."
        )
    if c_lr != c_hr:
        raise ValueError(
            f"Channel count mismatch for site '{pair.site}': LR {pair.lr_path.name} has {c_lr} band(s), "
            f"HR {pair.hr_path.name} has {c_hr} band(s)."
        )
    if expected_channels is not None and c_lr != expected_channels:
        raise ValueError(
            f"Unexpected channel count in {pair.lr_path.name}: expected {expected_channels} band(s), got {c_lr}."
        )
    if h_hr != h_lr * pair.scale or w_hr != w_lr * pair.scale:
        raise ValueError(
            f"Spatial scale mismatch for site '{pair.site}' (expected {pair.scale}x): "
            f"LR {pair.lr_path.name} is ({h_lr}, {w_lr}), HR {pair.hr_path.name} is ({h_hr}, {w_hr})."
        )


def _normalize_finite_array(arr: np.ndarray, reflectance_scale: float = 10000.0) -> np.ndarray:
    if reflectance_scale <= 0:
        raise ValueError(f"reflectance_scale must be positive, got {reflectance_scale}.")
    out = arr.astype(np.float32, copy=False)
    if not np.isfinite(out).all():
        raise ValueError("Cannot normalize array containing NaN or Inf values.")
    if out.max() > 2.0:
        out = out / reflectance_scale
    return np.clip(out, 0.0, 1.0)


def load_pair_stack(
    pair: Sen2VenusPair,
    reflectance_scale: float = 10000.0,
    expected_channels: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Loads and validates a full LR/HR pair as normalized float32 4D arrays (N, C, H, W).
    Single-patch 3D (C, H, W) files are promoted to (1, C, H, W).
    """
    lr_raw = _load_raw_array(pair.lr_path, pair.fmt)
    hr_raw = _load_raw_array(pair.hr_path, pair.fmt)

    lr_4d = _validate_and_promote_4d(lr_raw, pair.lr_path, "LR")
    hr_4d = _validate_and_promote_4d(hr_raw, pair.hr_path, "HR")
    _validate_pair_geometry(lr_4d, hr_4d, pair, expected_channels=expected_channels)

    lr_norm = _normalize_finite_array(lr_4d, reflectance_scale)
    hr_norm = _normalize_finite_array(hr_4d, reflectance_scale)
    return lr_norm, hr_norm


def load_pair_arrays(
    pair: Sen2VenusPair,
    reflectance_scale: float = 10000.0,
    patch_index: int = 0,
    expected_channels: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Loads a single validated (C, H, W) LR/HR patch pair at `patch_index`.
    Validates the full underlying file stack (dimensions, patch count, bands, scale, finiteness).
    """
    lr_stack, hr_stack = load_pair_stack(
        pair,
        reflectance_scale=reflectance_scale,
        expected_channels=expected_channels,
    )
    n_patches = lr_stack.shape[0]
    if patch_index < 0 or patch_index >= n_patches:
        raise IndexError(
            f"Patch index {patch_index} out of range for {pair.lr_path.name} (valid: 0..{n_patches - 1})."
        )
    return lr_stack[patch_index], hr_stack[patch_index]


class PairStackCache:
    """Bounded LRU cache storing lazily loaded normalized (N, C, H, W) pair stacks."""

    def __init__(
        self,
        max_cached_files: int = 4,
        reflectance_scale: float = 10000.0,
        expected_channels: int | None = None,
    ) -> None:
        if max_cached_files < 1:
            raise ValueError(f"max_cached_files must be >= 1, got {max_cached_files}.")
        self.max_cached_files = max_cached_files
        self.reflectance_scale = reflectance_scale
        self.expected_channels = expected_channels
        self._cache: OrderedDict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = OrderedDict()

    def get(self, pair: Sen2VenusPair) -> tuple[np.ndarray, np.ndarray]:
        key = (str(pair.lr_path), str(pair.hr_path))
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        stack = load_pair_stack(
            pair,
            reflectance_scale=self.reflectance_scale,
            expected_channels=self.expected_channels,
        )
        self._cache[key] = stack
        self._cache.move_to_end(key)
        while len(self._cache) > self.max_cached_files:
            self._cache.popitem(last=False)
        return stack

    def clear(self) -> None:
        self._cache.clear()


def _inspect_pair_tensors(
    pair: Sen2VenusPair,
    expected_channels: int | None = None,
) -> dict[str, Any]:
    """
    Validates a pair file strictly and frees tensors immediately after extracting metadata,
    keeping peak memory bounded to one pair file at a time.
    """
    lr_raw = _load_raw_array(pair.lr_path, pair.fmt)
    hr_raw = _load_raw_array(pair.hr_path, pair.fmt)
    lr_4d = _validate_and_promote_4d(lr_raw, pair.lr_path, "LR")
    hr_4d = _validate_and_promote_4d(hr_raw, pair.hr_path, "HR")
    _validate_pair_geometry(lr_4d, hr_4d, pair, expected_channels=expected_channels)

    n_patches, c_lr, h_lr, w_lr = lr_4d.shape
    _, c_hr, h_hr, w_hr = hr_4d.shape
    del lr_raw, hr_raw, lr_4d, hr_4d

    return {
        "site": pair.site,
        "format": pair.fmt,
        "lrFile": pair.lr_path.name,
        "hrFile": pair.hr_path.name,
        "lrPath": str(pair.lr_path),
        "hrPath": str(pair.hr_path),
        "numPatches": int(n_patches),
        "channels": int(c_lr),
        "lrFullShape": [int(n_patches), int(c_lr), int(h_lr), int(w_lr)],
        "hrFullShape": [int(n_patches), int(c_hr), int(h_hr), int(w_hr)],
        "lrShape": [int(c_lr), int(h_lr), int(w_lr)],
        "hrShape": [int(c_hr), int(h_hr), int(w_hr)],
        "patchCountsMatch": True,
        "scaleMatches": True,
        "bandsMatch": True,
        "finite": True,
        "valid": True,
    }


def verify_pair_integrity(pair: Sen2VenusPair, expected_channels: int | None = None) -> dict:
    """
    Verifies the FULL tensor stack (rank, patch counts, band counts, scale ratio,
    and finite values). Never truncates to patch 0.
    """
    try:
        return _inspect_pair_tensors(pair, expected_channels=expected_channels)
    except Exception as exc:
        return {
            "site": pair.site,
            "format": pair.fmt,
            "lrFile": pair.lr_path.name,
            "hrFile": pair.hr_path.name,
            "numPatches": None,
            "patchCountsMatch": False,
            "scaleMatches": False,
            "bandsMatch": False,
            "finite": False,
            "valid": False,
            "error": str(exc),
        }


def build_patch_index(
    pairs: List[Sen2VenusPair],
    scale: int | None = None,
    expected_channels: int | None = None,
) -> tuple[List[Sen2VenusPatchRef], dict[str, Any]]:
    """
    Validates every pair file in `pairs` (raising immediately on any corrupt or
    mismatched file) and expands them into individual Sen2VenusPatchRef items.
    Peak memory is bounded to one file pair at a time.
    """
    refs: List[Sen2VenusPatchRef] = []
    file_entries: list[dict[str, Any]] = []
    site_patch_counts: dict[str, int] = {}
    detected_channels: int | None = expected_channels

    ordered_pairs = sorted(pairs, key=lambda p: (p.site, str(p.lr_path), str(p.hr_path)))
    for pair in ordered_pairs:
        if scale is not None and pair.scale != scale:
            raise ValueError(
                f"Pair scale mismatch for {pair.lr_path.name}: expected {scale}x, got {pair.scale}x."
            )
        meta = _inspect_pair_tensors(pair, expected_channels=detected_channels)
        if detected_channels is None:
            detected_channels = int(meta["channels"])

        n_patches = int(meta["numPatches"])
        for patch_idx in range(n_patches):
            refs.append(Sen2VenusPatchRef(pair=pair, patch_idx=patch_idx, file_patch_count=n_patches))

        site_patch_counts[pair.site] = site_patch_counts.get(pair.site, 0) + n_patches
        file_entries.append(
            {
                "site": pair.site,
                "lrFile": meta["lrFile"],
                "hrFile": meta["hrFile"],
                "patchCount": n_patches,
                "lrShape": meta["lrShape"],
                "hrShape": meta["hrShape"],
            }
        )

    summary = {
        "fileCount": len(ordered_pairs),
        "patchCount": len(refs),
        "channels": detected_channels,
        "sites": sorted(site_patch_counts.keys()),
        "sitePatchCounts": dict(sorted(site_patch_counts.items())),
        "files": file_entries,
    }
    return refs, summary


class Sen2VenusPairedDataset(Dataset):
    """
    Loads individual paired Sentinel-2 (LR) and VENuS 5 m (HR) patches from
    stacked 4D (N, C, H, W) or single-patch 3D (C, H, W) files with matched
    cropping, optional flips, lazy file loading, and bounded LRU caching.
    """

    def __init__(
        self,
        pairs: List[Sen2VenusPair],
        patch_size_lr: int = 64,
        scale: int = 2,
        reflectance_scale: float = 10000.0,
        augment: bool = False,
        max_cached_files: int = 4,
        expected_channels: int | None = None,
        patch_refs: Optional[List[Sen2VenusPatchRef]] = None,
    ) -> None:
        if patch_size_lr <= 0:
            raise ValueError(f"patch_size_lr must be positive, got {patch_size_lr}.")
        if scale <= 0:
            raise ValueError(f"scale must be positive, got {scale}.")

        self.pairs = list(pairs)
        self.patch_size_lr = patch_size_lr
        self.scale = scale
        self.reflectance_scale = reflectance_scale
        self.augment = augment
        self.expected_channels = expected_channels

        if patch_refs is not None:
            for ref in patch_refs:
                if ref.pair.scale != scale:
                    raise ValueError(
                        f"Patch ref scale mismatch for {ref.pair.lr_path.name}: "
                        f"expected {scale}x, got {ref.pair.scale}x."
                    )
            self.patch_refs = list(patch_refs)
            self.index_summary: dict[str, Any] | None = None
        else:
            self.patch_refs, self.index_summary = build_patch_index(
                self.pairs,
                scale=scale,
                expected_channels=expected_channels,
            )
            if self.expected_channels is None and self.index_summary["channels"] is not None:
                self.expected_channels = int(self.index_summary["channels"])

        self._cache = PairStackCache(
            max_cached_files=max_cached_files,
            reflectance_scale=reflectance_scale,
            expected_channels=self.expected_channels,
        )

    def __len__(self) -> int:
        return len(self.patch_refs)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        if index < 0 or index >= len(self.patch_refs):
            raise IndexError(f"Dataset index {index} out of range (len={len(self.patch_refs)}).")
        ref = self.patch_refs[index]
        lr_stack, hr_stack = self._cache.get(ref.pair)
        if ref.patch_idx >= lr_stack.shape[0]:
            raise IndexError(
                f"Patch index {ref.patch_idx} out of range for {ref.pair.lr_path.name} "
                f"(actual patches: {lr_stack.shape[0]})."
            )

        lr = lr_stack[ref.patch_idx]
        hr = hr_stack[ref.patch_idx]

        _, h_lr, w_lr = lr.shape
        ps_h = min(self.patch_size_lr, h_lr)
        ps_w = min(self.patch_size_lr, w_lr)
        if h_lr > ps_h or w_lr > ps_w:
            if self.augment:
                top = int(np.random.randint(0, h_lr - ps_h + 1)) if h_lr > ps_h else 0
                left = int(np.random.randint(0, w_lr - ps_w + 1)) if w_lr > ps_w else 0
            else:
                top = (h_lr - ps_h) // 2
                left = (w_lr - ps_w) // 2
            lr = lr[:, top : top + ps_h, left : left + ps_w]
            hr = hr[
                :,
                top * self.scale : (top + ps_h) * self.scale,
                left * self.scale : (left + ps_w) * self.scale,
            ]

        if self.augment and np.random.rand() > 0.5:
            lr = np.flip(lr, axis=2)
            hr = np.flip(hr, axis=2)
        if self.augment and np.random.rand() > 0.5:
            lr = np.flip(lr, axis=1)
            hr = np.flip(hr, axis=1)

        lr_out = np.ascontiguousarray(lr, dtype=np.float32)
        hr_out = np.ascontiguousarray(hr, dtype=np.float32)
        return torch.from_numpy(lr_out), torch.from_numpy(hr_out)
