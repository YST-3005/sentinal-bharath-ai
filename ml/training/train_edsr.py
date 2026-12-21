"""
Real PyTorch training loop for the Sentinel Bharat AI EDSR baseline.

Features:
- Supports official SEN2VENuS stacked .pt tensor pairs (N, C, H, W), single-patch
  3D tensors (C, H, W), and co-registered GeoTIFF pairs.
- Expands every assigned site file into individual patches AFTER splitting by site.
- Leak-free site-level train/val/test split saved with exact sites, filenames,
  patch counts, seed, and strategy in split_manifest.json.
- Mixed precision (AMP) when CUDA GPU is available.
- Separate best checkpoint (strictly lowest validation loss) and latest checkpoint
  (for resume). Never overwrites the best checkpoint with a worse final epoch.
- Restores the best checkpoint from disk before final held-out test evaluation.
- Test data is never used for training or model selection.
"""

from __future__ import annotations

import json
import random
import threading
import time
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ml.datasets.sen2venus_loader import (
    Sen2VenusPairedDataset,
    build_patch_index,
    discover_sen2venus_pairs,
    split_pairs_leak_free,
)
from ml.evaluation.evaluate_edsr import evaluate_checkpoint_on_pairs
from ml.evaluation.metrics import compute_psnr, compute_ssim
from ml.models.edsr import EDSR


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(requested: str) -> torch.device:
    if requested == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if requested == "auto" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _hardware_info(device: torch.device) -> dict:
    return {
        "device": str(device),
        "pytorchVersion": torch.__version__,
        "cudaAvailable": bool(torch.cuda.is_available()),
        "gpuName": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "cudaVersion": torch.version.cuda if torch.cuda.is_available() else None,
    }


def _assert_no_site_overlap(train_sites: list[str], val_sites: list[str], test_sites: list[str]) -> None:
    ts, vs, es = set(train_sites), set(val_sites), set(test_sites)
    if (ts & vs) or (ts & es) or (vs & es):
        raise ValueError(
            f"Geographical leakage detected across splits: train={train_sites}, val={val_sites}, test={test_sites}"
        )


def run_edsr_training(
    dataset_path: str,
    checkpoint_dir: str,
    epochs: int = 20,
    batch_size: int = 8,
    learning_rate: float = 1e-4,
    optimizer_name: str = "Adam",
    scale: int = 2,
    val_frequency: int = 1,
    device_pref: str = "auto",
    seed: int = 42,
    patch_size_lr: int = 64,
    holdout_test_sites: Optional[list[str]] = None,
    resume_from: Optional[str] = None,
    overwrite: bool = False,
    max_cached_files: int = 4,
    max_eval_samples: Optional[int] = None,
    stop_event: Optional[threading.Event] = None,
    on_epoch: Optional[Callable[[dict], None]] = None,
    on_log: Optional[Callable[[str], None]] = None,
    on_checkpoint: Optional[Callable[[Path, Path], None]] = None,
) -> dict:
    def log(msg: str) -> None:
        if on_log:
            on_log(msg)

    set_seed(seed)
    device = resolve_device(device_pref)
    hw = _hardware_info(device)
    log(f"Hardware: {json.dumps(hw)}")

    ckpt_dir = Path(checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = ckpt_dir / f"edsr_x{scale}_s2_baseline.pt"
    latest_ckpt_path = ckpt_dir / f"edsr_x{scale}_s2_baseline.latest.pt"
    meta_path = ckpt_dir / f"edsr_x{scale}_s2_baseline.meta.json"
    if best_ckpt_path.exists() and not resume_from and not overwrite:
        raise FileExistsError(
            f"Best checkpoint already exists at {best_ckpt_path}. "
            "Pass --resume or --overwrite to avoid clobbering trained weights."
        )

    pairs = discover_sen2venus_pairs(dataset_path, scale=scale)
    if not pairs:
        raise FileNotFoundError(
            f"No valid SEN2VENuS paired files found under '{dataset_path}'. "
            "Run `python -m ml.datasets.download_sen2venus` first."
        )

    # Step 1: Split strictly by SITE BEFORE expanding files into individual patches
    train_pairs, val_pairs, test_pairs, split_strategy = split_pairs_leak_free(
        pairs,
        seed=seed,
        holdout_test_sites=holdout_test_sites,
        require_site_isolation=True,
    )

    # Step 2: Validate every file and build individual-patch indexes for each split
    train_refs, train_summary = build_patch_index(train_pairs, scale=scale)
    expected_channels = int(train_summary["channels"])
    val_refs, val_summary = build_patch_index(
        val_pairs, scale=scale, expected_channels=expected_channels
    )
    test_refs, test_summary = build_patch_index(
        test_pairs, scale=scale, expected_channels=expected_channels
    )

    _assert_no_site_overlap(train_summary["sites"], val_summary["sites"], test_summary["sites"])

    combined_site_patches: dict[str, int] = {}
    for d in (train_summary["sitePatchCounts"], val_summary["sitePatchCounts"], test_summary["sitePatchCounts"]):
        for site, count in d.items():
            combined_site_patches[site] = combined_site_patches.get(site, 0) + count

    split_manifest = {
        "seed": seed,
        "strategy": split_strategy,
        "trainSites": train_summary["sites"],
        "valSites": val_summary["sites"],
        "testSites": test_summary["sites"],
        # File counts (trainCount/valCount/testCount preserved for backward compatibility)
        "trainCount": train_summary["fileCount"],
        "valCount": val_summary["fileCount"],
        "testCount": test_summary["fileCount"],
        "trainFileCount": train_summary["fileCount"],
        "valFileCount": val_summary["fileCount"],
        "testFileCount": test_summary["fileCount"],
        "totalFileCount": train_summary["fileCount"] + val_summary["fileCount"] + test_summary["fileCount"],
        # Individual patch counts
        "trainPatchCount": train_summary["patchCount"],
        "valPatchCount": val_summary["patchCount"],
        "testPatchCount": test_summary["patchCount"],
        "totalPatchCount": train_summary["patchCount"] + val_summary["patchCount"] + test_summary["patchCount"],
        "sitePatchCounts": dict(sorted(combined_site_patches.items())),
        "trainFiles": train_summary["files"],
        "valFiles": val_summary["files"],
        "testFiles": test_summary["files"],
    }
    (ckpt_dir / "split_manifest.json").write_text(json.dumps(split_manifest, indent=2), encoding="utf-8")

    log(f"Split strategy: {split_strategy}")
    log(
        f"Files   -> train: {train_summary['fileCount']}, val: {val_summary['fileCount']}, test: {test_summary['fileCount']}"
    )
    log(
        f"Patches -> train: {train_summary['patchCount']}, val: {val_summary['patchCount']}, test: {test_summary['patchCount']}"
    )

    train_ds = Sen2VenusPairedDataset(
        train_pairs,
        patch_size_lr=patch_size_lr,
        scale=scale,
        augment=True,
        max_cached_files=max_cached_files,
        expected_channels=expected_channels,
        patch_refs=train_refs,
    )
    val_ds = (
        Sen2VenusPairedDataset(
            val_pairs,
            patch_size_lr=patch_size_lr,
            scale=scale,
            augment=False,
            max_cached_files=max_cached_files,
            expected_channels=expected_channels,
            patch_refs=val_refs,
        )
        if val_refs
        else None
    )

    if len(train_ds) == 0:
        raise ValueError("Training dataset contains 0 individual patches.")
    if val_ds is None or len(val_ds) == 0:
        raise ValueError("Validation dataset contains 0 individual patches; cannot select best checkpoint.")

    gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=min(batch_size, len(train_ds)),
        shuffle=True,
        num_workers=0,
        generator=gen,
    )
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0)

    sample_lr, sample_hr = train_ds[0]
    in_channels = int(sample_lr.shape[0])
    out_channels = int(sample_hr.shape[0])

    model = EDSR(in_channels=in_channels, out_channels=out_channels, scale=scale).to(device)
    criterion = nn.L1Loss()
    optimizer = (
        torch.optim.AdamW(model.parameters(), lr=learning_rate)
        if optimizer_name.lower() == "adamw"
        else torch.optim.Adam(model.parameters(), lr=learning_rate)
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    use_amp = device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    start_epoch = 1
    history: list[dict] = []
    best_val_loss = float("inf")
    best_epoch: Optional[int] = None

    if resume_from:
        resume_path = Path(resume_from)
        if not resume_path.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_from}")
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if "scaler_state_dict" in ckpt and use_amp:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        if ckpt.get("best_val_loss") is not None:
            best_val_loss = float(ckpt["best_val_loss"])
        elif ckpt.get("val_loss") is not None:
            best_val_loss = float(ckpt["val_loss"])
        if ckpt.get("best_epoch") is not None:
            best_epoch = int(ckpt["best_epoch"])
        elif best_val_loss < float("inf") and ckpt.get("epoch") is not None:
            best_epoch = int(ckpt["epoch"])
        if isinstance(ckpt.get("history"), list):
            history = list(ckpt["history"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        log(
            f"Resumed training from {resume_from} at epoch {start_epoch} "
            f"(prior best_val_loss={best_val_loss:.6f} at epoch {best_epoch})"
        )

    def _build_checkpoint_payload(epoch_num: int, val_loss_v, val_psnr_v, val_ssim_v) -> dict:
        return {
            "epoch": epoch_num,
            "best_epoch": best_epoch,
            "best_val_loss": None if best_val_loss == float("inf") else best_val_loss,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict() if use_amp else None,
            "meta": model.get_architecture_meta(),
            "val_loss": val_loss_v,
            "val_psnr": val_psnr_v,
            "val_ssim": val_ssim_v,
            "history": history,
            "hardware": hw,
            "split": split_manifest,
        }

    for epoch in range(start_epoch, epochs + 1):
        if stop_event and stop_event.is_set():
            log(f"Stop requested before epoch {epoch}.")
            break

        t0 = time.time()
        model.train()
        running_loss = 0.0
        steps = 0

        for lr_batch, hr_batch in train_loader:
            if stop_event and stop_event.is_set():
                break
            lr_batch = lr_batch.to(device)
            hr_batch = hr_batch.to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                pred = model(lr_batch)
                loss = criterion(pred, hr_batch)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += float(loss.item())
            steps += 1

        scheduler.step()
        train_loss = running_loss / max(1, steps)

        val_loss = None
        val_psnr = None
        val_ssim = None
        if epoch % val_frequency == 0 or epoch == epochs:
            model.eval()
            v_losses, v_psnrs, v_ssims = [], [], []
            with torch.no_grad():
                for lr_v, hr_v in val_loader:
                    lr_v = lr_v.to(device)
                    hr_v = hr_v.to(device)
                    pred_v = torch.clamp(model(lr_v), 0.0, 1.0)
                    v_losses.append(float(criterion(pred_v, hr_v).item()))
                    p_np = pred_v.squeeze(0).cpu().numpy()
                    r_np = hr_v.squeeze(0).cpu().numpy()
                    v_psnrs.append(compute_psnr(p_np, r_np))
                    s = compute_ssim(p_np, r_np)
                    if s is not None:
                        v_ssims.append(s)
            val_loss = float(np.mean(v_losses)) if v_losses else None
            val_psnr = float(np.mean(v_psnrs)) if v_psnrs else None
            val_ssim = float(np.mean(v_ssims)) if v_ssims else None

        elapsed = round(time.time() - t0, 3)
        is_new_best = val_loss is not None and val_loss < best_val_loss
        if is_new_best and val_loss is not None:
            best_val_loss = val_loss
            best_epoch = epoch

        entry = {
            "epoch": epoch,
            "trainLoss": round(train_loss, 6),
            "valLoss": round(val_loss, 6) if val_loss is not None else None,
            "psnrDb": round(val_psnr, 3) if val_psnr is not None else None,
            "ssim": round(val_ssim, 4) if val_ssim is not None else None,
            "isBest": bool(is_new_best),
            "elapsedSeconds": elapsed,
        }
        history.append(entry)
        log(
            f"Epoch {epoch}/{epochs} ({elapsed}s) | train L1: {train_loss:.6f}"
            + (
                f" | val L1: {val_loss:.6f} | PSNR: {val_psnr:.2f} dB"
                + (" [NEW BEST]" if is_new_best else "")
                if val_loss is not None and val_psnr is not None
                else ""
            )
        )
        if on_epoch:
            on_epoch(entry)

        payload = _build_checkpoint_payload(epoch, val_loss, val_psnr, val_ssim)

        # Always save latest checkpoint separately so resume never overwrites best weights
        torch.save(payload, latest_ckpt_path)

        # ONLY save best checkpoint when validation loss strictly improves
        if is_new_best:
            torch.save(payload, best_ckpt_path)
            meta_payload = {
                "filename": best_ckpt_path.name,
                "path": str(best_ckpt_path),
                "latestCheckpointPath": str(latest_ckpt_path),
                "architecture": "EDSR-baseline",
                "scale": scale,
                "dataset": "SEN2VENuS (Zenodo 6514159)",
                "bestEpoch": best_epoch,
                "epochsTrained": epoch,
                "latestEpoch": epoch,
                "bestValLoss": round(best_val_loss, 6),
                "valLoss": val_loss,
                "valPsnr": val_psnr,
                "valSsim": val_ssim,
                "inChannels": in_channels,
                "outChannels": out_channels,
                "seed": seed,
                "hardware": hw,
                "split": split_manifest,
            }
            meta_path.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")
            if on_checkpoint:
                try:
                    on_checkpoint(best_ckpt_path, meta_path)
                except Exception as exc:
                    log(f"Warning: checkpoint sync callback failed: {exc}")

    if not best_ckpt_path.exists():
        raise RuntimeError("Training completed without saving a validation-selected best checkpoint.")

    # Restore BEST checkpoint from disk for held-out test evaluation (never final epoch in memory)
    log(
        f"Restoring best checkpoint ({best_ckpt_path.name}, epoch={best_epoch}, "
        f"best_val_loss={best_val_loss:.6f}) for held-out test evaluation on {len(test_refs)} patch(es)..."
    )
    eval_report = evaluate_checkpoint_on_pairs(
        checkpoint_path=str(best_ckpt_path),
        test_pairs=test_pairs,
        output_dir=str(ckpt_dir / "evaluation"),
        device_pref=device_pref,
        max_samples=max_eval_samples,
        test_patch_refs=test_refs,
        max_cached_files=max_cached_files,
    )
    log(
        f"Test Evaluation Report (samples={eval_report['samplesEvaluated']}/{eval_report['totalTestPatches']}): "
        f"{json.dumps(eval_report['edsr'])}"
    )

    report = {
        "hardware": hw,
        "split": split_manifest,
        "checkpoint_path": str(best_ckpt_path),
        "best_checkpoint_path": str(best_ckpt_path),
        "latest_checkpoint_path": str(latest_ckpt_path),
        "best_epoch": best_epoch,
        "best_val_loss": None if best_val_loss == float("inf") else round(best_val_loss, 6),
        "epochs_completed": len(history),
        "history": history,
        "testEvaluation": eval_report,
    }
    (ckpt_dir / "training_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train EDSR baseline on official SEN2VENuS pairs.")
    parser.add_argument("--dataset", required=True, help="Path to SEN2VENuS directory")
    parser.add_argument("--checkpoints", default="./data/models", help="Persistent checkpoint directory")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--scale", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patch-size-lr", type=int, default=64)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--holdout-sites", nargs="*", default=None, help="Explicit site names held out for test")
    parser.add_argument("--max-eval-samples", type=int, default=None, help="Optional cap on evaluated test patches")
    parser.add_argument("--resume", default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    run_edsr_training(
        dataset_path=args.dataset,
        checkpoint_dir=args.checkpoints,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        scale=args.scale,
        seed=args.seed,
        patch_size_lr=args.patch_size_lr,
        device_pref=args.device,
        holdout_test_sites=args.holdout_sites,
        max_eval_samples=args.max_eval_samples,
        resume_from=args.resume,
        overwrite=args.overwrite,
        on_log=print,
    )
