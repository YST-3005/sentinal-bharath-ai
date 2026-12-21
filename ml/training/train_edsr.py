"""
Real PyTorch training loop for the Sentinel Bharat AI EDSR baseline.
Features:
- Supports official SEN2VENuS .pt pairs AND co-registered GeoTIFF pairs
- Leak-free site-level train/val/test split saved to split_manifest.json
- Mixed precision (AMP) when CUDA GPU is available
- Non-destructive checkpoint safety (requires --overwrite or --resume)
- Hardware telemetry logging and automatic held-out test evaluation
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
    discover_sen2venus_pairs,
    split_pairs_leak_free,
    verify_pair_integrity,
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
    info = {
        "device": str(device),
        "pytorchVersion": torch.__version__,
        "cudaAvailable": bool(torch.cuda.is_available()),
        "gpuName": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "cudaVersion": torch.version.cuda if torch.cuda.is_available() else None,
    }
    return info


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
    ckpt_path = ckpt_dir / f"edsr_x{scale}_s2_baseline.pt"
    meta_path = ckpt_dir / f"edsr_x{scale}_s2_baseline.meta.json"
    if ckpt_path.exists() and not resume_from and not overwrite:
        raise FileExistsError(
            f"Checkpoint already exists at {ckpt_path}. Pass --resume or --overwrite to avoid clobbering trained weights."
        )

    pairs = discover_sen2venus_pairs(dataset_path, scale=scale)
    if not pairs:
        raise FileNotFoundError(
            f"No valid SEN2VENuS paired samples found under '{dataset_path}'. "
            "Run `python -m ml.datasets.download_sen2venus` first."
        )

    # Quick integrity check on first sample
    first_check = verify_pair_integrity(pairs[0])
    log(f"First pair integrity check: {json.dumps(first_check)}")
    if not first_check["valid"]:
        raise ValueError(f"Dataset integrity check failed on {pairs[0].lr_path}: {first_check}")

    train_pairs, val_pairs, test_pairs, split_strategy = split_pairs_leak_free(
        pairs, seed=seed, holdout_test_sites=holdout_test_sites
    )
    log(f"Split strategy: {split_strategy}")
    log(f"Counts -> train: {len(train_pairs)}, val: {len(val_pairs)}, test: {len(test_pairs)}")

    # Persist reproducible split manifest
    split_manifest = {
        "seed": seed,
        "strategy": split_strategy,
        "trainCount": len(train_pairs),
        "valCount": len(val_pairs),
        "testCount": len(test_pairs),
        "trainSites": sorted({p.site for p in train_pairs}),
        "valSites": sorted({p.site for p in val_pairs}),
        "testSites": sorted({p.site for p in test_pairs}),
    }
    (ckpt_dir / "split_manifest.json").write_text(json.dumps(split_manifest, indent=2), encoding="utf-8")

    train_ds = Sen2VenusPairedDataset(train_pairs, patch_size_lr=patch_size_lr, scale=scale, augment=True)
    val_ds = Sen2VenusPairedDataset(val_pairs, patch_size_lr=patch_size_lr, scale=scale, augment=False) if val_pairs else None

    train_loader = DataLoader(train_ds, batch_size=min(batch_size, len(train_ds)), shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0) if val_ds else None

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
    if resume_from and Path(resume_from).exists():
        ckpt = torch.load(resume_from, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        log(f"Resumed training from {resume_from} at epoch {start_epoch}")

    history: list[dict] = []
    best_val_loss = float("inf")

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
        if val_loader and (epoch % val_frequency == 0 or epoch == epochs):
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
        entry = {
            "epoch": epoch,
            "trainLoss": round(train_loss, 6),
            "valLoss": round(val_loss, 6) if val_loss is not None else None,
            "psnrDb": round(val_psnr, 3) if val_psnr is not None else None,
            "ssim": round(val_ssim, 4) if val_ssim is not None else None,
            "elapsedSeconds": elapsed,
        }
        history.append(entry)
        log(
            f"Epoch {epoch}/{epochs} ({elapsed}s) | train L1: {train_loss:.6f}"
            + (f" | val L1: {val_loss:.6f} | PSNR: {val_psnr:.2f} dB" if val_loss is not None and val_psnr is not None else "")
        )
        if on_epoch:
            on_epoch(entry)

        save_best = val_loss is None or val_loss <= best_val_loss
        if val_loss is not None and val_loss < best_val_loss:
            best_val_loss = val_loss

        if save_best or epoch == epochs:
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "meta": model.get_architecture_meta(),
                    "val_loss": val_loss,
                    "val_psnr": val_psnr,
                    "val_ssim": val_ssim,
                    "hardware": hw,
                    "split": split_manifest,
                },
                ckpt_path,
            )
            meta_payload = {
                "filename": ckpt_path.name,
                "path": str(ckpt_path),
                "architecture": "EDSR-baseline",
                "scale": scale,
                "dataset": "SEN2VENuS (Zenodo 6514159)",
                "epochsTrained": epoch,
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
                    on_checkpoint(ckpt_path, meta_path)
                except Exception as exc:
                    log(f"Warning: checkpoint sync callback failed: {exc}")

    # Evaluate best saved checkpoint on held-out test split when available
    eval_report = None
    if test_pairs and ckpt_path.exists():
        log(f"Running held-out test evaluation on {len(test_pairs)} pair(s)...")
        eval_report = evaluate_checkpoint_on_pairs(
            checkpoint_path=str(ckpt_path),
            test_pairs=test_pairs,
            output_dir=str(ckpt_dir / "evaluation"),
            device_pref=device_pref,
        )
        log(f"Test Evaluation Report: {json.dumps(eval_report['edsr'])}")

    report = {
        "hardware": hw,
        "split": split_manifest,
        "checkpoint_path": str(ckpt_path),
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
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--holdout-sites", nargs="*", default=None, help="Explicit site names held out for test")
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
        device_pref=args.device,
        holdout_test_sites=args.holdout_sites,
        resume_from=args.resume,
        overwrite=args.overwrite,
        on_log=print,
    )
