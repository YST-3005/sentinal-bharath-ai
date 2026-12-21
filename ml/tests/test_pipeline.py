"""
Software verification tests for Sentinel Bharat AI ML pipeline modules.
Uses small synthetic temporary tensors strictly for verifying indexing,
alignment, site-level isolation, checkpoint selection, evaluation limits,
optimizer updates, and metric math — never real satellite data or training results.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import torch

from ml.datasets.sen2venus_loader import (
    Sen2VenusPair,
    Sen2VenusPairedDataset,
    build_patch_index,
    discover_sen2venus_pairs,
    load_pair_arrays,
    split_pairs_leak_free,
    verify_pair_integrity,
)
from ml.evaluation.evaluate_edsr import evaluate_checkpoint_on_pairs
from ml.evaluation.metrics import (
    compute_ergas,
    compute_psnr,
    compute_residual_trust_map,
    compute_sam_degrees,
)
from ml.models.edsr import EDSR
from ml.training import train_edsr


def _write_pt_pair(
    site_dir: Path,
    stem: str,
    lr_tensor: torch.Tensor,
    hr_tensor: torch.Tensor,
    site: str,
    scale: int = 2,
) -> Sen2VenusPair:
    site_dir.mkdir(parents=True, exist_ok=True)
    lr_path = site_dir / f"{stem}_10m_b2b3b4b8.pt"
    hr_path = site_dir / f"{stem}_05m_b2b3b4b8.pt"
    torch.save(lr_tensor, lr_path)
    torch.save(hr_tensor, hr_path)
    return Sen2VenusPair(lr_path=lr_path, hr_path=hr_path, site=site, fmt="pt", scale=scale)


def _make_distinct_pair(site_dir: Path, stem: str, n: int, site: str, offset: float) -> Sen2VenusPair:
    # Encode patch index clearly into pixel values so index matching & crop alignment are verifiable
    lr = torch.zeros((n, 4, 16, 16), dtype=torch.float32)
    hr = torch.zeros((n, 4, 32, 32), dtype=torch.float32)
    for i in range(n):
        base = offset + i * 0.05
        # Spatial ramp inside each patch verifies crop alignment
        ys = torch.linspace(0.0, 0.2, 16).view(1, 16, 1).expand(4, 16, 16)
        xs = torch.linspace(0.0, 0.2, 16).view(1, 1, 16).expand(4, 16, 16)
        lr[i] = base + ys + xs

        ys_h = torch.linspace(0.0, 0.2, 32).view(1, 32, 1).expand(4, 32, 32)
        xs_h = torch.linspace(0.0, 0.2, 32).view(1, 1, 32).expand(4, 32, 32)
        hr[i] = base + ys_h + xs_h
    return _write_pt_pair(site_dir, stem, lr, hr, site=site, scale=2)


def test_edsr_forward_and_step() -> None:
    model = EDSR(in_channels=4, out_channels=4, n_resblocks=2, n_feats=16, scale=2)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = torch.nn.L1Loss()

    lr_fixture = torch.rand(1, 4, 16, 16)
    hr_fixture = torch.rand(1, 4, 32, 32)

    pred_before = model(lr_fixture)
    assert pred_before.shape == (1, 4, 32, 32)
    loss_before = loss_fn(pred_before, hr_fixture)
    opt.zero_grad()
    loss_before.backward()
    opt.step()

    pred_after = model(lr_fixture)
    loss_after = loss_fn(pred_after, hr_fixture)
    assert float(loss_after.item()) != float(loss_before.item())


def test_metrics_math_and_residual_diagnostic_label() -> None:
    ref = np.full((4, 16, 16), 0.5, dtype=np.float32)
    pred = np.full((4, 16, 16), 0.52, dtype=np.float32)
    assert compute_psnr(pred, ref) > 30.0
    assert compute_sam_degrees(pred, ref) < 1.0
    assert compute_ergas(pred, ref, scale=2) > 0.0

    diag = compute_residual_trust_map(pred, ref)
    assert diag["isCalibratedUncertainty"] is False
    assert "uncalibrated" in diag["method"].lower()
    assert diag["lowResidualPct"] == 100.0


def test_single_patch_3d_tensor(tmp_path: Path) -> None:
    lr = torch.full((4, 16, 16), 0.25, dtype=torch.float32)
    hr = torch.full((4, 32, 32), 0.50, dtype=torch.float32)
    pair = _write_pt_pair(tmp_path / "sites" / "ESTUAMAR", "p0", lr, hr, site="ESTUAMAR")

    ds = Sen2VenusPairedDataset([pair], patch_size_lr=16, scale=2, augment=False)
    assert len(ds) == 1
    out_lr, out_hr = ds[0]
    assert out_lr.shape == (4, 16, 16)
    assert out_hr.shape == (4, 32, 32)
    assert torch.allclose(out_lr, lr)
    assert torch.allclose(out_hr, hr)


def test_stacked_4d_tensor_index_matching_and_length(tmp_path: Path) -> None:
    p1 = _make_distinct_pair(tmp_path / "sites" / "ESTUAMAR", "a", n=3, site="ESTUAMAR", offset=0.10)
    p2 = _make_distinct_pair(tmp_path / "sites" / "FGMANAUS", "b", n=5, site="FGMANAUS", offset=0.20)

    ds = Sen2VenusPairedDataset([p1, p2], patch_size_lr=16, scale=2, augment=False)
    assert len(ds) == 8

    for idx in range(len(ds)):
        out_lr, out_hr = ds[idx]
        ref = ds.patch_refs[idx]
        direct_lr, direct_hr = load_pair_arrays(ref.pair, patch_index=ref.patch_idx)
        assert np.allclose(out_lr.numpy(), direct_lr)
        assert np.allclose(out_hr.numpy(), direct_hr)
        assert abs(float(out_lr.mean()) - float(out_hr.mean())) < 1e-3


def test_crop_alignment_between_lr_and_hr(tmp_path: Path) -> None:
    # Distinct marker block at LR (y=4:8, x=6:10) and matched HR (y=8:16, x=12:20)
    lr = torch.zeros((2, 4, 16, 16), dtype=torch.float32)
    hr = torch.zeros((2, 4, 32, 32), dtype=torch.float32)
    lr[:, :, 4:8, 6:10] = 0.8
    hr[:, :, 8:16, 12:20] = 0.8
    pair = _write_pt_pair(tmp_path / "sites" / "SO2", "crop", lr, hr, site="SO2")

    # Deterministic center crop: patch_size_lr=8 -> top=4, left=4
    ds_val = Sen2VenusPairedDataset([pair], patch_size_lr=8, scale=2, augment=False)
    c_lr, c_hr = ds_val[1]
    assert c_lr.shape == (4, 8, 8)
    assert c_hr.shape == (4, 16, 16)
    assert torch.allclose(c_lr[:, 0:4, 2:6], torch.full((4, 4, 4), 0.8))
    assert torch.allclose(c_hr[:, 0:8, 4:12], torch.full((4, 8, 8), 0.8))

    # Augmented random crop with controlled randint values -> LR & HR stay aligned
    ds_tr = Sen2VenusPairedDataset([pair], patch_size_lr=8, scale=2, augment=True)
    with mock.patch("numpy.random.randint", side_effect=[4, 6]), mock.patch("numpy.random.rand", return_value=0.0):
        r_lr, r_hr = ds_tr[0]
    assert torch.allclose(r_lr[:, 0:4, 0:4], torch.full((4, 4, 4), 0.8))
    assert torch.allclose(r_hr[:, 0:8, 0:8], torch.full((4, 8, 8), 0.8))


def test_site_level_split_isolation_four_sites(tmp_path: Path) -> None:
    sites = ["ESTUAMAR", "FGMANAUS", "SO2", "SUDOUE-4"]
    pairs = []
    for i, s in enumerate(sites):
        pairs.append(_make_distinct_pair(tmp_path / "sites" / s, f"{s}_f1", n=2, site=s, offset=0.1 + i * 0.1))
        pairs.append(_make_distinct_pair(tmp_path / "sites" / s, f"{s}_f2", n=3, site=s, offset=0.1 + i * 0.1))

    discovered = discover_sen2venus_pairs(str(tmp_path), scale=2)
    assert len(discovered) == 8

    tr, va, te, strategy = split_pairs_leak_free(discovered, seed=42)
    tr_sites = {p.site for p in tr}
    va_sites = {p.site for p in va}
    te_sites = {p.site for p in te}
    assert len(tr_sites) == 2
    assert len(va_sites) == 1
    assert len(te_sites) == 1
    assert tr_sites.isdisjoint(va_sites)
    assert tr_sites.isdisjoint(te_sites)
    assert va_sites.isdisjoint(te_sites)
    assert "site-level-leak-free" in strategy

    # Verify explicit holdout also preserves site-level isolation on remaining sites
    tr2, va2, te2, strategy2 = split_pairs_leak_free(
        discovered, seed=42, holdout_test_sites=["SO2"]
    )
    assert {p.site for p in te2} == {"SO2"}
    assert {p.site for p in tr2}.isdisjoint({p.site for p in va2})
    assert len({p.site for p in tr2}) == 2
    assert len({p.site for p in va2}) == 1
    assert "explicit-site-holdout-leak-free" in strategy2

    # Missing holdout site fails loudly
    with pytest.raises(ValueError, match="not found"):
        split_pairs_leak_free(discovered, seed=42, holdout_test_sites=["MISSING_SITE"])

    # Fewer than 3 sites fails loudly when isolation is required
    with pytest.raises(ValueError, match="at least 3 distinct sites"):
        split_pairs_leak_free([p for p in discovered if p.site in {"ESTUAMAR", "SO2"}], seed=42)


def test_invalid_patch_count_and_nonfinite_rejected(tmp_path: Path) -> None:
    lr = torch.zeros((3, 4, 16, 16), dtype=torch.float32)
    hr = torch.zeros((2, 4, 32, 32), dtype=torch.float32)
    bad_pair = _write_pt_pair(tmp_path / "sites" / "ESTUAMAR", "mismatch", lr, hr, site="ESTUAMAR")

    check = verify_pair_integrity(bad_pair)
    assert check["valid"] is False
    assert "mismatch" in check["error"].lower()

    with pytest.raises(ValueError, match="Patch count mismatch"):
        build_patch_index([bad_pair], scale=2)

    nan_lr = torch.zeros((2, 4, 16, 16), dtype=torch.float32)
    nan_lr[1, 0, 0, 0] = float("nan")
    nan_hr = torch.zeros((2, 4, 32, 32), dtype=torch.float32)
    nan_pair = _write_pt_pair(tmp_path / "sites" / "SO2", "nanfile", nan_lr, nan_hr, site="SO2")
    with pytest.raises(ValueError, match="Non-finite"):
        build_patch_index([nan_pair], scale=2)


def test_evaluator_expands_patches_and_respects_max_samples(tmp_path: Path) -> None:
    pair_a = _make_distinct_pair(tmp_path / "sites" / "SUDOUE-4", "f1", n=4, site="SUDOUE-4", offset=0.1)
    pair_b = _make_distinct_pair(tmp_path / "sites" / "SUDOUE-4", "f2", n=3, site="SUDOUE-4", offset=0.2)

    model = EDSR(in_channels=4, out_channels=4, n_resblocks=2, n_feats=16, scale=2)
    ckpt_path = tmp_path / "best.pt"
    torch.save({"epoch": 1, "model_state_dict": model.state_dict(), "meta": model.get_architecture_meta()}, ckpt_path)

    ev_limited = evaluate_checkpoint_on_pairs(
        checkpoint_path=str(ckpt_path),
        test_pairs=[pair_a, pair_b],
        output_dir=str(tmp_path / "eval_limited"),
        device_pref="cpu",
        max_samples=5,
    )
    assert ev_limited["samplesEvaluated"] == 5
    assert ev_limited["totalTestPatches"] == 7
    assert ev_limited["totalTestFiles"] == 2
    assert ev_limited["filesEvaluated"] == 2
    assert ev_limited["sub4mValidated"] is False
    assert ev_limited["residualDiagnostic"]["isCalibratedUncertainty"] is False
    assert ev_limited["trustDistributionPct"]["isCalibratedUncertainty"] is False

    ev_all = evaluate_checkpoint_on_pairs(
        checkpoint_path=str(ckpt_path),
        test_pairs=[pair_a, pair_b],
        output_dir=str(tmp_path / "eval_all"),
        device_pref="cpu",
        max_samples=None,
    )
    assert ev_all["samplesEvaluated"] == 7


def test_best_checkpoint_preserved_over_worse_final_epoch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ds_root = tmp_path / "raw"
    for i, s in enumerate(["ESTUAMAR", "FGMANAUS", "SO2", "SUDOUE-4"]):
        _make_distinct_pair(ds_root / "sites" / s, f"{s}_0", n=2, site=s, offset=0.1 + i * 0.05)

    # Use a tiny EDSR for fast CPU execution
    monkeypatch.setattr(
        train_edsr,
        "EDSR",
        lambda in_channels, out_channels, scale: EDSR(
            in_channels=in_channels,
            out_channels=out_channels,
            n_resblocks=1,
            n_feats=8,
            scale=scale,
        ),
    )

    # Return controlled validation L1 loss: epoch 1=0.5, epoch 2=0.1 (BEST), epoch 3=0.9 (WORSE)
    call_counter = {"n": 0}
    losses = iter([0.5, 0.1, 0.9])

    class FakeCriterion:
        def __call__(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
            if pred.requires_grad:
                return torch.nn.functional.l1_loss(pred, target)
            call_counter["n"] += 1
            # Return fixed loss per validation patch in epoch group (2 patches per val site)
            if (call_counter["n"] - 1) % 2 == 0:
                FakeCriterion.current = next(losses)
            return torch.tensor(FakeCriterion.current, dtype=torch.float32)

    FakeCriterion.current = 0.5
    monkeypatch.setattr(train_edsr.nn, "L1Loss", FakeCriterion)

    ckpt_dir = tmp_path / "models"
    report = train_edsr.run_edsr_training(
        dataset_path=str(ds_root),
        checkpoint_dir=str(ckpt_dir),
        epochs=3,
        batch_size=2,
        learning_rate=1e-3,
        scale=2,
        val_frequency=1,
        device_pref="cpu",
        seed=42,
        patch_size_lr=16,
    )

    best_ckpt = torch.load(report["best_checkpoint_path"], map_location="cpu", weights_only=False)
    latest_ckpt = torch.load(report["latest_checkpoint_path"], map_location="cpu", weights_only=False)

    assert best_ckpt["epoch"] == 2
    assert pytest.approx(best_ckpt["val_loss"], abs=1e-6) == 0.1
    assert latest_ckpt["epoch"] == 3
    assert pytest.approx(latest_ckpt["val_loss"], abs=1e-6) == 0.9
    assert report["best_epoch"] == 2
    assert report["testEvaluation"]["checkpointEpoch"] == 2

    manifest = json.loads((ckpt_dir / "split_manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["trainSites"]) == 2
    assert len(manifest["valSites"]) == 1
    assert len(manifest["testSites"]) == 1
    assert manifest["totalPatchCount"] == 8
    assert manifest["trainPatchCount"] + manifest["valPatchCount"] + manifest["testPatchCount"] == 8
