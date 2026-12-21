"""
Software verification tests for Sentinel Bharat AI ML modules.
Uses a clearly labeled synthetic in-memory test fixture strictly for verifying
tensor shapes, optimizer updates, and metric math — never real satellite data.
"""

import numpy as np
import torch
from ml.models.edsr import EDSR
from ml.evaluation.metrics import compute_psnr, compute_sam_degrees, compute_ergas


def test_edsr_forward_and_step() -> None:
    model = EDSR(in_channels=4, out_channels=4, n_resblocks=2, n_feats=16, scale=2)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = torch.nn.L1Loss()

    # Synthetic software test fixture only (not satellite imagery)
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


def test_metrics_math() -> None:
    ref = np.full((4, 16, 16), 0.5, dtype=np.float32)
    pred = np.full((4, 16, 16), 0.52, dtype=np.float32)
    psnr = compute_psnr(pred, ref)
    sam = compute_sam_degrees(pred, ref)
    ergas = compute_ergas(pred, ref, scale=2)
    assert psnr > 30.0
    assert sam < 1.0
    assert ergas > 0.0
