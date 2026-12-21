# Sentinel Bharat AI — Actual Training Status & Cloud GPU Execution Guide

## Honest Current Status
- **Model Trained:** **NO** (`data/models/` contains no `.pt` or `.pth` checkpoints).
- **Training Executed:** **NO** (stopped cleanly at the verified compute/dependency blocker below).
- **Sub-4 m Validated:** **NO** (SEN2VENµS validates 10 m → 5 m only).
- **Official Zenodo Metadata Verified:** **YES** (`data/raw/sen2venus/MD5SUMS` and `data/raw/sen2venus/LICENCE` downloaded live from `https://zenodo.org/api/records/6514159`, DOI `10.5281/zenodo.6514159`).

## Exact Environment Blockers Detected
1. **No GPU:** `nvidia-smi` unavailable (2 CPU cores, 4.0 GiB RAM).
2. **No ML/Geospatial Python Stack:** `pip`, `ensurepip`, `torch`, `rasterio`, `numpy`, `scipy`, `PIL`, `skimage`, `cv2`, `7z`, and `google-cloud-storage` are not installed in this container.
3. **No Cloud Credentials / Billing Access:** No GCP credentials exist here to spin up a GPU VM or Cloud Run L4 GPU job.

## Verified SEN2VENµS Archive Summary (Zenodo 6514159)
- **Total:** 31 files, **79.12 GB** across 29 site `.7z` archives + `MD5SUMS` + `LICENCE`.
- **Recommended Reproducible Subset (~7.3 GB total, includes India site):**
  - `FGMANAUS.7z` — 62.7 MB (`md5: 06d422d9f4ba0c2ed1087c2a7f0339c5`)
  - `ESTUAMAR.7z` — 475.0 MB (`md5: 2b540369499c7b9882f7e195699e9438`)
  - `SO2.7z` — 486.6 MB (`md5: 59afd969b950f90df0f8ce8b1dbccd62`)
  - `SUDOUE-4.7z` — 553.7 MB (`md5: aac762b62ac240720d34d5bb3fc4a906`)
  - `KUDALIAR.7z` — **4,782.7 MB** (`md5: 1427c8a4bc1e238c5c63e434fd6d31c6`) — *India site, held out cleanly for zero-leakage geographic test evaluation!*
- **Format Note (critical catch):** Official SEN2VENµS archives contain **PyTorch `.pt` tensor pairs** (`*_10m_b2b3b4b8.pt` and `*_05m_b2b3b4b8.pt`). Our upgraded `ml/datasets/sen2venus_loader.py` supports both official `.pt` pairs and co-registered GeoTIFF pairs.

## Recommended Cloud GPU Options
1. **Google Cloud Compute Engine (GCP `g2-standard-4`, 1× NVIDIA L4 24 GB VRAM)** — best match for GCS integration & `backend/Dockerfile.gpu`.
2. **Kaggle / Google Colab (free T4 16 GB VRAM)** — quickest zero-cost option for training the initial 5-site EDSR baseline.
3. **Local NVIDIA RTX Workstation (Windows/Linux)** — run `backend/run_local.bat` then the CLI commands below.

## One-Command Execution (on any CUDA GPU host)
```bash
pip install -r ml/requirements.txt
chmod +x ml/scripts/run_gpu_training.sh
GCS_BUCKET_NAME="your-bucket" EPOCHS=20 BATCH_SIZE=8 ./ml/scripts/run_gpu_training.sh
```
This will:
1. Log actual GPU/CUDA/PyTorch versions.
2. Download & MD5-verify the 5 official SEN2VENµS archives from Zenodo and extract via `7z` or `py7zr`.
3. Verify pair shapes/bands/finiteness and build a **site-level leak-free split** (`KUDALIAR` India site held out for test).
4. Train EDSR (10 m → 5 m) with PyTorch L1 loss, Adam/CosineAnnealingLR, and CUDA AMP mixed precision.
5. Refuse to overwrite existing checkpoints unless `--resume` or `--overwrite` is supplied.
6. Save `edsr_x2_s2_baseline.pt`, `edsr_x2_s2_baseline.meta.json`, `split_manifest.json`, `training_report.json`, and `evaluation/evaluation_report.json` (PSNR, SSIM, SAM, ERGAS + bicubic baseline + real RGB comparison PNGs + residual trust heatmap).
7. Sync all artifacts to `gs://<GCS_BUCKET_NAME>/sentinel-bharat/models/` when `GCS_BUCKET_NAME` is set.
