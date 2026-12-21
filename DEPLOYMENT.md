# Sentinel Bharat AI — Production Deployment Guide

**Current Deployment Status:** Prepared and ready to deploy. Live Vercel and Google Cloud Run deployments have **not** been executed from this sandbox because `gcloud`, `vercel`, and `docker` CLIs and account credentials/billing approvals are not present here.

---

## 1. Prerequisites & Required Manual Approvals

You must provide:
1. **Google Cloud Account & Billing:** An active GCP project with billing enabled.
2. **GCP APIs Enabled:** Cloud Run, Artifact Registry, Cloud Build, Secret Manager, and Cloud Storage.
3. **IAM Permissions:** Project Owner/Editor (or Cloud Run Admin + Artifact Registry Admin + Storage Admin + Secret Manager Admin + Service Account Admin).
4. **Secret Value:** Create `SENTINEL_ML_API_KEY` in Google Secret Manager:
   ```bash
   printf '%s' "$(openssl rand -hex 32)" | gcloud secrets create SENTINEL_ML_API_KEY --data-file=-
   ```
5. **Vercel Account:** Connected to your Git repository (or Vercel CLI authenticated).
6. **Optional GPU Resources (for real SEN2VENµS training):** Cloud Run CPU instances work for inference, uploads, preprocessing, and small experiments. For full multi-epoch PyTorch EDSR training, use a local NVIDIA CUDA workstation (`backend/run_local.bat`), a GCP Compute Engine GPU VM using `backend/Dockerfile.gpu`, or Cloud Run with NVIDIA L4 GPU enabled.

---

## 2. Deploy Python FastAPI Backend to Google Cloud Run + GCS

### Linux / macOS / Cloud Shell
```bash
chmod +x deploy/cloud_run_deploy.sh
PROJECT_ID="your-gcp-project-id" \
REGION="asia-south1" \
VERCEL_ORIGIN="https://your-project.vercel.app" \
./deploy/cloud_run_deploy.sh
```

### Windows PowerShell
```powershell
.\deploy\cloud_run_deploy.ps1 -ProjectId "your-gcp-project-id" -VercelOrigin "https://your-project.vercel.app"
```

This creates:
- Persistent GCS bucket `gs://sentinel-bharat-data-<PROJECT_ID>` (`uploads/`, `models/`, `outputs/`, `previews/`, `jobs/`, `datasets/`).
- Dedicated least-privilege service account `sentinel-ml-runner`.
- Containerized Python 3.11 FastAPI + GDAL + Rasterio + PyTorch Cloud Run service.
- Readiness health verification against `<SERVICE_URL>/health`.

---

## 3. Deploy Web Frontend to Vercel

> **Architecture note:** `vercel.json` builds and serves the static React/Vite SPA (`dist/`). The Express gateway (`server.ts`) must be hosted on a Node-capable host (such as a second Cloud Run service, Railway, Render, or local runtime) with `PYTHON_ML_SERVICE_URL` pointing to your FastAPI Cloud Run URL and `ML_SERVICE_API_KEY` matching Secret Manager. Never put `ML_SERVICE_API_KEY` or `ADMIN_ACCESS_PASSCODE` in client-side `VITE_*` variables.

1. Push this repository to GitHub (`.gitignore` already excludes `.env*`, datasets, checkpoints, and credential JSONs).
2. Import into Vercel (`https://vercel.com/new`).
3. Confirm settings from `vercel.json`:
   - Build Command: `npm run build`
   - Output Directory: `dist`
4. Configure environment variables from `deploy/vercel.env.example` on your Node gateway host.
5. Add your final Vercel domain to Cloud Run's `ALLOWED_ORIGINS` env var.

---

## 4. Upload Real Datasets & Run Genuine Training

1. Download **SEN2VENµS** from `https://zenodo.org/records/6514159`.
2. Upload extracted pairs to GCS:
   ```bash
   gcloud storage cp -r ./sen2venus/* gs://sentinel-bharat-data-<PROJECT_ID>/sentinel-bharat/datasets/sen2venus/
   ```
3. Run genuine PyTorch EDSR training (10 m → 5 m baseline):
   ```bash
   python -m ml.training.train_edsr --dataset ./data/raw/sen2venus --checkpoints ./data/models --epochs 20 --batch-size 8 --lr 0.0001 --scale 2
   ```
4. Upload trained checkpoints to GCS so Cloud Run inference instances auto-sync them:
   ```bash
   gcloud storage cp ./data/models/edsr_x2_s2_baseline* gs://sentinel-bharat-data-<PROJECT_ID>/sentinel-bharat/models/
   ```

---

## 5. Post-Deployment Smoke Checks

```bash
# 1. Public health probe
curl -fsS https://<CLOUD_RUN_URL>/health

# 2. Protected route must reject missing key with 401
curl -i https://<CLOUD_RUN_URL>/checkpoints

# 3. Protected route with valid key must return checkpoints list
curl -H "X-ML-API-Key: <SECRET>" https://<CLOUD_RUN_URL>/checkpoints
```
