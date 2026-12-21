# Sentinel Bharat AI

**Official Title:** Sentinel Bharat AI: Trust-Aware Deep Learning Super-Resolution Framework for Medium-Resolution Satellite Imagery  
**Team:** CTRL+NEW  
**Smart India Hackathon:** SIH26142 — Deep Learning Based Super Resolution Mapping from Medium Resolution Satellite Imageries

---

## Architecture Overview

Sentinel Bharat AI separates web mission control from native geospatial/PyTorch computation so that no ML training or scientific metrics are ever simulated in the browser:

- **Frontend (`src/`):** React 19, TypeScript, Tailwind CSS v4, Three.js (procedural 3D Earth globe with India focus, atmospheric Fresnel shader, composite orbiting satellites, and 3D pipeline view), MapLibre GL JS, Recharts, Framer Motion, jsPDF.
- **Web Gateway (`server.ts`):** Express server handling path-confined raster uploads (`.tif`, `.tiff`, `.jp2`, `.j2k`), real GeoTIFF header extraction via `geotiff.js` when Python is offline, local dataset directory verification, and transparent proxying to the Python FastAPI backend.
- **Python 3.11 ML & Geospatial Backend (`backend/` & `ml/`):** FastAPI service running PyTorch EDSR super-resolution training/inference, Rasterio/GDAL preprocessing, and PSNR/SSIM/SAM/ERGAS/residual-trust computation.

---

## Scientific Honesty & Resolution Distinction

- **SEN2VENµS** (`https://zenodo.org/records/6514159`) directly supports a **10 m → 5 m** supervised baseline for compatible Sentinel-2 bands. It does **not** directly prove below-4 m reconstruction.
- The platform explicitly separates:
  1. **Native observed resolution** (read from GeoTIFF/JP2 metadata).
  2. **Training reference resolution** (e.g., 5.0 m VENµS).
  3. **Model output sampling resolution** (input pixel size ÷ model scale).
  4. **Validated effective spatial detail** (reported only after evaluation against held-out co-registered reference imagery).
- **BigEarthNet-S2** is for land-cover experiments only (not paired SR).
- **SpaceNet** requires verified geographic, temporal, sensor, and spatial co-registration before any paired training use.
- **No fabricated metrics, detections, or fake progress** are ever generated when datasets, checkpoints, or the Python service are absent.

---

## Directory Layout

```text
data/
  uploads/            # Uploaded GeoTIFF / JP2 / J2K scenes
  raw/
    sen2venus/        # Extract SEN2VENµS pairs here
    bigearthnet/      # Optional land-cover classification dataset
    spacenet/         # Optional urban footprint/road dataset
    sentinel2/        # Real-world Sentinel-2 L2A inference scenes
  processed/
    train/
    validation/
    test/
  outputs/            # Enhanced GeoTIFF inference outputs
  models/             # Saved PyTorch .pt checkpoints + .meta.json
ml/
  datasets/sen2venus_loader.py
  models/edsr.py
  training/train_edsr.py
  inference/predict.py
  evaluation/metrics.py
  tests/test_pipeline.py
  requirements.txt
backend/
  app.py              # FastAPI server
  Dockerfile
  run_local.bat       # Windows Python 3.11 launcher
```

---

## Windows Installation & Running Locally

### 1. Web Frontend & Gateway (Node.js 20+)
```powershell
npm install
copy .env.example .env
npm run dev
```
Open `http://localhost:3000`.

### 2. Python 3.11 ML & Geospatial Backend
Install **Python 3.11** (ensure `py -3.11` works in PowerShell). Then simply run:
```powershell
backend\run_local.bat
```
Or manually:
```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r ml\requirements.txt
uvicorn backend.app:app --host 127.0.0.1 --port 8000 --reload
```

### 3. Docker Alternative (Linux / WSL2 / Docker Desktop)
```bash
docker compose up --build
```

---

## Datasets Download Instructions

1. **SEN2VENµS:** Download selected site archives manually from `https://zenodo.org/records/6514159` and extract into `data/raw/sen2venus/`. Then click **Scan Directory** inside the Dataset Manager page.
2. **BigEarthNet-S2:** `https://bigearth.net/` → `data/raw/bigearthnet/` (land-cover classification only).
3. **SpaceNet:** `https://www.spacenet.ai/datasets/` → `data/raw/spacenet/` (urban downstream analysis).
4. **Sentinel-2 L2A:** Download scenes from Copernicus Data Space (`https://dataspace.copernicus.eu/`) and upload `.tif`/`.tiff`/`.jp2` via **Upload Imagery**.

---

## Training via CLI or UI

From the activated Python 3.11 environment:
```bash
python -m ml.training.train_edsr --dataset ./data/raw/sen2venus --checkpoints ./data/models --epochs 10 --batch-size 4 --lr 0.0001 --scale 2
```
Or launch directly from **Model Training** in the web interface once the FastAPI backend is connected.

---

## Running Verification Tests

```bash
pytest ml/tests/test_pipeline.py
```
Note: `test_pipeline.py` uses a clearly labeled synthetic in-memory tensor fixture strictly for verifying EDSR forward/backward optimization steps and metric math — never presented as real satellite imagery.
