#!/usr/bin/env bash
set -euo pipefail

# Sentinel Bharat AI — One-Command GPU Training & Evaluation Pipeline
# Run on a CUDA GPU machine (local RTX GPU, GCP Compute Engine L4/T4 VM, Colab, etc.)
#
# Optional env vars:
#   GCS_BUCKET_NAME   -> if set, syncs trained checkpoints & evaluation reports to GCS
#   SITES             -> space-separated SEN2VENuS sites (default includes KUDALIAR India site)
#   EPOCHS            -> number of training epochs (default: 20)

SITES="${SITES:-FGMANAUS ESTUAMAR SO2 SUDOUE-4 KUDALIAR}"
EPOCHS="${EPOCHS:-20}"
BATCH_SIZE="${BATCH_SIZE:-8}"
DATA_DIR="${DATA_DIR:-./data}"
DATASET_DIR="${DATA_DIR}/raw/sen2venus"
MODELS_DIR="${DATA_DIR}/models"

echo "=== 1. Hardware Probe ==="
python3 -c "import torch; print('PyTorch:', torch.__version__, 'CUDA:', torch.cuda.is_available(), 'GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')"

echo "=== 2. Download & MD5-Verify Official SEN2VENuS Sites (Zenodo 6514159) ==="
# shellcheck disable=SC2086
python3 -m ml.datasets.download_sen2venus --out "${DATASET_DIR}" --sites ${SITES}

echo "=== 3. Train EDSR Baseline (10 m -> 5 m supervised, leak-free site split) ==="
python3 -m ml.training.train_edsr \
  --dataset "${DATASET_DIR}" \
  --checkpoints "${MODELS_DIR}" \
  --epochs "${EPOCHS}" \
  --batch-size "${BATCH_SIZE}" \
  --lr 0.0001 \
  --scale 2 \
  --holdout-sites KUDALIAR

echo "=== 4. Sync Artifacts to GCS (if GCS_BUCKET_NAME is configured) ==="
if [ -n "${GCS_BUCKET_NAME:-}" ]; then
  gcloud storage cp -r "${MODELS_DIR}/*" "gs://${GCS_BUCKET_NAME}/sentinel-bharat/models/"
  echo "Uploaded trained checkpoints and evaluation reports to gs://${GCS_BUCKET_NAME}/sentinel-bharat/models/"
else
  echo "GCS_BUCKET_NAME not set; artifacts retained locally in ${MODELS_DIR}"
fi

echo "=== COMPLETE: See ${MODELS_DIR}/training_report.json and ${MODELS_DIR}/evaluation/evaluation_report.json ==="
