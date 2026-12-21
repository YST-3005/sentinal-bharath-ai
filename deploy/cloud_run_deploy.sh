#!/usr/bin/env bash
set -euo pipefail

# Sentinel Bharat AI — Google Cloud Run & GCS Deployment Script
# Usage:
#   PROJECT_ID="your-gcp-project" REGION="asia-south1" VERCEL_ORIGIN="https://your-app.vercel.app" ./deploy/cloud_run_deploy.sh

PROJECT_ID="${PROJECT_ID:?Set PROJECT_ID}"
REGION="${REGION:-asia-south1}"
SERVICE_NAME="${SERVICE_NAME:-sentinel-bharat-ml}"
BUCKET_NAME="${BUCKET_NAME:-sentinel-bharat-data-${PROJECT_ID}}"
VERCEL_ORIGIN="${VERCEL_ORIGIN:?Set VERCEL_ORIGIN}"
AR_REPO="${AR_REPO:-sentinel-bharat}"
SA_NAME="${SA_NAME:-sentinel-ml-runner}"

gcloud config set project "${PROJECT_ID}"

echo "1) Enabling required GCP APIs..."
gcloud services enable run.googleapis.com artifactregistry.googleapis.com cloudbuild.googleapis.com secretmanager.googleapis.com storage.googleapis.com

echo "2) Creating GCS bucket (if missing)..."
gcloud storage buckets describe "gs://${BUCKET_NAME}" >/dev/null 2>&1 || \
  gcloud storage buckets create "gs://${BUCKET_NAME}" --location="${REGION}" --uniform-bucket-level-access

echo "3) Creating Artifact Registry repo (if missing)..."
gcloud artifacts repositories describe "${AR_REPO}" --location="${REGION}" >/dev/null 2>&1 || \
  gcloud artifacts repositories create "${AR_REPO}" --repository-format=docker --location="${REGION}"

echo "4) Creating dedicated least-privilege service account..."
SA_EMAIL="${SA_NAME}@${PROJECT_ID}.iam.gserviceaccount.com"
gcloud iam service-accounts describe "${SA_EMAIL}" >/dev/null 2>&1 || \
  gcloud iam service-accounts create "${SA_NAME}" --display-name="Sentinel Bharat ML Runner"

gcloud storage buckets add-iam-policy-binding "gs://${BUCKET_NAME}" \
  --member="serviceAccount:${SA_EMAIL}" \
  --role="roles/storage.objectAdmin"

echo "5) Ensure Secret Manager secret SENTINEL_ML_API_KEY exists before running Cloud Build."
gcloud secrets describe SENTINEL_ML_API_KEY >/dev/null 2>&1 || {
  echo "ERROR: Create secret SENTINEL_ML_API_KEY first:"
  echo "  printf 'YOUR_RANDOM_KEY' | gcloud secrets create SENTINEL_ML_API_KEY --data-file=-"
  exit 1
}
gcloud secrets add-iam-policy-binding SENTINEL_ML_API_KEY \
  --member="serviceAccount:${SA_EMAIL}" \
  --role="roles/secretmanager.secretAccessor"

echo "6) Building and deploying to Cloud Run via Cloud Build..."
gcloud builds submit --config cloudbuild.yaml \
  --substitutions="_REGION=${REGION},_SERVICE_NAME=${SERVICE_NAME},_AR_REPO=${AR_REPO},_GCS_BUCKET=${BUCKET_NAME},_ALLOWED_ORIGINS=${VERCEL_ORIGIN}"

echo "7) Verifying deployed health endpoint..."
SERVICE_URL="$(gcloud run services describe "${SERVICE_NAME}" --region="${REGION}" --format='value(status.url)')"
echo "Service URL: ${SERVICE_URL}"
curl -fsS "${SERVICE_URL}/health"
echo ""
