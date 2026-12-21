# Sentinel Bharat AI — PowerShell Cloud Run & GCS Deployment Script (Windows)
param(
  [Parameter(Mandatory=$true)][string]$ProjectId,
  [Parameter(Mandatory=$true)][string]$VercelOrigin,
  [string]$Region = "asia-south1",
  [string]$ServiceName = "sentinel-bharat-ml",
  [string]$BucketName = "",
  [string]$ArRepo = "sentinel-bharat",
  [string]$SaName = "sentinel-ml-runner"
)

if (-not $BucketName) { $BucketName = "sentinel-bharat-data-$ProjectId" }
$ErrorActionPreference = "Stop"

gcloud config set project $ProjectId
gcloud services enable run.googleapis.com artifactregistry.googleapis.com cloudbuild.googleapis.com secretmanager.googleapis.com storage.googleapis.com

gcloud storage buckets describe "gs://$BucketName" 2>$null
if ($LASTEXITCODE -ne 0) {
  gcloud storage buckets create "gs://$BucketName" --location=$Region --uniform-bucket-level-access
}

gcloud artifacts repositories describe $ArRepo --location=$Region 2>$null
if ($LASTEXITCODE -ne 0) {
  gcloud artifacts repositories create $ArRepo --repository-format=docker --location=$Region
}

$SaEmail = "$SaName@$ProjectId.iam.gserviceaccount.com"
gcloud iam service-accounts describe $SaEmail 2>$null
if ($LASTEXITCODE -ne 0) {
  gcloud iam service-accounts create $SaName --display-name="Sentinel Bharat ML Runner"
}

gcloud storage buckets add-iam-policy-binding "gs://$BucketName" --member="serviceAccount:$SaEmail" --role="roles/storage.objectAdmin"
gcloud secrets add-iam-policy-binding SENTINEL_ML_API_KEY --member="serviceAccount:$SaEmail" --role="roles/secretmanager.secretAccessor"

gcloud builds submit --config cloudbuild.yaml --substitutions="_REGION=$Region,_SERVICE_NAME=$ServiceName,_AR_REPO=$ArRepo,_GCS_BUCKET=$BucketName,_ALLOWED_ORIGINS=$VercelOrigin"

$ServiceUrl = gcloud run services describe $ServiceName --region=$Region --format="value(status.url)"
Write-Host "Deployed URL: $ServiceUrl"
Invoke-RestMethod "$ServiceUrl/health" | ConvertTo-Json -Depth 4
