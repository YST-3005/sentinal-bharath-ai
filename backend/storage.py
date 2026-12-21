"""
Sentinel Bharat AI — Google Cloud Storage (GCS) persistence adapter.
Provides persistent storage for datasets, model checkpoints, uploaded satellite
imagery, generated GeoTIFF outputs, and job metadata when GCS_BUCKET_NAME is set.
Falls back cleanly to local filesystem storage when running offline without GCS.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

try:
    from google.cloud import storage as gcs_storage
except ImportError:
    gcs_storage = None  # type: ignore


class StorageBackend:
    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir
        self.bucket_name = os.environ.get("GCS_BUCKET_NAME", "").strip()
        self.prefix = os.environ.get("GCS_PREFIX", "sentinel-bharat").strip("/")
        self._client = None
        self._bucket = None
        self._init_error: Optional[str] = None

        if self.bucket_name:
            if gcs_storage is None:
                self._init_error = "google-cloud-storage package is not installed."
            else:
                try:
                    self._client = gcs_storage.Client()
                    self._bucket = self._client.bucket(self.bucket_name)
                except Exception as exc:
                    self._init_error = str(exc)

    @property
    def is_gcs_active(self) -> bool:
        return self._bucket is not None

    def get_status(self) -> dict:
        return {
            "mode": "gcs" if self.is_gcs_active else "local",
            "bucketName": self.bucket_name or None,
            "prefix": self.prefix if self.bucket_name else None,
            "gcsLibraryInstalled": gcs_storage is not None,
            "gcsError": self._init_error,
            "localDataDir": str(self.data_dir),
        }

    def _blob_name(self, category: str, rel_name: str) -> str:
        clean_rel = rel_name.lstrip("/").replace("\\", "/")
        return f"{self.prefix}/{category}/{clean_rel}" if self.prefix else f"{category}/{clean_rel}"

    def upload_file(self, local_path: Path, category: str, rel_name: Optional[str] = None) -> Optional[str]:
        if not self.is_gcs_active or not local_path.exists():
            return None
        name = self._blob_name(category, rel_name or local_path.name)
        blob = self._bucket.blob(name)
        blob.upload_from_filename(str(local_path))
        return f"gs://{self.bucket_name}/{name}"

    def download_file(self, category: str, rel_name: str, local_path: Path) -> bool:
        if not self.is_gcs_active:
            return False
        name = self._blob_name(category, rel_name)
        blob = self._bucket.blob(name)
        if not blob.exists():
            return False
        local_path.parent.mkdir(parents=True, exist_ok=True)
        blob.download_to_filename(str(local_path))
        return True

    def delete_object(self, category: str, rel_name: str) -> bool:
        if not self.is_gcs_active:
            return False
        name = self._blob_name(category, rel_name)
        blob = self._bucket.blob(name)
        if blob.exists():
            blob.delete()
            return True
        return False

    def list_objects(self, category: str, suffix: Optional[str] = None) -> list[dict]:
        if not self.is_gcs_active:
            return []
        prefix = self._blob_name(category, "")
        items = []
        for blob in self._client.list_blobs(self.bucket_name, prefix=prefix):
            if suffix and not blob.name.lower().endswith(suffix.lower()):
                continue
            items.append({
                "name": blob.name.split("/")[-1],
                "path": f"gs://{self.bucket_name}/{blob.name}",
                "sizeBytes": int(blob.size or 0),
                "updatedAt": blob.updated.isoformat() if blob.updated else None,
            })
        return items

    def sync_checkpoints_from_gcs(self, models_dir: Path) -> int:
        if not self.is_gcs_active:
            return 0
        models_dir.mkdir(parents=True, exist_ok=True)
        synced = 0
        prefix = self._blob_name("models", "")
        for blob in self._client.list_blobs(self.bucket_name, prefix=prefix):
            fname = blob.name.split("/")[-1]
            if not (fname.endswith(".pt") or fname.endswith(".pth") or fname.endswith(".meta.json")):
                continue
            dest = models_dir / fname
            if not dest.exists():
                blob.download_to_filename(str(dest))
                synced += 1
        return synced

    def save_json(self, category: str, filename: str, payload: object) -> None:
        local_file = self.data_dir / filename
        local_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        if self.is_gcs_active:
            try:
                blob = self._bucket.blob(self._blob_name(category, filename))
                blob.upload_from_string(json.dumps(payload, indent=2), content_type="application/json")
            except Exception:
                pass

    def load_json(self, category: str, filename: str, default: object) -> object:
        local_file = self.data_dir / filename
        if local_file.exists():
            try:
                return json.loads(local_file.read_text(encoding="utf-8"))
            except Exception:
                pass
        if self.is_gcs_active:
            try:
                blob = self._bucket.blob(self._blob_name(category, filename))
                if blob.exists():
                    raw = blob.download_as_text()
                    local_file.write_text(raw, encoding="utf-8")
                    return json.loads(raw)
            except Exception:
                pass
        return default
