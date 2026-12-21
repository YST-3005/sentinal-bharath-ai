"""
Thread-safe persistent job tracker for Sentinel Bharat AI backend operations.
Persists job history locally to data/jobs.json and mirrors to GCS when enabled.
"""

from __future__ import annotations

import threading
import time
import uuid
from typing import Any, Optional

from backend.storage import StorageBackend


class JobTracker:
    def __init__(self, storage: StorageBackend) -> None:
        self._storage = storage
        self._lock = threading.Lock()
        raw = storage.load_json("jobs", "jobs.json", [])
        self._jobs: list[dict[str, Any]] = raw if isinstance(raw, list) else []

    def _persist(self) -> None:
        # Keep most recent 200 jobs
        self._jobs = self._jobs[:200]
        self._storage.save_json("jobs", "jobs.json", self._jobs)

    def create_job(
        self,
        job_type: str,
        summary: str,
        raster_id: Optional[str] = None,
        checkpoint_id: Optional[str] = None,
        status: str = "queued",
    ) -> dict[str, Any]:
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        job: dict[str, Any] = {
            "id": str(uuid.uuid4()),
            "type": job_type,
            "status": status,
            "rasterId": raster_id,
            "checkpointId": checkpoint_id,
            "createdAt": now,
            "updatedAt": now,
            "completedAt": None,
            "durationMs": None,
            "summary": summary,
            "error": None,
            "stages": [],
            "logs": [],
            "result": None,
        }
        with self._lock:
            self._jobs.insert(0, job)
            self._persist()
            return dict(job)

    def update_job(self, job_id: str, **fields: Any) -> Optional[dict[str, Any]]:
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with self._lock:
            for job in self._jobs:
                if job["id"] == job_id:
                    job.update(fields)
                    job["updatedAt"] = now
                    if fields.get("status") in {"completed", "failed", "stopped"} and not job.get("completedAt"):
                        job["completedAt"] = now
                    self._persist()
                    return dict(job)
        return None

    def append_log(self, job_id: str, message: str) -> None:
        with self._lock:
            for job in self._jobs:
                if job["id"] == job_id:
                    logs = job.get("logs") or []
                    logs.append(message)
                    job["logs"] = logs[-200:]
                    job["updatedAt"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                    self._persist()
                    break

    def list_jobs(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(j) for j in self._jobs[:limit]]

    def get_job(self, job_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            for job in self._jobs:
                if job["id"] == job_id:
                    return dict(job)
        return None
