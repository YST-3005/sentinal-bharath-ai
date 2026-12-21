import type {
  AnalysisResult,
  AuthStatus,
  DashboardSummary,
  DatasetEntry,
  InferenceRecord,
  ModelCheckpoint,
  ProcessingJob,
  StorageStatus,
  SystemHealth,
  TrainingStatus,
  UploadedRaster,
} from '../types/platform';

// Ephemeral in-memory operator Bearer token (never persisted to localStorage/sessionStorage)
let sessionToken: string | null = null;

export function setSessionToken(token: string | null) {
  sessionToken = token;
}

export function getSessionToken(): string | null {
  return sessionToken;
}

function authHeaders(extra?: HeadersInit): HeadersInit {
  const headers = new Headers(extra || undefined);
  if (sessionToken) {
    headers.set('Authorization', `Bearer ${sessionToken}`);
  }
  return headers;
}

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    ...init,
    headers: authHeaders(init?.headers),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(
      (data as { error?: string; detail?: string }).error ||
        (data as { detail?: string }).detail ||
        `Request failed (${res.status})`
    );
  }
  return data as T;
}

export const api = {
  getAuthStatus: () => requestJson<AuthStatus>('/api/auth/status'),
  claimOperatorPasscode: (password: string) =>
    requestJson<{ token: string; authenticated: boolean }>('/api/auth/claim', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ password }),
    }),
  loginOperator: (password: string) =>
    requestJson<{ token: string; authenticated: boolean }>('/api/auth/login', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ password }),
    }),
  getHealth: () => requestJson<SystemHealth>('/api/health'),
  getStorageStatus: () => requestJson<StorageStatus>('/api/storage/status'),
  syncModelsFromGcs: () => requestJson<{ synced: number }>('/api/storage/sync-models', { method: 'POST' }),
  getDashboard: () => requestJson<DashboardSummary>('/api/dashboard'),
  getRasters: () => requestJson<{ rasters: UploadedRaster[] }>('/api/rasters'),
  deleteRaster: (id: string) =>
    requestJson<{ deleted: string }>(`/api/rasters/${encodeURIComponent(id)}`, { method: 'DELETE' }),
  uploadRaster: (file: File, onProgress?: (pct: number) => void) =>
    new Promise<{ raster: UploadedRaster; job: ProcessingJob }>((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open('POST', '/api/rasters/upload');
      if (sessionToken) {
        xhr.setRequestHeader('Authorization', `Bearer ${sessionToken}`);
      }
      xhr.upload.onprogress = (evt) => {
        if (evt.lengthComputable && onProgress) {
          onProgress(Math.round((evt.loaded / evt.total) * 100));
        }
      };
      xhr.onload = () => {
        try {
          const parsed = JSON.parse(xhr.responseText);
          if (xhr.status >= 200 && xhr.status < 300) {
            resolve(parsed);
          } else {
            reject(new Error(parsed.error || `Upload failed (${xhr.status})`));
          }
        } catch {
          reject(new Error(`Upload failed (${xhr.status})`));
        }
      };
      xhr.onerror = () => reject(new Error('Network error while uploading raster.'));
      const formData = new FormData();
      formData.append('file', file);
      xhr.send(formData);
    }),
  runPreprocess: (payload: { rasterId: string; bands?: number[]; patchSize?: number; normalize?: boolean }) =>
    requestJson<ProcessingJob>('/api/preprocess', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  getDatasets: () => requestJson<{ datasets: DatasetEntry[] }>('/api/datasets'),
  verifyDataset: (id: string, directoryPath?: string) =>
    requestJson<{ dataset: DatasetEntry; scan: { fileCount: number; validExtensions: string[]; errors: string[] } }>(
      `/api/datasets/${encodeURIComponent(id)}/verify`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ directoryPath }),
      }
    ),
  getTrainingStatus: () => requestJson<TrainingStatus>('/api/training/status'),
  startTraining: (config: Record<string, unknown>) =>
    requestJson<{ status: string; jobId: string }>('/api/training/start', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(config),
    }),
  stopTraining: () => requestJson<{ status: string }>('/api/training/stop', { method: 'POST' }),
  getCheckpoints: () => requestJson<{ checkpoints: ModelCheckpoint[] }>('/api/checkpoints'),
  getInferences: () => requestJson<{ inferences: InferenceRecord[] }>('/api/inferences'),
  runInference: (payload: { rasterFilename: string; checkpointId: string; referenceFilename?: string }) =>
    requestJson<InferenceRecord>('/api/inference', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  runAnalysis: (
    mod: 'agriculture' | 'urban' | 'disaster' | 'change-detection',
    payload: { rasterFilename: string; secondaryRasterFilename?: string }
  ) =>
    requestJson<AnalysisResult>(`/api/analysis/${mod}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  getAnalyses: () => requestJson<{ analyses: AnalysisResult[] }>('/api/analyses'),
  getJobs: () => requestJson<{ jobs: ProcessingJob[] }>('/api/jobs'),
  getSettings: () =>
    requestJson<{ pythonServiceUrl: string; dataDir: string; defaultDevice: 'auto' | 'cuda' | 'cpu' }>('/api/settings'),
  updateSettings: (payload: { pythonServiceUrl?: string; defaultDevice?: 'auto' | 'cuda' | 'cpu' }) =>
    requestJson<{ pythonServiceUrl: string; dataDir: string; defaultDevice: 'auto' | 'cuda' | 'cpu' }>('/api/settings', {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
};
