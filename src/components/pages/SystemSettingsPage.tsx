import { useEffect, useState } from 'react';
import { Cloud, Lock, LogOut, RefreshCw, Save } from 'lucide-react';
import { api, setSessionToken } from '../../services/api';
import type { AuthStatus, StorageStatus, SystemHealth } from '../../types/platform';

interface SystemSettingsPageProps {
  health: SystemHealth | null;
  onRefresh: () => void;
}

export function SystemSettingsPage({ health, onRefresh }: SystemSettingsPageProps) {
  const [pythonServiceUrl, setPythonServiceUrl] = useState(
    health?.pythonServiceUrl || 'http://127.0.0.1:8000'
  );
  const [defaultDevice, setDefaultDevice] = useState<'auto' | 'cuda' | 'cpu'>('auto');
  const [authStatus, setAuthStatus] = useState<AuthStatus | null>(null);
  const [storageStatus, setStorageStatus] = useState<StorageStatus | null>(null);
  const [passcode, setPasscode] = useState('');
  const [message, setMessage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [syncing, setSyncing] = useState(false);

  const loadMeta = async () => {
    try {
      const [settings, auth, storage] = await Promise.all([
        api.getSettings(),
        api.getAuthStatus(),
        api.getStorageStatus(),
      ]);
      setPythonServiceUrl(settings.pythonServiceUrl);
      setDefaultDevice(settings.defaultDevice);
      setAuthStatus(auth);
      setStorageStatus(storage);
    } catch {
      // Ignore secondary fetch errors
    }
  };

  useEffect(() => {
    void loadMeta();
  }, [health?.pythonServiceConnected]);

  const handleSave = async () => {
    setMessage(null);
    setError(null);
    try {
      await api.updateSettings({ pythonServiceUrl, defaultDevice });
      setMessage('Settings saved and health probe refreshed.');
      onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to save settings.');
    }
  };

  const handleClaimOrLogin = async () => {
    setMessage(null);
    setError(null);
    try {
      const res = authStatus?.needsSetup
        ? await api.claimOperatorPasscode(passcode)
        : await api.loginOperator(passcode);
      setSessionToken(res.token);
      setPasscode('');
      setMessage(authStatus?.needsSetup ? 'Operator passcode claimed and signed in.' : 'Signed in.');
      await loadMeta();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Authentication failed.');
    }
  };

  const handleSignOut = () => {
    setSessionToken(null);
    setMessage('Signed out of operator session.');
    void loadMeta();
  };

  const handleSyncModels = async () => {
    setSyncing(true);
    setMessage(null);
    setError(null);
    try {
      const res = await api.syncModelsFromGcs();
      setMessage(`Synced ${res.synced} checkpoint file(s) from Google Cloud Storage.`);
      onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'GCS sync failed.');
    } finally {
      setSyncing(false);
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="font-display text-2xl font-bold text-white">System Settings &amp; Diagnostics</h1>
        <p className="text-sm text-slate-400 mt-1">
          Configure the Cloud Run or local Python ML endpoint, operator access control, and persistent GCS storage.
        </p>
      </div>

      {message && (
        <div className="rounded border border-emerald-500/40 bg-emerald-500/10 px-4 py-2.5 text-xs text-emerald-200">
          {message}
        </div>
      )}
      {error && (
        <div className="rounded border border-rose-500/40 bg-rose-500/10 px-4 py-2.5 text-xs text-rose-200">
          {error}
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Operator Auth */}
        <div className="lg:col-span-6 holo-panel rounded-lg p-5 space-y-4">
          <div className="flex items-center gap-2 text-cyan-300">
            <Lock className="w-4 h-4" />
            <h2 className="font-display text-base font-semibold text-white">Operator Authentication</h2>
          </div>

          <p className="text-xs text-slate-400 leading-relaxed">
            {authStatus?.envPasscodeConfigured
              ? 'Protected by server ADMIN_ACCESS_PASSCODE environment variable. Sign in to run uploads, training, or inference.'
              : authStatus?.needsSetup
              ? 'First-run setup: claim an operator passcode (min. 8 characters) to lock mutating API endpoints, or configure ADMIN_ACCESS_PASSCODE in production.'
              : authStatus?.authenticated
              ? 'Operator session active (Bearer token held strictly in memory).'
              : 'Operator passcode configured. Sign in to unlock mutating actions.'}
          </p>

          {authStatus?.authenticated ? (
            <button
              type="button"
              onClick={handleSignOut}
              className="inline-flex items-center gap-2 px-4 py-2 rounded border border-[#2a406b] text-slate-200 text-xs hover:border-cyan-400 cursor-pointer"
            >
              <LogOut className="w-3.5 h-3.5" />
              Sign Out
            </button>
          ) : (
            <div className="flex flex-wrap gap-2">
              <input
                type="password"
                placeholder={authStatus?.needsSetup ? 'Set passcode (min 8 chars)' : 'Enter operator passcode'}
                value={passcode}
                onChange={(e) => setPasscode(e.target.value)}
                className="flex-1 min-w-[200px] rounded border border-[#1e2d4d] bg-[#070b17] px-3 py-2 text-xs text-slate-100"
              />
              <button
                type="button"
                disabled={passcode.length < 4}
                onClick={() => void handleClaimOrLogin()}
                className="px-4 py-2 rounded bg-cyan-400 text-[#050811] text-xs font-semibold hover:bg-cyan-300 cursor-pointer disabled:opacity-50"
              >
                {authStatus?.needsSetup ? 'Claim Passcode' : 'Sign In'}
              </button>
            </div>
          )}
        </div>

        {/* GCS Persistent Storage */}
        <div className="lg:col-span-6 holo-panel rounded-lg p-5 space-y-4">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2 text-cyan-300">
              <Cloud className="w-4 h-4" />
              <h2 className="font-display text-base font-semibold text-white">Persistent Storage</h2>
            </div>
            <span className="text-xs font-mono text-slate-300">
              Mode:{' '}
              <strong className={storageStatus?.mode === 'gcs' ? 'text-emerald-400' : 'text-amber-300'}>
                {storageStatus?.mode === 'gcs' ? 'Google Cloud Storage' : 'Local Filesystem'}
              </strong>
            </span>
          </div>

          <div className="divide-y divide-[#1e2d4d]/60 text-xs font-mono">
            <div className="py-2 flex justify-between gap-3">
              <span className="text-slate-400">GCS Bucket</span>
              <span className="text-slate-100">{storageStatus?.bucketName || 'Not configured'}</span>
            </div>
            <div className="py-2 flex justify-between gap-3">
              <span className="text-slate-400">GCS Prefix</span>
              <span className="text-slate-100">{storageStatus?.prefix || '—'}</span>
            </div>
            <div className="py-2 flex justify-between gap-3">
              <span className="text-slate-400">Local Data Dir</span>
              <span className="text-slate-100 truncate">{storageStatus?.localDataDir || health?.dataDir || './data'}</span>
            </div>
          </div>

          <button
            type="button"
            disabled={syncing || storageStatus?.mode !== 'gcs'}
            onClick={() => void handleSyncModels()}
            className="inline-flex items-center gap-2 px-4 py-2 rounded border border-cyan-500/40 text-cyan-200 text-xs hover:bg-cyan-500/10 cursor-pointer disabled:opacity-45"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${syncing ? 'animate-spin' : ''}`} />
            Sync Checkpoints from GCS
          </button>
        </div>

        {/* Backend Endpoint Config */}
        <div className="lg:col-span-6 holo-panel rounded-lg p-5 space-y-4">
          <h2 className="font-display text-base font-semibold text-white">ML Backend Configuration</h2>

          <div className="space-y-1.5">
            <label className="text-xs font-mono text-slate-400">PYTHON_ML_SERVICE_URL</label>
            <input
              type="url"
              value={pythonServiceUrl}
              onChange={(e) => setPythonServiceUrl(e.target.value)}
              className="w-full rounded border border-[#1e2d4d] bg-[#070b17] px-3 py-2 text-xs font-mono text-slate-100"
            />
            <p className="text-[11px] text-slate-500">
              Permits loopback URLs (localhost / 127.0.0.1), Cloud Run (*.run.app) HTTPS endpoints, or the server env host.
            </p>
          </div>

          <div className="space-y-1.5">
            <label className="text-xs font-mono text-slate-400">Default Compute Device</label>
            <select
              value={defaultDevice}
              onChange={(e) => setDefaultDevice(e.target.value as 'auto' | 'cuda' | 'cpu')}
              className="w-full rounded border border-[#1e2d4d] bg-[#070b17] px-3 py-2 text-xs font-mono text-slate-100"
            >
              <option value="auto">Auto (prefer CUDA)</option>
              <option value="cuda">CUDA GPU</option>
              <option value="cpu">CPU</option>
            </select>
          </div>

          <button
            type="button"
            onClick={() => void handleSave()}
            className="inline-flex items-center gap-2 px-4 py-2 rounded bg-cyan-400 text-[#050811] text-xs font-semibold hover:bg-cyan-300 transition-colors cursor-pointer"
          >
            <Save className="w-3.5 h-3.5" />
            Save &amp; Re-probe Backend
          </button>
        </div>

        {/* Diagnostics */}
        <div className="lg:col-span-6 holo-panel rounded-lg p-5 space-y-3">
          <h2 className="font-display text-base font-semibold text-white">Runtime Diagnostics</h2>
          <div className="divide-y divide-[#1e2d4d]/60 text-xs font-mono">
            {[
              ['Node Gateway', health?.nodeServer || 'unknown'],
              ['Python FastAPI Service', health?.pythonServiceConnected ? 'Connected' : 'Offline'],
              ['Python Version', health?.pythonVersion || 'Unavailable'],
              ['PyTorch', health?.pytorchAvailable ? 'Installed' : 'Unavailable'],
              ['CUDA GPU', health?.gpuAvailable ? 'Available' : 'Unavailable'],
              ['Rasterio', health?.rasterioAvailable ? 'Installed' : 'Unavailable'],
              ['GDAL', health?.gdalAvailable ? 'Installed' : 'Unavailable'],
              ['Free Disk Space', health?.diskFreeGb != null ? `${health.diskFreeGb} GB` : 'Unknown'],
            ].map(([label, val]) => (
              <div key={label} className="py-2 flex items-center justify-between gap-4">
                <span className="text-slate-400">{label}</span>
                <span className="text-slate-100 truncate">{val}</span>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
