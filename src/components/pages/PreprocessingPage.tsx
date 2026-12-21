import { useState } from 'react';
import { AlertCircle, CheckCircle2, Play } from 'lucide-react';
import { Pipeline3D } from '../three/Pipeline3D';
import { api } from '../../services/api';
import type { ProcessingJob, UploadedRaster } from '../../types/platform';

interface PreprocessingPageProps {
  rasters: UploadedRaster[];
  onRefresh: () => void;
}

const STAGES = [
  'File validation',
  'Raster metadata extraction',
  'CRS validation',
  'Band selection',
  'Surface reflectance normalization',
  'NoData and cloud-mask handling',
  'Spatial alignment',
  'Image tiling',
  'Patch generation',
  'Model input preparation',
];

export function PreprocessingPage({ rasters, onRefresh }: PreprocessingPageProps) {
  const [selectedRasterId, setSelectedRasterId] = useState(rasters[0]?.id || '');
  const [patchSize, setPatchSize] = useState(128);
  const [normalize, setNormalize] = useState(true);
  const [active3dStage, setActive3dStage] = useState(0);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [job, setJob] = useState<ProcessingJob | null>(null);

  const handleRun = async () => {
    setError(null);
    if (!selectedRasterId) {
      setError('Select an uploaded raster first.');
      return;
    }
    setRunning(true);
    setActive3dStage(3);
    try {
      const result = await api.runPreprocess({
        rasterId: selectedRasterId,
        patchSize,
        normalize,
      });
      setJob(result);
      setActive3dStage(6);
      onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Preprocessing failed.');
      setActive3dStage(0);
    } finally {
      setRunning(false);
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="font-display text-2xl font-bold text-white">Geospatial Preprocessing Pipeline</h1>
        <p className="text-sm text-slate-400 mt-1">
          Rasterio, GDAL, NumPy, and OpenCV preprocessing preparing surface reflectance tensors for PyTorch EDSR.
        </p>
      </div>

      <Pipeline3D activeIndex={active3dStage} />

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <div className="lg:col-span-5 holo-panel rounded-lg p-5 space-y-4">
          <h2 className="font-display text-base font-semibold text-white">Configure Run</h2>

          <div className="space-y-1.5">
            <label className="text-xs font-mono text-slate-400">Input Raster</label>
            <select
              value={selectedRasterId}
              onChange={(e) => setSelectedRasterId(e.target.value)}
              className="w-full rounded border border-[#1e2d4d] bg-[#070b17] px-3 py-2 text-sm text-slate-100 outline-none focus:border-cyan-400"
            >
              <option value="">Select uploaded raster...</option>
              {rasters.map((r) => (
                <option key={r.id} value={r.id}>
                  {r.originalFilename} ({r.crs || 'No CRS'})
                </option>
              ))}
            </select>
          </div>

          <div className="space-y-1.5">
            <label className="text-xs font-mono text-slate-400">Tile / Patch Size (px)</label>
            <select
              value={patchSize}
              onChange={(e) => setPatchSize(Number(e.target.value))}
              className="w-full rounded border border-[#1e2d4d] bg-[#070b17] px-3 py-2 text-sm font-mono text-slate-100 outline-none focus:border-cyan-400"
            >
              <option value={64}>64 × 64</option>
              <option value={128}>128 × 128</option>
              <option value={256}>256 × 256</option>
            </select>
          </div>

          <label className="flex items-center gap-2.5 text-sm text-slate-300 cursor-pointer">
            <input
              type="checkbox"
              checked={normalize}
              onChange={(e) => setNormalize(e.target.checked)}
              className="accent-cyan-400"
            />
            Apply Sentinel-2 surface reflectance normalization (/ 10000)
          </label>

          <button
            type="button"
            disabled={running || rasters.length === 0}
            onClick={() => void handleRun()}
            className="w-full inline-flex items-center justify-center gap-2 px-4 py-2.5 rounded bg-cyan-400 text-[#050811] text-sm font-semibold hover:bg-cyan-300 transition-colors cursor-pointer disabled:opacity-50"
          >
            <Play className="w-4 h-4" />
            {running ? 'Running Rasterio Pipeline...' : 'Run Preprocessing'}
          </button>

          {error && (
            <div className="flex items-start gap-2 rounded border border-rose-500/40 bg-rose-500/10 p-3 text-xs text-rose-200">
              <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
              <span>{error}</span>
            </div>
          )}
        </div>

        <div className="lg:col-span-7 holo-panel rounded-lg p-5 space-y-3">
          <h2 className="font-display text-base font-semibold text-white">Pipeline Stage Status</h2>
          <div className="divide-y divide-[#1e2d4d]/60">
            {STAGES.map((stage, idx) => {
              const matched = job?.stages?.find((s) => s.stage === stage);
              return (
                <div key={stage} className="py-2.5 flex items-center justify-between gap-4 text-xs">
                  <div className="flex items-center gap-3">
                    <span className="font-mono text-slate-500 tabular-nums w-5">
                      {String(idx + 1).padStart(2, '0')}
                    </span>
                    <span className="text-slate-200">{stage}</span>
                  </div>
                  <div className="flex items-center gap-2 font-mono">
                    {matched?.status === 'completed' ? (
                      <span className="inline-flex items-center gap-1 text-emerald-400">
                        <CheckCircle2 className="w-3.5 h-3.5" />
                        {matched.detail}
                      </span>
                    ) : (
                      <span className="text-slate-500">{matched?.status || 'Pending backend run'}</span>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </div>
    </div>
  );
}
