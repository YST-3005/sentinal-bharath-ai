import { useState } from 'react';
import { AlertCircle, Play } from 'lucide-react';
import { api } from '../../services/api';
import { GeospatialMap } from '../maps/GeospatialMap';
import type { AnalysisResult, UploadedRaster } from '../../types/platform';

interface DomainAnalysisPageProps {
  module: 'agriculture' | 'urban' | 'disaster' | 'change-detection';
  rasters: UploadedRaster[];
  analyses: AnalysisResult[];
  onRefresh: () => void;
}

const MODULE_META: Record<
  DomainAnalysisPageProps['module'],
  { title: string; subtitle: string; algorithm: string; disclaimer: string }
> = {
  agriculture: {
    title: 'Agriculture Intelligence',
    subtitle: 'NDVI spectral vegetation index mapping, parcel inspection, and area estimation on uploaded multispectral scenes.',
    algorithm: 'NDVI = (NIR - Red) / (NIR + Red) thresholded over Band 4 / Band 3',
    disclaimer: 'Does not invent crop-health scores or claim crop species classification without a trained, validated classifier.',
  },
  urban: {
    title: 'Urban Analysis',
    subtitle: 'Building footprint and road network mapping workflows designed for SpaceNet-compatible downstream models.',
    algorithm: 'Downstream segmentation model required (fake detections disabled)',
    disclaimer: 'SpaceNet labels are never treated as paired Sentinel-2 super-resolution ground truth without verified co-registration.',
  },
  disaster: {
    title: 'Disaster Assessment',
    subtitle: 'Pre-event and post-event water extent mapping via NDWI spectral differencing.',
    algorithm: 'NDWI = (Green - NIR) / (Green + NIR) over Band 2 / Band 4',
    disclaimer: 'No flood prediction is claimed from super-resolution alone. No risk values or affected areas are fabricated.',
  },
  'change-detection': {
    title: 'Multi-Temporal Change Detection',
    subtitle: 'Co-registered Date A vs. Date B spectral differencing with artifact caution.',
    algorithm: 'Normalized per-pixel L1 spectral difference between Date A and Date B rasters',
    disclaimer: 'Inspect cloud masks and atmospheric correction to separate real landscape change from reconstruction artifacts.',
  },
};

export function DomainAnalysisPage({
  module,
  rasters,
  analyses,
  onRefresh,
}: DomainAnalysisPageProps) {
  const meta = MODULE_META[module];
  const [rasterFilename, setRasterFilename] = useState(rasters[0]?.storedFilename || '');
  const [secondaryFilename, setSecondaryFilename] = useState(rasters[1]?.storedFilename || '');
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const moduleHistory = analyses.filter((a) => a.module === module);
  const latest = moduleHistory[0] || null;

  const handleRun = async () => {
    setError(null);
    if (!rasterFilename) {
      setError('Select an uploaded raster first.');
      return;
    }
    if (module === 'change-detection' && !secondaryFilename) {
      setError('Select both Date A and Date B rasters for multi-temporal comparison.');
      return;
    }
    setRunning(true);
    try {
      await api.runAnalysis(module, {
        rasterFilename,
        secondaryRasterFilename: module === 'change-detection' ? secondaryFilename : undefined,
      });
      onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Analysis failed.');
    } finally {
      setRunning(false);
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="font-display text-2xl font-bold text-white">{meta.title}</h1>
        <p className="text-sm text-slate-400 mt-1">{meta.subtitle}</p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <div className="lg:col-span-4 holo-panel rounded-lg p-5 space-y-4">
          <h2 className="font-display text-base font-semibold text-white">Analysis Parameters</h2>
          <p className="text-xs font-mono text-cyan-300">{meta.algorithm}</p>

          <div className="space-y-1.5">
            <label className="text-xs font-mono text-slate-400">
              {module === 'change-detection' ? 'Date A Raster' : 'Input Raster'}
            </label>
            <select
              value={rasterFilename}
              onChange={(e) => setRasterFilename(e.target.value)}
              className="w-full rounded border border-[#1e2d4d] bg-[#070b17] px-3 py-2 text-sm text-slate-100"
            >
              <option value="">Select uploaded raster...</option>
              {rasters.map((r) => (
                <option key={r.id} value={r.storedFilename}>
                  {r.originalFilename}
                </option>
              ))}
            </select>
          </div>

          {module === 'change-detection' && (
            <div className="space-y-1.5">
              <label className="text-xs font-mono text-slate-400">Date B Raster</label>
              <select
                value={secondaryFilename}
                onChange={(e) => setSecondaryFilename(e.target.value)}
                className="w-full rounded border border-[#1e2d4d] bg-[#070b17] px-3 py-2 text-sm text-slate-100"
              >
                <option value="">Select secondary raster...</option>
                {rasters.map((r) => (
                  <option key={r.id} value={r.storedFilename}>
                    {r.originalFilename}
                  </option>
                ))}
              </select>
            </div>
          )}

          <button
            type="button"
            disabled={running}
            onClick={() => void handleRun()}
            className="w-full inline-flex items-center justify-center gap-2 px-4 py-2.5 rounded bg-cyan-400 text-[#050811] text-sm font-semibold hover:bg-cyan-300 transition-colors cursor-pointer disabled:opacity-50"
          >
            <Play className="w-4 h-4" />
            {running ? 'Running Algorithm...' : `Run ${meta.title}`}
          </button>

          <p className="text-[11px] text-slate-500 leading-relaxed">{meta.disclaimer}</p>

          {error && (
            <div className="flex items-start gap-2 rounded border border-rose-500/40 bg-rose-500/10 p-3 text-xs text-rose-200">
              <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
              <span>{error}</span>
            </div>
          )}
        </div>

        <div className="lg:col-span-8 space-y-5">
          <GeospatialMap rasters={rasters} height="300px" />

          <div className="holo-panel rounded-lg p-5 space-y-3">
            <h2 className="font-display text-base font-semibold text-white">Computed Output</h2>
            {!latest ? (
              <p className="text-sm text-slate-400 py-6 text-center border border-dashed border-[#1e2d4d] rounded">
                No computed results yet for {meta.title}. Upload real imagery and run with the Python
                Rasterio service connected.
              </p>
            ) : (
              <div className="space-y-3 text-xs font-mono">
                <div className="text-slate-400">
                  Algorithm: <span className="text-slate-100">{latest.algorithm}</span>
                </div>
                <div className="grid grid-cols-2 sm:grid-cols-3 gap-3">
                  {Object.entries(latest.metrics).map(([k, v]) => (
                    <div key={k} className="p-3 rounded border border-[#1e2d4d] bg-[#070b17]">
                      <div className="text-slate-500 text-[11px]">{k}</div>
                      <div className="text-sm text-cyan-300 tabular-nums mt-1">
                        {v !== null && v !== undefined ? String(v) : 'Unavailable'}
                      </div>
                    </div>
                  ))}
                </div>
                {latest.warning && <p className="text-amber-300 font-sans">{latest.warning}</p>}
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
