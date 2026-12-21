import { useState } from 'react';
import { AlertCircle, Sparkles } from 'lucide-react';
import { api } from '../../services/api';
import { ComparisonSlider } from '../visuals/ComparisonSlider';
import type { InferenceRecord, ModelCheckpoint, UploadedRaster } from '../../types/platform';

interface SuperResolutionPageProps {
  rasters: UploadedRaster[];
  checkpoints: ModelCheckpoint[];
  inferences: InferenceRecord[];
  onRefresh: () => void;
}

export function SuperResolutionPage({
  rasters,
  checkpoints,
  inferences,
  onRefresh,
}: SuperResolutionPageProps) {
  const [rasterFilename, setRasterFilename] = useState(rasters[0]?.storedFilename || '');
  const [checkpointId, setCheckpointId] = useState(checkpoints[0]?.id || '');
  const [referenceFilename, setReferenceFilename] = useState('');
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const latest = inferences[0] || null;
  const selectedRaster = rasters.find((r) => r.storedFilename === rasterFilename);

  const handleRun = async () => {
    setError(null);
    if (!rasterFilename || !checkpointId) {
      setError('Select both an uploaded raster and a trained model checkpoint.');
      return;
    }
    setRunning(true);
    try {
      await api.runInference({
        rasterFilename,
        checkpointId,
        referenceFilename: referenceFilename || undefined,
      });
      onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Inference failed.');
    } finally {
      setRunning(false);
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="font-display text-2xl font-bold text-white">Super Resolution Inference</h1>
        <p className="text-sm text-slate-400 mt-1">
          Patch-based PyTorch EDSR inference preserving geospatial CRS and affine transform. Bicubic
          interpolation is never substituted for trained model inference.
        </p>
      </div>

      {/* Explicit 4-part Resolution Distinction */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="holo-panel p-4 rounded-lg space-y-1">
          <div className="text-[11px] font-mono text-slate-400">Native Observed Resolution</div>
          <div className="font-display text-lg font-semibold text-white tabular-nums">
            {selectedRaster?.estimatedGsdMeters != null
              ? `${selectedRaster.estimatedGsdMeters} m`
              : 'Read on upload'}
          </div>
        </div>
        <div className="holo-panel p-4 rounded-lg space-y-1">
          <div className="text-[11px] font-mono text-slate-400">Training Reference Resolution</div>
          <div className="font-display text-lg font-semibold text-cyan-300 tabular-nums">
            {latest?.trainingRefResolutionM != null
              ? `${latest.trainingRefResolutionM} m`
              : '5.0 m (SEN2VENµS)'}
          </div>
        </div>
        <div className="holo-panel p-4 rounded-lg space-y-1">
          <div className="text-[11px] font-mono text-slate-400">Model Output Sampling</div>
          <div className="font-display text-lg font-semibold text-slate-100 tabular-nums">
            {latest?.outputSamplingResolutionM != null
              ? `${latest.outputSamplingResolutionM} m`
              : 'Not generated'}
          </div>
        </div>
        <div className="holo-panel p-4 rounded-lg space-y-1">
          <div className="text-[11px] font-mono text-slate-400">Validated Effective Detail</div>
          <div className="font-display text-sm font-semibold text-amber-400 leading-snug pt-0.5">
            {latest?.validatedEffectiveDetail || 'Not yet validated against < 4 m ground truth'}
          </div>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <div className="lg:col-span-4 holo-panel rounded-lg p-5 space-y-4">
          <h2 className="font-display text-base font-semibold text-white">Run Trained Checkpoint</h2>

          <div className="space-y-1.5">
            <label className="text-xs font-mono text-slate-400">Input Raster</label>
            <select
              value={rasterFilename}
              onChange={(e) => setRasterFilename(e.target.value)}
              className="w-full rounded border border-[#1e2d4d] bg-[#070b17] px-3 py-2 text-sm text-slate-100"
            >
              <option value="">Select raster...</option>
              {rasters.map((r) => (
                <option key={r.id} value={r.storedFilename}>
                  {r.originalFilename}
                </option>
              ))}
            </select>
          </div>

          <div className="space-y-1.5">
            <label className="text-xs font-mono text-slate-400">Trained Checkpoint</label>
            <select
              value={checkpointId}
              onChange={(e) => setCheckpointId(e.target.value)}
              className="w-full rounded border border-[#1e2d4d] bg-[#070b17] px-3 py-2 text-sm text-slate-100"
            >
              <option value="">
                {checkpoints.length === 0 ? 'MODEL NOT TRAINED' : 'Select checkpoint...'}
              </option>
              {checkpoints.map((c) => (
                <option key={c.id} value={c.id}>
                  {c.filename} (×{c.scale})
                </option>
              ))}
            </select>
          </div>

          <div className="space-y-1.5">
            <label className="text-xs font-mono text-slate-400">
              Optional Co-Registered Reference (for validation)
            </label>
            <select
              value={referenceFilename}
              onChange={(e) => setReferenceFilename(e.target.value)}
              className="w-full rounded border border-[#1e2d4d] bg-[#070b17] px-3 py-2 text-sm text-slate-100"
            >
              <option value="">None (reference unavailable)</option>
              {rasters.map((r) => (
                <option key={r.id} value={r.storedFilename}>
                  {r.originalFilename}
                </option>
              ))}
            </select>
          </div>

          <button
            type="button"
            disabled={running}
            onClick={() => void handleRun()}
            className="w-full inline-flex items-center justify-center gap-2 px-4 py-2.5 rounded bg-cyan-400 text-[#050811] text-sm font-semibold hover:bg-cyan-300 transition-colors cursor-pointer disabled:opacity-50"
          >
            <Sparkles className="w-4 h-4" />
            {running ? 'Running Inference...' : 'Run Super Resolution'}
          </button>

          {error && (
            <div className="flex items-start gap-2 rounded border border-rose-500/40 bg-rose-500/10 p-3 text-xs text-rose-200">
              <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
              <span>{error}</span>
            </div>
          )}
        </div>

        <div className="lg:col-span-8 holo-panel rounded-lg p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="font-display text-base font-semibold text-white">
              Original vs. Enhanced Comparison
            </h2>
            {latest?.outputFilename && (
              <a
                href={`/api/outputs/${encodeURIComponent(latest.outputFilename)}`}
                className="text-xs font-mono text-cyan-300 hover:text-cyan-200 underline"
              >
                Download Enhanced GeoTIFF
              </a>
            )}
          </div>
          <ComparisonSlider
            leftImageUrl={latest?.originalPreviewUrl}
            rightImageUrl={latest?.previewUrl}
            leftLabel="Original Input"
            rightLabel="EDSR Enhanced Output"
          />
        </div>
      </div>
    </div>
  );
}
