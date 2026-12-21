import { ShieldCheck } from 'lucide-react';
import type { InferenceRecord } from '../../types/platform';

interface TrustLayerPageProps {
  inferences: InferenceRecord[];
}

export function TrustLayerPage({ inferences }: TrustLayerPageProps) {
  const latest = inferences[0] || null;
  const m = latest?.metrics;

  const metricRows = [
    { label: 'PSNR (Peak Signal-to-Noise Ratio)', value: m?.psnrDb != null ? `${m.psnrDb.toFixed(2)} dB` : 'Not evaluated' },
    { label: 'SSIM (Structural Similarity)', value: m?.ssim != null ? m.ssim.toFixed(4) : 'Not evaluated' },
    { label: 'SAM (Spectral Angle Mapper)', value: m?.samDeg != null ? `${m.samDeg.toFixed(3)}°` : 'Not evaluated' },
    { label: 'ERGAS (Dimensionless Global Error)', value: m?.ergas != null ? m.ergas.toFixed(3) : 'Not evaluated' },
  ];

  return (
    <div className="space-y-6">
      <div>
        <h1 className="font-display text-2xl font-bold text-white">Trust &amp; Uncertainty Layer</h1>
        <p className="text-sm text-slate-400 mt-1">
          Every confidence classification is derived strictly from documented reconstruction residuals
          against co-registered reference imagery. Arbitrary confidence percentages are never generated.
        </p>
      </div>

      {/* Legend */}
      <div className="holo-panel rounded-lg p-5 space-y-3">
        <div className="flex items-center gap-2 text-cyan-300">
          <ShieldCheck className="w-4 h-4" />
          <h2 className="font-display text-base font-semibold text-white">Confidence Legend</h2>
        </div>
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3 text-xs font-mono">
          <div className="p-3 rounded border border-emerald-500/35 bg-emerald-500/8 text-emerald-200">
            Higher confidence · Residual &lt; 0.03
          </div>
          <div className="p-3 rounded border border-cyan-500/35 bg-cyan-500/8 text-cyan-200">
            Moderate confidence · 0.03 – 0.08
          </div>
          <div className="p-3 rounded border border-amber-500/35 bg-amber-500/8 text-amber-200">
            Lower confidence · Residual ≥ 0.08
          </div>
          <div className="p-3 rounded border border-[#2a406b] bg-[#070b17] text-slate-300">
            Not evaluated · No reference
          </div>
        </div>
      </div>

      {/* Validation Status */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <div className="lg:col-span-6 holo-panel rounded-lg p-5 space-y-4">
          <h2 className="font-display text-base font-semibold text-white">
            Reference-Based Validation Metrics
          </h2>
          {!m?.referenceAvailable && (
            <div className="rounded border border-amber-500/35 bg-amber-500/8 p-3 text-xs text-amber-200">
              Reference-based validation is unavailable because no inference run with a co-registered
              high-resolution reference raster has completed yet.
            </div>
          )}
          <div className="divide-y divide-[#1e2d4d]/60">
            {metricRows.map((row) => (
              <div key={row.label} className="py-3 flex items-center justify-between text-xs font-mono">
                <span className="text-slate-400 font-sans">{row.label}</span>
                <span className="tabular-nums text-slate-100">{row.value}</span>
              </div>
            ))}
          </div>
          <p className="text-[11px] text-slate-500">
            PSNR and SSIM alone are not treated as proof of geographic correctness; spectral angle (SAM)
            and ERGAS verify radiometric preservation across Sentinel-2 bands.
          </p>
        </div>

        <div className="lg:col-span-6 holo-panel rounded-lg p-5 space-y-4">
          <h2 className="font-display text-base font-semibold text-white">
            Pixel Uncertainty Distribution
          </h2>
          {latest?.trustSummary ? (
            <div className="space-y-3 text-xs font-mono">
              <p className="text-slate-400 font-sans">Method: {latest.trustSummary.method}</p>
              <div className="space-y-2">
                <div className="flex justify-between">
                  <span className="text-emerald-300">Higher Confidence</span>
                  <span className="tabular-nums">
                    {latest.trustSummary.highConfidencePct != null
                      ? `${latest.trustSummary.highConfidencePct}%`
                      : '—'}
                  </span>
                </div>
                <div className="flex justify-between">
                  <span className="text-cyan-300">Moderate Confidence</span>
                  <span className="tabular-nums">
                    {latest.trustSummary.moderateConfidencePct != null
                      ? `${latest.trustSummary.moderateConfidencePct}%`
                      : '—'}
                  </span>
                </div>
                <div className="flex justify-between">
                  <span className="text-amber-300">Lower Confidence</span>
                  <span className="tabular-nums">
                    {latest.trustSummary.lowerConfidencePct != null
                      ? `${latest.trustSummary.lowerConfidencePct}%`
                      : '—'}
                  </span>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-400">Not Evaluated</span>
                  <span className="tabular-nums">{latest.trustSummary.notEvaluatedPct}%</span>
                </div>
              </div>
              {latest.trustHeatmapUrl && (
                <div className="pt-3 space-y-1.5">
                  <div className="text-[11px] text-slate-400">Per-Pixel Residual Trust Map</div>
                  <img
                    src={latest.trustHeatmapUrl}
                    alt="Computed L1 residual uncertainty heatmap"
                    referrerPolicy="no-referrer"
                    className="w-full max-h-48 object-contain rounded border border-[#1e2d4d] bg-[#050811]"
                  />
                </div>
              )}
            </div>
          ) : (
            <div className="py-10 text-center text-sm text-slate-400 border border-dashed border-[#1e2d4d] rounded">
              100% Not Evaluated — run inference with a co-registered reference image to generate residual
              uncertainty statistics.
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
