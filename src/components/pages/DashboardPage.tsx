import { ArrowRight, Database, HardDrive, Layers, ShieldAlert } from 'lucide-react';
import { EarthGlobe3D } from '../three/EarthGlobe3D';
import { GeospatialMap } from '../maps/GeospatialMap';
import type { DashboardSummary, RouteId } from '../../types/platform';

interface DashboardPageProps {
  summary: DashboardSummary | null;
  loading: boolean;
  onNavigate: (route: RouteId) => void;
}

export function DashboardPage({ summary, loading, onNavigate }: DashboardPageProps) {
  if (loading && !summary) {
    return (
      <div className="space-y-6 animate-pulse">
        <div className="h-8 w-64 bg-[#0e1629] rounded" />
        <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
          {[1, 2, 3, 4].map((i) => (
            <div key={i} className="h-24 bg-[#0e1629] rounded-lg border border-[#1e2d4d]" />
          ))}
        </div>
      </div>
    );
  }

  const telemetryCards = [
    {
      label: 'Model Status',
      value: summary?.modelStatus || 'MODEL NOT TRAINED',
      tone: summary?.checkpointCount ? 'text-emerald-400' : 'text-amber-400',
    },
    {
      label: 'Dataset Status',
      value: summary?.datasetStatus || 'NO DATASET REGISTERED',
      tone: summary?.datasetStatus?.includes('REGISTERED') ? 'text-cyan-300' : 'text-slate-300',
    },
    {
      label: 'Validation Status',
      value: summary?.validationStatus || 'NOT EVALUATED',
      tone: summary?.validationStatus === 'REFERENCE VALIDATED' ? 'text-emerald-400' : 'text-slate-300',
    },
    {
      label: 'Uploaded Rasters',
      value: summary?.rasterCount ? `${summary.rasterCount} file(s)` : 'NO IMAGERY UPLOADED',
      tone: summary?.rasterCount ? 'text-cyan-300' : 'text-slate-300',
    },
    {
      label: 'Input Spatial Resolution',
      value: summary?.inputResolutionM != null ? `${summary.inputResolutionM} m` : 'Unavailable',
      tone: 'text-slate-100',
    },
    {
      label: 'Output Sampling Resolution',
      value: summary?.outputResolutionM != null ? `${summary.outputResolutionM} m` : 'No inference run',
      tone: 'text-slate-100',
    },
    {
      label: 'Processed Images',
      value: String(summary?.processedCount ?? 0),
      tone: 'text-slate-100',
    },
    {
      label: 'Last Job Duration',
      value:
        summary?.lastProcessingDurationMs != null
          ? `${(summary.lastProcessingDurationMs / 1000).toFixed(2)} s`
          : '—',
      tone: 'text-slate-100',
    },
  ];

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="font-display text-2xl font-bold text-white">
            Earth Observation Command Center
          </h1>
          <p className="text-sm text-slate-400 mt-1">
            Live backend telemetry sourced strictly from persisted rasters, datasets, checkpoints, and jobs.
          </p>
        </div>
        <div className="flex items-center gap-3 text-xs font-mono text-slate-400">
          <HardDrive className="w-3.5 h-3.5" />
          <span>
            Disk Free:{' '}
            <strong className="text-slate-200 tabular-nums">
              {summary?.health.diskFreeGb != null ? `${summary.health.diskFreeGb} GB` : 'Unknown'}
            </strong>
          </span>
        </div>
      </div>

      {/* Telemetry Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        {telemetryCards.map((card) => (
          <div key={card.label} className="holo-panel p-4 rounded-lg space-y-1.5">
            <div className="text-[11px] font-mono text-slate-400">{card.label}</div>
            <div className={`font-display text-sm font-semibold tabular-nums ${card.tone}`}>
              {card.value}
            </div>
          </div>
        ))}
      </div>

      {/* 3D Globe + MapLibre Split */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
        <div className="lg:col-span-6 holo-panel rounded-lg overflow-hidden flex flex-col">
          <div className="px-4 py-3 border-b border-[#1e2d4d] flex items-center justify-between">
            <span className="font-display text-sm font-semibold text-white">3D Orbital Command Globe</span>
            <span className="text-[11px] font-mono text-slate-400">Representative AOI Orbits</span>
          </div>
          <div className="flex-1 min-h-[360px]">
            <EarthGlobe3D height="360px" focusIndia interactive />
          </div>
        </div>

        <div className="lg:col-span-6 holo-panel rounded-lg overflow-hidden flex flex-col">
          <div className="px-4 py-3 border-b border-[#1e2d4d] flex items-center justify-between">
            <span className="font-display text-sm font-semibold text-white">Geospatial Footprint Map</span>
            <button
              type="button"
              onClick={() => onNavigate('upload')}
              className="text-xs font-mono text-cyan-300 hover:text-cyan-200 cursor-pointer"
            >
              Upload GeoTIFF
            </button>
          </div>
          <div className="p-3 flex-1">
            <GeospatialMap rasters={summary?.rasters || []} height="336px" />
          </div>
        </div>
      </div>

      {/* Quick Actions + Recent Jobs */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <div className="lg:col-span-5 holo-panel rounded-lg p-5 space-y-4">
          <h2 className="font-display text-base font-semibold text-white">Pipeline Quick Access</h2>
          <div className="space-y-2">
            {[
              { label: 'Register SEN2VENµS dataset pairs', route: 'datasets' as RouteId, icon: Database },
              { label: 'Inspect preprocessing stages', route: 'preprocessing' as RouteId, icon: Layers },
              { label: 'Review scientific trust limits', route: 'trust-layer' as RouteId, icon: ShieldAlert },
            ].map((item) => {
              const Icon = item.icon;
              return (
                <button
                  key={item.label}
                  type="button"
                  onClick={() => onNavigate(item.route)}
                  className="w-full flex items-center justify-between px-3.5 py-2.5 rounded border border-[#1e2d4d] hover:border-cyan-500/50 hover:bg-[#131d35]/60 transition-colors text-sm text-slate-200 cursor-pointer"
                >
                  <span className="flex items-center gap-2.5">
                    <Icon className="w-4 h-4 text-cyan-300" />
                    {item.label}
                  </span>
                  <ArrowRight className="w-3.5 h-3.5 text-slate-500" />
                </button>
              );
            })}
          </div>
        </div>

        <div className="lg:col-span-7 holo-panel rounded-lg p-5 space-y-4">
          <h2 className="font-display text-base font-semibold text-white">Recent Processing Jobs</h2>
          {!summary?.recentJobs?.length ? (
            <p className="text-sm text-slate-400 py-6 text-center border border-dashed border-[#1e2d4d] rounded">
              No processing jobs recorded yet. Upload a GeoTIFF or start a backend task.
            </p>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs font-mono">
                <thead className="text-slate-500 border-b border-[#1e2d4d]">
                  <tr>
                    <th className="py-2 pr-3 font-medium">Type</th>
                    <th className="py-2 pr-3 font-medium">Status</th>
                    <th className="py-2 pr-3 font-medium">Summary</th>
                    <th className="py-2 text-right font-medium">Duration</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#1e2d4d]/60">
                  {summary.recentJobs.map((job) => (
                    <tr key={job.id} className="hover:bg-[#131d35]/40">
                      <td className="py-2.5 pr-3 text-cyan-300">{job.type}</td>
                      <td className="py-2.5 pr-3 text-slate-200">{job.status}</td>
                      <td className="py-2.5 pr-3 text-slate-400 font-sans truncate max-w-xs">
                        {job.summary}
                      </td>
                      <td className="py-2.5 text-right tabular-nums text-slate-300">
                        {job.durationMs != null ? `${job.durationMs} ms` : '—'}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
