import { useState } from 'react';
import { ExternalLink, FolderSearch } from 'lucide-react';
import { api } from '../../services/api';
import type { DatasetEntry } from '../../types/platform';

interface DatasetManagerPageProps {
  datasets: DatasetEntry[];
  onRefresh: () => void;
}

export function DatasetManagerPage({ datasets, onRefresh }: DatasetManagerPageProps) {
  const [checkingId, setCheckingId] = useState<string | null>(null);
  const [paths, setPaths] = useState<Record<string, string>>({});
  const [message, setMessage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const handleVerify = async (ds: DatasetEntry) => {
    setCheckingId(ds.id);
    setMessage(null);
    setError(null);
    try {
      const res = await api.verifyDataset(ds.id, paths[ds.id] || ds.directoryPath);
      setMessage(
        `Verified ${ds.name}: found ${res.scan.fileCount} matching file(s) inside configured directory.`
      );
      onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Verification failed.');
    } finally {
      setCheckingId(null);
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="font-display text-2xl font-bold text-white">Dataset Manager</h1>
        <p className="text-sm text-slate-400 mt-1">
          Register and verify real remote sensing datasets. Large archives are never downloaded
          automatically without user confirmation, and datasets are never falsely marked installed.
        </p>
      </div>

      {message && (
        <div className="rounded border border-cyan-500/40 bg-cyan-500/10 px-4 py-3 text-xs text-cyan-200">
          {message}
        </div>
      )}
      {error && (
        <div className="rounded border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-xs text-rose-200">
          {error}
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {datasets.map((ds) => (
          <div key={ds.id} className="holo-panel rounded-lg p-5 space-y-4 flex flex-col">
            <div className="flex items-start justify-between gap-4">
              <div>
                <h2 className="font-display text-lg font-bold text-white">{ds.name}</h2>
                <p className="text-xs font-mono text-slate-400 mt-0.5">
                  {ds.source} · {ds.approxSize} · {ds.license}
                </p>
              </div>
              <a
                href={ds.downloadUrl}
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex items-center gap-1 text-xs font-mono text-cyan-300 hover:text-cyan-200 shrink-0"
              >
                Official Source
                <ExternalLink className="w-3 h-3" />
              </a>
            </div>

            <p className="text-sm text-slate-300 leading-relaxed">{ds.shortPurpose}</p>

            <div className="rounded border border-amber-500/30 bg-amber-500/8 p-3 text-xs text-amber-200 leading-relaxed">
              {ds.compatibilityNote}
            </div>

            <div className="grid grid-cols-3 gap-3 text-xs font-mono pt-1">
              <div>
                <span className="text-slate-500 block">Status</span>
                <span className={ds.downloadStatus === 'verified' ? 'text-emerald-400' : 'text-slate-300'}>
                  {ds.downloadStatus.replace('_', ' ')}
                </span>
              </div>
              <div>
                <span className="text-slate-500 block">Extraction</span>
                <span className="text-slate-300">{ds.extractionStatus.replace('_', ' ')}</span>
              </div>
              <div>
                <span className="text-slate-500 block">Files Found</span>
                <span className="text-cyan-300 tabular-nums">{ds.availableSamples}</span>
              </div>
            </div>

            <div className="mt-auto pt-3 border-t border-[#1e2d4d] flex flex-wrap gap-2">
              <input
                type="text"
                value={paths[ds.id] ?? ds.directoryPath}
                onChange={(e) => setPaths((prev) => ({ ...prev, [ds.id]: e.target.value }))}
                className="flex-1 min-w-[200px] rounded border border-[#1e2d4d] bg-[#070b17] px-3 py-1.5 text-xs font-mono text-slate-200"
              />
              <button
                type="button"
                disabled={checkingId === ds.id}
                onClick={() => void handleVerify(ds)}
                className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded border border-cyan-500/40 text-cyan-200 text-xs hover:bg-cyan-500/10 cursor-pointer whitespace-nowrap"
              >
                <FolderSearch className="w-3.5 h-3.5" />
                {checkingId === ds.id ? 'Scanning...' : 'Scan Directory'}
              </button>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
