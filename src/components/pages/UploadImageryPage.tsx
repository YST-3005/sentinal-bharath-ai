import { useRef, useState, type DragEvent } from 'react';
import { AlertCircle, CheckCircle2, FileUp, Trash2 } from 'lucide-react';
import { api } from '../../services/api';
import { GeospatialMap } from '../maps/GeospatialMap';
import type { UploadedRaster } from '../../types/platform';

interface UploadImageryPageProps {
  rasters: UploadedRaster[];
  onRefresh: () => void;
}

const ACCEPTED = ['.tif', '.tiff', '.jp2', '.j2k'];

export function UploadImageryPage({ rasters, onRefresh }: UploadImageryPageProps) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [dragging, setDragging] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [progress, setProgress] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [successMsg, setSuccessMsg] = useState<string | null>(null);

  const handleFile = async (file: File) => {
    setError(null);
    setSuccessMsg(null);
    const lower = file.name.toLowerCase();
    if (!ACCEPTED.some((ext) => lower.endsWith(ext))) {
      setError('Unsupported format. Upload GeoTIFF (.tif, .tiff), JP2 (.jp2), or J2K (.j2k).');
      return;
    }
    if (file.size > 150 * 1024 * 1024) {
      setError('File exceeds 150 MB upload limit.');
      return;
    }

    setUploading(true);
    setProgress(0);
    try {
      const res = await api.uploadRaster(file, setProgress);
      setSuccessMsg(
        `Uploaded ${res.raster.originalFilename} · metadata extracted via ${res.raster.metadataSource}.`
      );
      onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Upload failed.');
    } finally {
      setUploading(false);
    }
  };

  const onDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragging(false);
    const f = e.dataTransfer.files?.[0];
    if (f) void handleFile(f);
  };

  const handleDelete = async (id: string) => {
    setError(null);
    try {
      await api.deleteRaster(id);
      onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Delete failed.');
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="font-display text-2xl font-bold text-white">Upload Satellite Imagery</h1>
        <p className="text-sm text-slate-400 mt-1">
          Accepts GeoTIFF (.tif, .tiff), JP2, and J2K rasters. Reads actual spatial resolution, CRS,
          bounds, bands, and data type directly from file metadata.
        </p>
      </div>

      {/* Dropzone */}
      <div
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={onDrop}
        className={`rounded-lg border-2 border-dashed p-10 text-center transition-colors ${
          dragging ? 'border-cyan-400 bg-cyan-500/10' : 'border-[#2a406b] bg-[#070b17]'
        }`}
      >
        <FileUp className="w-8 h-8 text-cyan-300 mx-auto mb-3" />
        <p className="text-sm font-medium text-slate-200">
          Drag and drop Sentinel-2 L2A GeoTIFF or JP2 imagery here
        </p>
        <p className="text-xs font-mono text-slate-500 mt-1">
          Supported: .tif, .tiff, .jp2, .j2k · Maximum 150 MB
        </p>
        <div className="mt-5">
          <input
            ref={inputRef}
            type="file"
            accept=".tif,.tiff,.jp2,.j2k"
            className="hidden"
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) void handleFile(f);
            }}
          />
          <button
            type="button"
            disabled={uploading}
            onClick={() => inputRef.current?.click()}
            className="px-5 py-2 rounded bg-cyan-400 text-[#050811] text-xs font-semibold hover:bg-cyan-300 transition-colors cursor-pointer disabled:opacity-50"
          >
            {uploading ? `Uploading ${progress}%` : 'Browse Raster File'}
          </button>
        </div>
        {uploading && (
          <div className="max-w-sm mx-auto mt-4 h-1.5 bg-[#1e2d4d] rounded overflow-hidden">
            <div className="h-full bg-cyan-400 transition-all" style={{ width: `${progress}%` }} />
          </div>
        )}
      </div>

      {error && (
        <div className="flex items-start gap-2.5 rounded-lg border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-xs text-rose-200">
          <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
          <span>{error}</span>
        </div>
      )}

      {successMsg && (
        <div className="flex items-start gap-2.5 rounded-lg border border-emerald-500/40 bg-emerald-500/10 px-4 py-3 text-xs text-emerald-200">
          <CheckCircle2 className="w-4 h-4 shrink-0 mt-0.5" />
          <span>{successMsg}</span>
        </div>
      )}

      {/* MapLibre Footprint View */}
      <GeospatialMap rasters={rasters} height="300px" />

      {/* Raster Metadata History */}
      <div className="holo-panel rounded-lg overflow-hidden">
        <div className="px-5 py-3.5 border-b border-[#1e2d4d]">
          <h2 className="font-display text-base font-semibold text-white">
            Uploaded Raster Registry ({rasters.length})
          </h2>
        </div>

        {rasters.length === 0 ? (
          <div className="p-8 text-center text-sm text-slate-400">
            NO IMAGERY UPLOADED — upload a real GeoTIFF or JP2 scene above to inspect its metadata.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs font-mono">
              <thead className="text-slate-500 border-b border-[#1e2d4d] bg-[#070b17]">
                <tr>
                  <th className="py-2.5 px-4 font-medium">Filename</th>
                  <th className="py-2.5 px-3 font-medium">Dimensions</th>
                  <th className="py-2.5 px-3 font-medium">Bands</th>
                  <th className="py-2.5 px-3 font-medium">CRS</th>
                  <th className="py-2.5 px-3 font-medium">Est. GSD</th>
                  <th className="py-2.5 px-3 font-medium">Data Type</th>
                  <th className="py-2.5 px-3 font-medium">Parser</th>
                  <th className="py-2.5 px-4 text-right font-medium">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#1e2d4d]/60">
                {rasters.map((r) => (
                  <tr key={r.id} className="hover:bg-[#131d35]/40">
                    <td className="py-3 px-4 text-slate-100 max-w-[200px] truncate">
                      <div>{r.originalFilename}</div>
                      {r.warnings.length > 0 && (
                        <div className="text-[10px] font-sans text-amber-300 mt-0.5 truncate">
                          {r.warnings[0]}
                        </div>
                      )}
                    </td>
                    <td className="py-3 px-3 tabular-nums text-slate-300">
                      {r.width && r.height ? `${r.width}×${r.height}` : '—'}
                    </td>
                    <td className="py-3 px-3 tabular-nums text-slate-300">{r.bandCount ?? '—'}</td>
                    <td className="py-3 px-3 text-cyan-300">{r.crs || 'Missing'}</td>
                    <td className="py-3 px-3 tabular-nums text-slate-200">
                      {r.estimatedGsdMeters != null ? `${r.estimatedGsdMeters} m` : '—'}
                    </td>
                    <td className="py-3 px-3 text-slate-300">{r.dataType || '—'}</td>
                    <td className="py-3 px-3 text-slate-400">{r.metadataSource}</td>
                    <td className="py-3 px-4 text-right">
                      <button
                        type="button"
                        aria-label={`Delete ${r.originalFilename}`}
                        onClick={() => void handleDelete(r.id)}
                        className="p-1.5 rounded border border-[#1e2d4d] text-slate-400 hover:text-rose-300 hover:border-rose-500/50 cursor-pointer"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
