import { useState } from 'react';
import { ScanEye, ZoomIn, ZoomOut } from 'lucide-react';

interface ComparisonSliderProps {
  leftImageUrl?: string | null;
  rightImageUrl?: string | null;
  leftLabel: string;
  rightLabel: string;
  emptyMessage?: string;
}

export function ComparisonSlider({
  leftImageUrl,
  rightImageUrl,
  leftLabel,
  rightLabel,
  emptyMessage = 'No trained super-resolution output generated yet. Train an EDSR checkpoint on SEN2VENµS pairs and run inference on an uploaded GeoTIFF to enable pixel-aligned comparison.',
}: ComparisonSliderProps) {
  const [sliderPos, setSliderPos] = useState(50);
  const [zoom, setZoom] = useState(1);
  const [lensActive, setLensActive] = useState(false);

  const hasBoth = Boolean(leftImageUrl && rightImageUrl);

  if (!hasBoth) {
    return (
      <div className="rounded-lg border border-[#1e2d4d] bg-[#070b17] p-8 flex flex-col items-center justify-center text-center min-h-[280px]">
        <ScanEye className="w-8 h-8 text-slate-500 mb-3" />
        <p className="text-sm font-medium text-slate-200 max-w-md">{emptyMessage}</p>
        <p className="text-xs font-mono text-slate-500 mt-2">
          Bicubic upsampling is never substituted for trained AI inference.
        </p>
      </div>
    );
  }

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs font-mono text-slate-300">
        <span>
          {leftLabel} <span className="text-slate-600">·</span> {rightLabel}
        </span>
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => setLensActive((v) => !v)}
            className={`px-2.5 py-1 rounded border text-xs transition-colors whitespace-nowrap ${
              lensActive
                ? 'border-cyan-400 bg-cyan-500/15 text-cyan-200'
                : 'border-[#1e2d4d] text-slate-300 hover:border-cyan-500/50'
            }`}
          >
            {lensActive ? 'Laser Guide On' : 'Laser Guide Off'}
          </button>
          <button
            type="button"
            aria-label="Zoom out"
            onClick={() => setZoom((z) => Math.max(1, Number((z - 0.25).toFixed(2))))}
            className="p-1.5 rounded border border-[#1e2d4d] hover:border-cyan-500/50"
          >
            <ZoomOut className="w-3.5 h-3.5" />
          </button>
          <span className="tabular-nums w-10 text-center">{zoom.toFixed(2)}×</span>
          <button
            type="button"
            aria-label="Zoom in"
            onClick={() => setZoom((z) => Math.min(3, Number((z + 0.25).toFixed(2))))}
            className="p-1.5 rounded border border-[#1e2d4d] hover:border-cyan-500/50"
          >
            <ZoomIn className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      <div className="relative w-full h-80 overflow-hidden rounded-lg border border-[#1e2d4d] bg-[#050811] select-none">
        <img
          src={rightImageUrl!}
          alt={rightLabel}
          referrerPolicy="no-referrer"
          className="absolute inset-0 w-full h-full object-cover"
          style={{ transform: `scale(${zoom})` }}
        />
        <div
          className="absolute inset-0 overflow-hidden"
          style={{ clipPath: `inset(0 ${100 - sliderPos}% 0 0)` }}
        >
          <img
            src={leftImageUrl!}
            alt={leftLabel}
            referrerPolicy="no-referrer"
            className="w-full h-full object-cover"
            style={{ transform: `scale(${zoom})` }}
          />
        </div>

        <div
          className="absolute top-0 bottom-0 w-0.5 bg-cyan-400 pointer-events-none"
          style={{ left: `${sliderPos}%`, boxShadow: lensActive ? '0 0 14px rgba(34,211,238,0.9)' : 'none' }}
        />

        <input
          type="range"
          min={0}
          max={100}
          value={sliderPos}
          onChange={(e) => setSliderPos(Number(e.target.value))}
          aria-label="Compare original and enhanced imagery"
          className="absolute inset-0 w-full h-full opacity-0 cursor-ew-resize"
        />
      </div>
    </div>
  );
}
