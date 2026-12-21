import { Download, FileText } from 'lucide-react';
import { jsPDF } from 'jspdf';
import type {
  AnalysisResult,
  DashboardSummary,
  InferenceRecord,
  ModelCheckpoint,
  UploadedRaster,
} from '../../types/platform';

interface ReportsPageProps {
  summary: DashboardSummary | null;
  rasters: UploadedRaster[];
  checkpoints: ModelCheckpoint[];
  inferences: InferenceRecord[];
  analyses: AnalysisResult[];
}

export function ReportsPage({
  summary,
  rasters,
  checkpoints,
  inferences,
  analyses,
}: ReportsPageProps) {
  const handleDownloadPdf = () => {
    const doc = new jsPDF({ unit: 'pt', format: 'a4' });
    let y = 48;

    const writeLine = (text: string, size = 10, bold = false) => {
      if (y > 770) {
        doc.addPage();
        y = 48;
      }
      doc.setFont('helvetica', bold ? 'bold' : 'normal');
      doc.setFontSize(size);
      const lines = doc.splitTextToSize(text, 500);
      doc.text(lines, 48, y);
      y += lines.length * (size + 4) + 2;
    };

    writeLine('SENTINEL BHARAT AI — GEOSPATIAL REPORT', 16, true);
    writeLine('SIH26142 · Team CTRL+NEW · Trust-Aware Satellite Super-Resolution', 10);
    writeLine(`Generated: ${new Date().toISOString()}`, 9);
    y += 10;

    writeLine('1. System & Model Status', 12, true);
    writeLine(`Model Status: ${summary?.modelStatus || 'MODEL NOT TRAINED'}`);
    writeLine(`Dataset Status: ${summary?.datasetStatus || 'NO DATASET REGISTERED'}`);
    writeLine(`Validation Status: ${summary?.validationStatus || 'NOT EVALUATED'}`);
    writeLine(`Python ML Backend Connected: ${summary?.health.pythonServiceConnected ? 'Yes' : 'No'}`);
    y += 8;

    writeLine(`2. Uploaded Imagery (${rasters.length})`, 12, true);
    if (rasters.length === 0) {
      writeLine('No satellite rasters uploaded.');
    } else {
      rasters.forEach((r) => {
        writeLine(
          `- ${r.originalFilename} | ${r.width ?? '?'}x${r.height ?? '?'} | ${r.bandCount ?? '?'} bands | CRS: ${r.crs || 'Missing'} | Est. GSD: ${r.estimatedGsdMeters ?? 'N/A'} m`
        );
      });
    }
    y += 8;

    writeLine(`3. Trained Checkpoints (${checkpoints.length})`, 12, true);
    if (checkpoints.length === 0) {
      writeLine('No trained model checkpoints found on disk.');
    } else {
      checkpoints.forEach((c) => {
        writeLine(
          `- ${c.filename} | ${c.architecture} x${c.scale} | Epochs: ${c.epochsTrained} | Val PSNR: ${c.valPsnr ?? 'N/A'}`
        );
      });
    }
    y += 8;

    writeLine(`4. Super-Resolution Inference & Validation (${inferences.length})`, 12, true);
    if (inferences.length === 0) {
      writeLine('No super-resolution inference jobs recorded.');
    } else {
      inferences.forEach((inf) => {
        writeLine(
          `- ${inf.outputFilename} | Input: ${inf.inputResolutionM ?? '?'} m -> Output sampling: ${inf.outputSamplingResolutionM ?? '?'} m | Ref Validated: ${inf.metrics.referenceAvailable ? 'Yes' : 'No'}`
        );
        if (inf.metrics.referenceAvailable) {
          writeLine(
            `  PSNR: ${inf.metrics.psnrDb ?? 'N/A'} dB | SSIM: ${inf.metrics.ssim ?? 'N/A'} | SAM: ${inf.metrics.samDeg ?? 'N/A'} deg | ERGAS: ${inf.metrics.ergas ?? 'N/A'}`
          );
        }
      });
    }
    y += 8;

    writeLine(`5. Downstream Analyses (${analyses.length})`, 12, true);
    if (analyses.length === 0) {
      writeLine('No downstream agriculture, urban, disaster, or change detection analyses executed.');
    } else {
      analyses.forEach((a) => {
        writeLine(`- [${a.module}] ${a.algorithm} (${a.computedAt})`);
      });
    }

    y += 12;
    writeLine(
      'Scientific Integrity Notice: This report contains strictly recorded outputs from persisted backend state. No metrics, detections, or resolution claims are fabricated.',
      9
    );

    doc.save(`sentinel-bharat-report-${Date.now()}.pdf`);
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="font-display text-2xl font-bold text-white">Report Generation</h1>
          <p className="text-sm text-slate-400 mt-1">
            Exports downloadable PDF reports containing strictly verified imagery metadata, checkpoints,
            validation metrics, and completed domain analyses.
          </p>
        </div>
        <button
          type="button"
          onClick={handleDownloadPdf}
          className="inline-flex items-center gap-2 px-5 py-2.5 rounded bg-cyan-400 text-[#050811] text-xs font-semibold hover:bg-cyan-300 transition-colors cursor-pointer"
        >
          <Download className="w-4 h-4" />
          Download PDF Report
        </button>
      </div>

      <div className="holo-panel rounded-lg p-6 space-y-5">
        <div className="flex items-center gap-2 text-cyan-300">
          <FileText className="w-4 h-4" />
          <h2 className="font-display text-base font-semibold text-white">Report Content Preview</h2>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4 text-xs font-mono">
          <div className="p-4 rounded border border-[#1e2d4d] bg-[#070b17]">
            <div className="text-slate-500">Imagery Records</div>
            <div className="text-xl text-white tabular-nums mt-1">{rasters.length}</div>
          </div>
          <div className="p-4 rounded border border-[#1e2d4d] bg-[#070b17]">
            <div className="text-slate-500">Checkpoints</div>
            <div className="text-xl text-white tabular-nums mt-1">{checkpoints.length}</div>
          </div>
          <div className="p-4 rounded border border-[#1e2d4d] bg-[#070b17]">
            <div className="text-slate-500">Inference Outputs</div>
            <div className="text-xl text-white tabular-nums mt-1">{inferences.length}</div>
          </div>
          <div className="p-4 rounded border border-[#1e2d4d] bg-[#070b17]">
            <div className="text-slate-500">Domain Analyses</div>
            <div className="text-xl text-white tabular-nums mt-1">{analyses.length}</div>
          </div>
        </div>

        <p className="text-xs text-slate-400 leading-relaxed">
          Any section with zero completed runs will be explicitly marked as unavailable in the exported
          PDF rather than filled with placeholder numbers.
        </p>
      </div>
    </div>
  );
}
