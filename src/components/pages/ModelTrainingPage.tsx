import { useEffect, useState } from 'react';
import { AlertCircle, Cpu, Play, Square } from 'lucide-react';
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { api } from '../../services/api';
import type { DatasetEntry, ModelCheckpoint, TrainingStatus } from '../../types/platform';

interface ModelTrainingPageProps {
  datasets: DatasetEntry[];
  checkpoints: ModelCheckpoint[];
  onRefresh: () => void;
}

export function ModelTrainingPage({ datasets, checkpoints, onRefresh }: ModelTrainingPageProps) {
  const [status, setStatus] = useState<TrainingStatus | null>(null);
  const [datasetPath, setDatasetPath] = useState(
    datasets.find((d) => d.id === 'sen2venus')?.directoryPath || './data/raw/sen2venus'
  );
  const [epochs, setEpochs] = useState(10);
  const [batchSize, setBatchSize] = useState(4);
  const [learningRate, setLearningRate] = useState(0.0001);
  const [optimizer, setOptimizer] = useState<'Adam' | 'AdamW'>('Adam');
  const [device, setDevice] = useState<'auto' | 'cuda' | 'cpu'>('auto');
  const [error, setError] = useState<string | null>(null);

  const loadStatus = async () => {
    try {
      const s = await api.getTrainingStatus();
      setStatus(s);
    } catch {
      // Keep previous status
    }
  };

  useEffect(() => {
    void loadStatus();
    const id = window.setInterval(() => {
      void loadStatus();
    }, 3500);
    return () => window.clearInterval(id);
  }, []);

  const handleStart = async () => {
    setError(null);
    try {
      await api.startTraining({
        datasetPath,
        epochs,
        batchSize,
        learningRate,
        optimizer,
        scale: 2,
        device,
        valFrequency: 1,
        seed: 42,
      });
      await loadStatus();
      onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to start training.');
    }
  };

  const handleStop = async () => {
    setError(null);
    try {
      await api.stopTraining();
      await loadStatus();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to stop training.');
    }
  };

  const isRunning = status?.state === 'running';

  return (
    <div className="space-y-6">
      <div>
        <h1 className="font-display text-2xl font-bold text-white">Model Training — EDSR Baseline</h1>
        <p className="text-sm text-slate-400 mt-1">
          Genuine PyTorch training loop over SEN2VENµS paired Sentinel-2 (10 m) / VENµS (5 m) rasters.
          Training progress is never simulated inside the browser.
        </p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Config Form */}
        <div className="lg:col-span-4 holo-panel rounded-lg p-5 space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="font-display text-base font-semibold text-white">Training Configuration</h2>
            <span className="text-[11px] font-mono text-cyan-300">
              {status?.gpuAvailable ? 'CUDA GPU' : 'CPU Mode'}
            </span>
          </div>

          <div className="space-y-1.5">
            <label className="text-xs font-mono text-slate-400">SEN2VENµS Dataset Path</label>
            <input
              type="text"
              value={datasetPath}
              onChange={(e) => setDatasetPath(e.target.value)}
              className="w-full rounded border border-[#1e2d4d] bg-[#070b17] px-3 py-2 text-xs font-mono text-slate-100 outline-none focus:border-cyan-400"
            />
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div className="space-y-1">
              <label className="text-xs font-mono text-slate-400">Epochs</label>
              <input
                type="number"
                min={1}
                max={500}
                value={epochs}
                onChange={(e) => setEpochs(Number(e.target.value))}
                className="w-full rounded border border-[#1e2d4d] bg-[#070b17] px-3 py-2 text-xs font-mono text-slate-100"
              />
            </div>
            <div className="space-y-1">
              <label className="text-xs font-mono text-slate-400">Batch Size</label>
              <input
                type="number"
                min={1}
                max={64}
                value={batchSize}
                onChange={(e) => setBatchSize(Number(e.target.value))}
                className="w-full rounded border border-[#1e2d4d] bg-[#070b17] px-3 py-2 text-xs font-mono text-slate-100"
              />
            </div>
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div className="space-y-1">
              <label className="text-xs font-mono text-slate-400">Learning Rate</label>
              <input
                type="number"
                step="0.00001"
                value={learningRate}
                onChange={(e) => setLearningRate(Number(e.target.value))}
                className="w-full rounded border border-[#1e2d4d] bg-[#070b17] px-3 py-2 text-xs font-mono text-slate-100"
              />
            </div>
            <div className="space-y-1">
              <label className="text-xs font-mono text-slate-400">Optimizer</label>
              <select
                value={optimizer}
                onChange={(e) => setOptimizer(e.target.value as 'Adam' | 'AdamW')}
                className="w-full rounded border border-[#1e2d4d] bg-[#070b17] px-3 py-2 text-xs font-mono text-slate-100"
              >
                <option value="Adam">Adam</option>
                <option value="AdamW">AdamW</option>
              </select>
            </div>
          </div>

          <div className="space-y-1">
            <label className="text-xs font-mono text-slate-400">Compute Device</label>
            <select
              value={device}
              onChange={(e) => setDevice(e.target.value as 'auto' | 'cuda' | 'cpu')}
              className="w-full rounded border border-[#1e2d4d] bg-[#070b17] px-3 py-2 text-xs font-mono text-slate-100"
            >
              <option value="auto">Auto (prefer CUDA)</option>
              <option value="cuda">CUDA GPU</option>
              <option value="cpu">CPU (small experiments only)</option>
            </select>
          </div>

          <div className="flex gap-2">
            <button
              type="button"
              disabled={isRunning}
              onClick={() => void handleStart()}
              className="flex-1 inline-flex items-center justify-center gap-2 px-4 py-2.5 rounded bg-cyan-400 text-[#050811] text-xs font-semibold hover:bg-cyan-300 transition-colors cursor-pointer disabled:opacity-50"
            >
              <Play className="w-3.5 h-3.5" />
              Start Training
            </button>
            <button
              type="button"
              disabled={!isRunning}
              onClick={() => void handleStop()}
              className="inline-flex items-center justify-center gap-1.5 px-3.5 py-2.5 rounded border border-rose-500/40 text-rose-200 text-xs hover:bg-rose-500/10 cursor-pointer disabled:opacity-40"
            >
              <Square className="w-3.5 h-3.5" />
              Stop
            </button>
          </div>

          {error && (
            <div className="flex items-start gap-2 rounded border border-rose-500/40 bg-rose-500/10 p-3 text-xs text-rose-200">
              <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
              <span>{error}</span>
            </div>
          )}
        </div>

        {/* Loss Graph & Logs */}
        <div className="lg:col-span-8 space-y-5">
          <div className="holo-panel rounded-lg p-5 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h2 className="font-display text-base font-semibold text-white">
                Training &amp; Validation L1 Loss
              </h2>
              <span className="text-xs font-mono text-slate-400 tabular-nums">
                State: <strong className="text-cyan-300">{status?.state || 'idle'}</strong> · Epoch{' '}
                {status?.currentEpoch ?? 0} / {status?.totalEpochs ?? 0}
              </span>
            </div>

            {!status?.history?.length ? (
              <div className="h-56 flex flex-col items-center justify-center border border-dashed border-[#1e2d4d] rounded text-sm text-slate-400 text-center p-6">
                <Cpu className="w-7 h-7 text-slate-500 mb-2" />
                <p>No live training epochs recorded yet.</p>
                <p className="text-xs font-mono text-slate-500 mt-1">
                  Start the Python FastAPI service and launch training with registered SEN2VENµS pairs.
                </p>
              </div>
            ) : (
              <div className="h-56 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={status.history}>
                    <CartesianGrid stroke="#1e2d4d" strokeDasharray="3 3" />
                    <XAxis dataKey="epoch" stroke="#64748b" fontSize={11} />
                    <YAxis stroke="#64748b" fontSize={11} />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: '#070b17',
                        border: '1px solid #1e2d4d',
                        fontSize: '12px',
                      }}
                    />
                    <Line type="monotone" dataKey="trainLoss" name="Train L1" stroke="#22d3ee" strokeWidth={2} dot={false} />
                    <Line type="monotone" dataKey="valLoss" name="Val L1" stroke="#f59e0b" strokeWidth={2} dot={false} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            )}
          </div>

          <div className="holo-panel rounded-lg p-5 space-y-3">
            <h2 className="font-display text-base font-semibold text-white">Training Logs</h2>
            <div className="bg-[#050811] border border-[#1e2d4d] rounded p-3 h-36 overflow-y-auto font-mono text-[11px] text-slate-300 space-y-1">
              {(status?.logs || ['Waiting for backend status...']).map((line, idx) => (
                <div key={idx}>{line}</div>
              ))}
            </div>
          </div>
        </div>
      </div>

      {/* Saved Checkpoints */}
      <div className="holo-panel rounded-lg p-5 space-y-3">
        <h2 className="font-display text-base font-semibold text-white">
          Saved Model Checkpoints ({checkpoints.length})
        </h2>
        {checkpoints.length === 0 ? (
          <p className="text-sm text-slate-400">MODEL NOT TRAINED — no `.pt` or `.pth` checkpoints found in `data/models`.</p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs font-mono">
              <thead className="text-slate-500 border-b border-[#1e2d4d]">
                <tr>
                  <th className="py-2 pr-3">Filename</th>
                  <th className="py-2 pr-3">Architecture</th>
                  <th className="py-2 pr-3">Scale</th>
                  <th className="py-2 pr-3">Epochs</th>
                  <th className="py-2 text-right">Val PSNR</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#1e2d4d]/60">
                {checkpoints.map((c) => (
                  <tr key={c.id}>
                    <td className="py-2.5 pr-3 text-cyan-300">{c.filename}</td>
                    <td className="py-2.5 pr-3 text-slate-200">{c.architecture}</td>
                    <td className="py-2.5 pr-3 tabular-nums">×{c.scale}</td>
                    <td className="py-2.5 pr-3 tabular-nums">{c.epochsTrained}</td>
                    <td className="py-2.5 text-right tabular-nums">
                      {c.valPsnr != null ? `${c.valPsnr.toFixed(2)} dB` : '—'}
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
