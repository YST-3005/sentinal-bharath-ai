import { useState, type ReactNode } from 'react';
import { motion } from 'framer-motion';
import {
  AlertTriangle,
  Building2,
  Cpu,
  Database,
  FileText,
  GitCompare,
  Globe2,
  Layers,
  Menu,
  Settings,
  ShieldCheck,
  Sparkles,
  Sprout,
  Upload,
  X,
} from 'lucide-react';
import type { RouteId, SystemHealth } from '../../types/platform';

interface AppShellProps {
  activeRoute: RouteId;
  onNavigate: (route: RouteId) => void;
  health: SystemHealth | null;
  children: ReactNode;
}

export const NAV_ITEMS: Array<{ id: RouteId; label: string; icon: typeof Globe2 }> = [
  { id: 'dashboard', label: 'Dashboard', icon: Globe2 },
  { id: 'upload', label: 'Upload Imagery', icon: Upload },
  { id: 'preprocessing', label: 'Preprocessing', icon: Layers },
  { id: 'super-resolution', label: 'Super Resolution', icon: Sparkles },
  { id: 'trust-layer', label: 'Trust Layer', icon: ShieldCheck },
  { id: 'agriculture', label: 'Agriculture', icon: Sprout },
  { id: 'urban', label: 'Urban Analysis', icon: Building2 },
  { id: 'disaster', label: 'Disaster Assessment', icon: AlertTriangle },
  { id: 'change-detection', label: 'Change Detection', icon: GitCompare },
  { id: 'reports', label: 'Reports', icon: FileText },
  { id: 'training', label: 'Model Training', icon: Cpu },
  { id: 'datasets', label: 'Dataset Manager', icon: Database },
  { id: 'settings', label: 'System Settings', icon: Settings },
];

export function AppShell({ activeRoute, onNavigate, health, children }: AppShellProps) {
  const [mobileOpen, setMobileOpen] = useState(false);

  const currentLabel = NAV_ITEMS.find((n) => n.id === activeRoute)?.label || 'Dashboard';

  const renderNavList = (onClickItem?: () => void) => (
    <nav className="flex-1 overflow-y-auto px-3 py-3 space-y-0.5">
      {NAV_ITEMS.map((item) => {
        const Icon = item.icon;
        const active = activeRoute === item.id;
        return (
          <button
            key={item.id}
            type="button"
            onClick={() => {
              onNavigate(item.id);
              onClickItem?.();
            }}
            className={`relative w-full flex items-center gap-3 px-3 py-2.5 rounded text-sm font-medium transition-colors cursor-pointer text-left ${
              active
                ? 'text-cyan-200 bg-cyan-500/12 border border-cyan-500/35'
                : 'text-slate-400 hover:text-slate-100 hover:bg-[#131d35]/70 border border-transparent'
            }`}
          >
            {active && (
              <motion.span
                layoutId="nav-active-indicator"
                className="absolute inset-0 rounded border border-cyan-400/40 pointer-events-none"
                transition={{ duration: 0.22, ease: [0.16, 1, 0.3, 1] }}
              />
            )}
            <Icon className={`w-4 h-4 shrink-0 ${active ? 'text-cyan-300' : 'text-slate-500'}`} />
            <span className="truncate">{item.label}</span>
          </button>
        );
      })}
    </nav>
  );

  return (
    <div className="min-h-screen flex bg-[#050811] text-slate-100">
      {/* Desktop Sidebar */}
      <aside className="hidden lg:flex flex-col w-64 shrink-0 border-r border-[#1e2d4d] bg-[#070b17] sticky top-0 h-screen">
        <div className="h-16 px-5 flex items-center justify-between border-b border-[#1e2d4d]">
          <button
            type="button"
            onClick={() => onNavigate('landing')}
            className="font-display text-base font-bold tracking-tight text-white hover:text-cyan-300 transition-colors cursor-pointer whitespace-nowrap"
          >
            Sentinel Bharat AI
          </button>
        </div>
        {renderNavList()}
        <div className="p-4 border-t border-[#1e2d4d] text-xs font-mono space-y-1.5 text-slate-400">
          <div className="flex items-center justify-between">
            <span>ML Backend</span>
            <span className={health?.pythonServiceConnected ? 'text-emerald-400' : 'text-amber-400'}>
              {health?.pythonServiceConnected ? 'Connected' : 'Offline'}
            </span>
          </div>
          <div className="flex items-center justify-between">
            <span>PyTorch</span>
            <span className="text-slate-300">
              {health?.pytorchAvailable ? (health.gpuAvailable ? 'CUDA Ready' : 'CPU Only') : 'Unavailable'}
            </span>
          </div>
          <div className="text-[10px] text-slate-500 pt-1">Team CTRL+NEW · SIH26142</div>
        </div>
      </aside>

      {/* Mobile Drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-50 lg:hidden flex">
          <div className="w-64 bg-[#070b17] border-r border-[#1e2d4d] flex flex-col h-full">
            <div className="h-16 px-5 flex items-center justify-between border-b border-[#1e2d4d]">
              <span className="font-display text-base font-bold text-white">Sentinel Bharat AI</span>
              <button
                type="button"
                aria-label="Close navigation menu"
                onClick={() => setMobileOpen(false)}
                className="p-1.5 text-slate-400 hover:text-white"
              >
                <X className="w-5 h-5" />
              </button>
            </div>
            {renderNavList(() => setMobileOpen(false))}
          </div>
          <button
            type="button"
            aria-label="Dismiss menu overlay"
            className="flex-1 bg-black/60"
            onClick={() => setMobileOpen(false)}
          />
        </div>
      )}

      {/* Main Content */}
      <div className="flex-1 flex flex-col min-w-0">
        <header className="sticky top-0 z-30 h-16 bg-[#070b17]/95 border-b border-[#1e2d4d] flex flex-col justify-between">
          <div className="flex-1 px-4 lg:px-8 flex items-center justify-between gap-4">
            <div className="flex items-center gap-3 min-w-0">
              <button
                type="button"
                aria-label="Open navigation menu"
                onClick={() => setMobileOpen(true)}
                className="lg:hidden p-2 rounded border border-[#1e2d4d] text-slate-300 hover:text-white"
              >
                <Menu className="w-4 h-4" />
              </button>
              <div className="text-sm text-slate-400 truncate">
                <span>Command Center</span>
                <span className="mx-2 text-slate-600">/</span>
                <span className="font-display font-semibold text-white">{currentLabel}</span>
              </div>
            </div>

            <div className="flex items-center gap-4 text-xs font-mono shrink-0">
              <span className="hidden sm:inline text-slate-400">
                Python ML:{' '}
                <strong className={health?.pythonServiceConnected ? 'text-emerald-400' : 'text-amber-400'}>
                  {health?.pythonServiceConnected ? 'Online' : 'Not Connected'}
                </strong>
              </span>
              <button
                type="button"
                onClick={() => onNavigate('upload')}
                className="px-3.5 py-1.5 rounded bg-cyan-400 text-[#050811] text-xs font-semibold hover:bg-cyan-300 transition-colors cursor-pointer whitespace-nowrap"
              >
                Upload Raster
              </button>
            </div>
          </div>
          <div className="h-[1px] w-full bg-[#1e2d4d] energy-line" />
        </header>

        <main className="flex-1 p-4 sm:p-6 lg:p-8 max-w-[1440px] w-full mx-auto">
          {!health?.pythonServiceConnected && activeRoute !== 'landing' && (
            <div className="mb-6 rounded-lg border border-amber-500/35 bg-amber-500/8 px-4 py-3 text-xs text-amber-200 flex flex-wrap items-center justify-between gap-2">
              <span>
                Python FastAPI ML/Geospatial backend is offline. GeoTIFF upload and header inspection work
                directly via Node; PyTorch training, Rasterio preprocessing, and AI inference require running{' '}
                <code className="font-mono text-amber-100">backend/app.py</code> on port 8000.
              </span>
              <button
                type="button"
                onClick={() => onNavigate('settings')}
                className="font-mono underline text-amber-100 hover:text-white cursor-pointer whitespace-nowrap"
              >
                Configure endpoint
              </button>
            </div>
          )}

          <motion.div
            key={activeRoute}
            initial={{ opacity: 0, y: 8 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.24, ease: [0.16, 1, 0.3, 1] }}
          >
            {children}
          </motion.div>
        </main>
      </div>
    </div>
  );
}
