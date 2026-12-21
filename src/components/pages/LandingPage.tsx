import { motion } from 'framer-motion';
import {
  ArrowRight,
  Building2,
  Cpu,
  Layers,
  ShieldCheck,
  Sprout,
  Waves,
} from 'lucide-react';
import { EarthGlobe3D } from '../three/EarthGlobe3D';
import { Pipeline3D } from '../three/Pipeline3D';

interface LandingPageProps {
  onLaunch: () => void;
}

const IMG_ORBIT = '/src/assets/images/satellite_india_orbit_1797839554799.jpg';
const IMG_AGRI = '/src/assets/images/agriculture_multispectral_field_1797839556761.jpg';
const IMG_URBAN = '/src/assets/images/urban_satellite_grid_1797839557125.jpg';
const IMG_FLOOD = '/src/assets/images/flood_river_delta_1797839555757.jpg';

export function LandingPage({ onLaunch }: LandingPageProps) {
  return (
    <div className="min-h-screen bg-[#050811] text-slate-100 overflow-x-hidden">
      {/* Three-Zone Top Bar */}
      <header className="sticky top-0 z-40 bg-[#050811]/90 backdrop-blur-md border-b border-[#1e2d4d]/80">
        <div className="max-w-7xl mx-auto px-6 h-16 flex items-center justify-between gap-8">
          <a
            href="#top"
            className="font-display text-lg font-bold tracking-tight text-white whitespace-nowrap shrink-0"
          >
            Sentinel Bharat AI
          </a>

          <nav className="hidden md:flex items-center gap-7 text-sm font-medium text-slate-300">
            <a href="#problem" className="hover:text-cyan-300 transition-colors whitespace-nowrap shrink-0">
              Problem
            </a>
            <a href="#solution" className="hover:text-cyan-300 transition-colors whitespace-nowrap shrink-0">
              Solution
            </a>
            <a href="#architecture" className="hover:text-cyan-300 transition-colors whitespace-nowrap shrink-0">
              Architecture
            </a>
            <a href="#team" className="hover:text-cyan-300 transition-colors whitespace-nowrap shrink-0">
              Team
            </a>
          </nav>

          <button
            type="button"
            onClick={onLaunch}
            className="px-4 py-2 text-xs font-semibold tracking-wide bg-cyan-400 text-[#050811] rounded hover:bg-cyan-300 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            Launch Platform
          </button>
        </div>
        <div className="h-[1px] w-full bg-[#1e2d4d] energy-line" />
      </header>

      {/* Hero Section */}
      <section id="top" className="relative holo-grid border-b border-[#1e2d4d]/60">
        <div className="max-w-7xl mx-auto px-6 py-14 lg:py-20 grid grid-cols-1 lg:grid-cols-12 gap-10 items-center">
          <motion.div
            initial={{ opacity: 0, y: 18 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.6, ease: [0.16, 1, 0.3, 1] }}
            className="lg:col-span-6 space-y-6"
          >
            <p className="text-xs font-mono text-cyan-300 tracking-wide">
              Team CTRL+NEW · SIH26142 · Earth Observation Research Platform
            </p>

            <h1 className="font-display text-[clamp(2.4rem,4.4vw,3.9rem)] font-bold leading-[1.06] tracking-tight text-white [text-wrap:balance]">
              Sentinel Bharat AI
            </h1>

            <p className="text-base md:text-lg text-slate-300 leading-relaxed max-w-xl">
              Trust-aware deep learning super-resolution framework for medium-resolution Sentinel-2 L2A
              imagery — built around real Rasterio ingestion, reproducible PyTorch EDSR training, and
              scientifically transparent uncertainty reporting.
            </p>

            <div className="flex flex-wrap items-center gap-4 pt-2">
              <button
                type="button"
                onClick={onLaunch}
                className="inline-flex items-center gap-2 px-6 py-3 bg-cyan-400 text-[#050811] text-sm font-semibold rounded hover:bg-cyan-300 transition-colors cursor-pointer whitespace-nowrap"
              >
                Launch Platform
                <ArrowRight className="w-4 h-4" />
              </button>
              <a
                href="#architecture"
                className="inline-flex items-center gap-2 px-5 py-3 border border-[#2a406b] text-slate-200 text-sm font-medium rounded hover:border-cyan-400/70 hover:text-cyan-200 transition-colors whitespace-nowrap"
              >
                Explore Technology
              </a>
            </div>

            <div className="pt-6 border-t border-[#1e2d4d]/70 grid grid-cols-3 gap-6 text-xs font-mono">
              <div>
                <div className="text-slate-500">Input Sensor</div>
                <div className="text-slate-100 text-sm mt-1 tabular-nums">Sentinel-2 L2A</div>
              </div>
              <div>
                <div className="text-slate-500">Baseline Benchmark</div>
                <div className="text-cyan-300 text-sm mt-1 tabular-nums">10 m → 5 m</div>
              </div>
              <div>
                <div className="text-slate-500">SIH Research Goal</div>
                <div className="text-amber-400 text-sm mt-1 tabular-nums">&lt; 4 m Target</div>
              </div>
            </div>
          </motion.div>

          <motion.div
            initial={{ opacity: 0, scale: 0.96 }}
            animate={{ opacity: 1, scale: 1 }}
            transition={{ duration: 0.8, ease: [0.16, 1, 0.3, 1] }}
            className="lg:col-span-6"
          >
            <div className="rounded-lg border border-[#1e2d4d] bg-[#070b17]/70 overflow-hidden">
              <EarthGlobe3D height="480px" focusIndia interactive />
            </div>
          </motion.div>
        </div>
      </section>

      {/* Problem Section */}
      <section id="problem" className="max-w-7xl mx-auto px-6 py-20 border-b border-[#1e2d4d]/60">
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-10 items-stretch">
          <div className="lg:col-span-6 flex flex-col justify-center space-y-5">
            <p className="text-xs font-mono text-amber-400">01. The Earth Observation Problem</p>
            <h2 className="font-display text-3xl font-semibold text-white [text-wrap:balance]">
              Open satellite imagery lacks fine spatial detail for India-scale monitoring
            </h2>
            <p className="text-slate-300 leading-relaxed">
              Sentinel-2 L2A offers free, frequent multispectral observations, yet its 10 m native
              resolution blurs smallholder field boundaries, narrow urban corridors, and localized
              floodwater channels across India. Commercial sub-meter imagery remains costly for
              continuous public-sector monitoring.
            </p>
            <p className="text-slate-400 text-sm leading-relaxed">
              Equally critical: black-box super-resolution models can hallucinate roads, rooftops, or
              waterlines without flagging where predictions diverge from physical ground truth.
            </p>
          </div>
          <div className="lg:col-span-6 rounded-lg overflow-hidden border border-[#1e2d4d] relative min-h-[280px]">
            <img
              src={IMG_ORBIT}
              alt="Illustrative orbital view of the Indian subcontinent at twilight"
              referrerPolicy="no-referrer"
              className="w-full h-full object-cover"
            />
            <div className="absolute inset-x-0 bottom-0 bg-gradient-to-t from-[#050811]/95 via-[#050811]/55 to-transparent p-4 text-xs font-mono text-slate-300">
              Illustrative orbital scene · Indian subcontinent reference imagery
            </div>
          </div>
        </div>
      </section>

      {/* Solution & Scientific Honesty */}
      <section id="solution" className="max-w-7xl mx-auto px-6 py-20 border-b border-[#1e2d4d]/60 space-y-12">
        <div className="max-w-3xl space-y-4">
          <p className="text-xs font-mono text-cyan-300">02. AI Super-Resolution &amp; Trust Framework</p>
          <h2 className="font-display text-3xl font-semibold text-white [text-wrap:balance]">
            Reproducible baseline first, then rigorous sub-4 m validation
          </h2>
          <p className="text-slate-300 leading-relaxed">
            SEN2VENµS directly supports supervised 10 m to 5 m training for compatible Sentinel-2 bands.
            We never fake high-resolution labels by resizing inputs, and we explicitly separate four
            resolution metrics throughout the platform.
          </p>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-5">
          {[
            {
              label: 'Native Observed Resolution',
              detail: 'Read directly from GeoTIFF/JP2 affine metadata, never assumed to be 10 m.',
            },
            {
              label: 'Training Reference Resolution',
              detail: '5 m VENµS co-registered ground truth from Zenodo SEN2VENµS pairs.',
            },
            {
              label: 'Output Sampling Resolution',
              detail: 'Derived strictly from input transform divided by the trained EDSR scale factor.',
            },
            {
              label: 'Validated Effective Detail',
              detail: 'Reported only after evaluation against held-out co-registered reference imagery.',
            },
          ].map((item) => (
            <div key={item.label} className="holo-panel p-5 rounded-lg space-y-2.5">
              <h3 className="font-display text-base font-semibold text-white">{item.label}</h3>
              <p className="text-sm text-slate-400 leading-relaxed">{item.detail}</p>
            </div>
          ))}
        </div>

        <div className="space-y-4 pt-4">
          <h3 className="font-display text-xl font-semibold text-white">03. How the Processing Pipeline Works</h3>
          <Pipeline3D activeIndex={2} />
        </div>
      </section>

      {/* Applications */}
      <section className="max-w-7xl mx-auto px-6 py-20 border-b border-[#1e2d4d]/60 space-y-10">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div className="space-y-2">
            <p className="text-xs font-mono text-violet-300">04. Geospatial Intelligence Applications</p>
            <h2 className="font-display text-3xl font-semibold text-white">
              Downstream workflows backed by real rasters
            </h2>
          </div>
          <p className="text-xs font-mono text-slate-500">
            Below images are illustrative conceptual scenes, not model outputs.
          </p>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
          {[
            {
              title: 'Agriculture Intelligence',
              icon: Sprout,
              img: IMG_AGRI,
              desc: 'NDVI spectral mapping, field boundary review, and area estimation computed from uploaded Red and NIR bands.',
            },
            {
              title: 'Urban Analysis',
              icon: Building2,
              img: IMG_URBAN,
              desc: 'Prepared for SpaceNet-compatible downstream building footprint and road network segmentation experiments.',
            },
            {
              title: 'Disaster Assessment',
              icon: Waves,
              img: IMG_FLOOD,
              desc: 'NDWI water extent thresholding across pre-event and post-event co-registered scenes.',
            },
          ].map((card) => {
            const Icon = card.icon;
            return (
              <div key={card.title} className="holo-panel rounded-lg overflow-hidden flex flex-col">
                <div className="aspect-video overflow-hidden relative bg-[#090e1c]">
                  <img
                    src={card.img}
                    alt={`${card.title} illustrative satellite scene`}
                    referrerPolicy="no-referrer"
                    className="w-full h-full object-cover"
                  />
                </div>
                <div className="p-5 space-y-2.5 flex-1">
                  <div className="flex items-center gap-2 text-cyan-300">
                    <Icon className="w-4 h-4" />
                    <h3 className="font-display text-lg font-semibold text-white">{card.title}</h3>
                  </div>
                  <p className="text-sm text-slate-400 leading-relaxed">{card.desc}</p>
                </div>
              </div>
            );
          })}
        </div>
      </section>

      {/* Architecture */}
      <section id="architecture" className="max-w-7xl mx-auto px-6 py-20 border-b border-[#1e2d4d]/60 space-y-8">
        <div className="space-y-2">
          <p className="text-xs font-mono text-cyan-300">05. Technology Architecture</p>
          <h2 className="font-display text-3xl font-semibold text-white">Dual-runtime geospatial engineering</h2>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
          <div className="holo-panel p-6 rounded-lg space-y-3">
            <Layers className="w-5 h-5 text-cyan-300" />
            <h3 className="font-display text-lg font-semibold text-white">3D Command Frontend</h3>
            <p className="text-sm text-slate-400 leading-relaxed">
              React 19, TypeScript, Three.js WebGL Earth globe, MapLibre GL JS footprint viewer, Recharts
              training curves, and Framer Motion transitions.
            </p>
          </div>
          <div className="holo-panel p-6 rounded-lg space-y-3">
            <ShieldCheck className="w-5 h-5 text-amber-400" />
            <h3 className="font-display text-lg font-semibold text-white">Web Gateway &amp; GeoTIFF Parser</h3>
            <p className="text-sm text-slate-400 leading-relaxed">
              Express backend with strict path confinement, multipart upload validation, real GeoTIFF
              header inspection via geotiff.js, and transparent ML service proxying.
            </p>
          </div>
          <div className="holo-panel p-6 rounded-lg space-y-3">
            <Cpu className="w-5 h-5 text-violet-300" />
            <h3 className="font-display text-lg font-semibold text-white">Python FastAPI ML Service</h3>
            <p className="text-sm text-slate-400 leading-relaxed">
              Python 3.11, PyTorch EDSR super-resolution model, Rasterio/GDAL preprocessing,
              scikit-image SSIM/PSNR/SAM/ERGAS metrics, and Docker support.
            </p>
          </div>
        </div>
      </section>

      {/* Team Footer */}
      <footer id="team" className="max-w-7xl mx-auto px-6 py-16 flex flex-col md:flex-row items-start md:items-center justify-between gap-6">
        <div className="space-y-1.5">
          <h2 className="font-display text-xl font-bold text-white">Team CTRL+NEW</h2>
          <p className="text-sm text-slate-400">
            Smart India Hackathon · SIH26142 — Deep Learning Based Super Resolution Mapping from Medium Resolution Satellite Imageries
          </p>
        </div>
        <button
          type="button"
          onClick={onLaunch}
          className="inline-flex items-center gap-2 px-5 py-2.5 bg-cyan-400 text-[#050811] text-sm font-semibold rounded hover:bg-cyan-300 transition-colors cursor-pointer whitespace-nowrap"
        >
          Open Command Center
          <ArrowRight className="w-4 h-4" />
        </button>
      </footer>
    </div>
  );
}
