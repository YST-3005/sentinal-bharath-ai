import express, { type Request, type Response as ExpressResponse, type NextFunction } from 'express';
import fs from 'fs';
import path from 'path';
import crypto from 'crypto';
import multer from 'multer';
import dotenv from 'dotenv';
import { fromArrayBuffer } from 'geotiff';
import { createServer as createViteServer } from 'vite';
import type {
  AnalysisResult,
  AuthStatus,
  DashboardSummary,
  DatasetEntry,
  InferenceRecord,
  ModelCheckpoint,
  ProcessingJob,
  RasterBandInfo,
  StorageStatus,
  SystemHealth,
  TrainingStatus,
  UploadedRaster,
} from './src/types/platform.ts';

dotenv.config();

const PORT = Number(process.env.PORT || 3000);
const DATA_DIR = path.resolve(process.env.DATA_DIR || './data');
const UPLOADS_DIR = path.join(DATA_DIR, 'uploads');
const OUTPUTS_DIR = path.join(DATA_DIR, 'outputs');
const MODELS_DIR = path.join(DATA_DIR, 'models');
const PREVIEWS_DIR = path.join(DATA_DIR, 'previews');
const STATE_FILE = path.join(DATA_DIR, 'state.json');

const RAW_PYTHON_URL = (process.env.PYTHON_ML_SERVICE_URL || 'http://127.0.0.1:8000').replace(/\/+$/, '');
const ML_SERVICE_API_KEY = (process.env.ML_SERVICE_API_KEY || '').trim();
const ENV_ADMIN_PASSCODE = (process.env.ADMIN_ACCESS_PASSCODE || '').trim();
const SESSION_SECRET = process.env.SESSION_SECRET
  ? process.env.SESSION_SECRET
  : crypto.randomBytes(32).toString('hex');
const ALLOWED_ORIGINS = (process.env.ALLOWED_ORIGINS || '')
  .split(',')
  .map((o) => o.trim())
  .filter(Boolean);

// Ensure required directory structure exists
for (const dir of [
  DATA_DIR,
  UPLOADS_DIR,
  OUTPUTS_DIR,
  MODELS_DIR,
  PREVIEWS_DIR,
  path.join(DATA_DIR, 'raw', 'sen2venus'),
  path.join(DATA_DIR, 'raw', 'bigearthnet'),
  path.join(DATA_DIR, 'raw', 'spacenet'),
  path.join(DATA_DIR, 'raw', 'sentinel2'),
  path.join(DATA_DIR, 'processed', 'train'),
  path.join(DATA_DIR, 'processed', 'validation'),
  path.join(DATA_DIR, 'processed', 'test'),
]) {
  fs.mkdirSync(dir, { recursive: true });
}

interface PersistedState {
  rasters: UploadedRaster[];
  jobs: ProcessingJob[];
  datasets: DatasetEntry[];
  checkpoints: ModelCheckpoint[];
  inferences: InferenceRecord[];
  analyses: AnalysisResult[];
  adminHash: { salt: string; hash: string } | null;
  settings: {
    pythonServiceUrl: string;
    dataDir: string;
    defaultDevice: 'auto' | 'cuda' | 'cpu';
  };
}

function defaultDatasets(): DatasetEntry[] {
  return [
    {
      id: 'sen2venus',
      name: 'SEN2VENµS',
      shortPurpose: 'Primary supervised Sentinel-2 super-resolution training candidate (10 m → 5 m reference pairs).',
      source: 'Zenodo · CESBIO / CNES',
      downloadUrl: 'https://zenodo.org/records/6514159',
      approxSize: '~40–100 GB (multi-site archives)',
      license: 'Open Access (check Zenodo record terms)',
      compatibilityStatus: 'paired-sr-10m-to-5m',
      compatibilityNote:
        'Provides paired Sentinel-2 (10 m / 20 m) and spatially registered VENµS 5 m reference patches for eight Sentinel-2 bands. Supports 10 m → 5 m baseline benchmarking; does not directly prove below-4 m reconstruction.',
      directoryPath: path.join(DATA_DIR, 'raw', 'sen2venus'),
      downloadStatus: 'not_downloaded',
      extractionStatus: 'not_extracted',
      availableSamples: 0,
      lastCheckedAt: null,
      integrityErrors: [],
      recommendedSplit: null,
    },
    {
      id: 'bigearthnet',
      name: 'BigEarthNet-S2',
      shortPurpose: 'Land-cover classification and Sentinel-2 representation learning experiments.',
      source: 'TU Berlin · Remote Sensing Image Analysis',
      downloadUrl: 'https://bigearth.net/',
      approxSize: '~66 GB (S2 archives)',
      license: 'CDLA-Permissive-1.0',
      compatibilityStatus: 'downstream-classification-only',
      compatibilityNote:
        'NOT a paired high-resolution super-resolution dataset. Never use BigEarthNet-S2 as if it contains registered 10 m / sub-4 m image pairs.',
      directoryPath: path.join(DATA_DIR, 'raw', 'bigearthnet'),
      downloadStatus: 'not_downloaded',
      extractionStatus: 'not_extracted',
      availableSamples: 0,
      lastCheckedAt: null,
      integrityErrors: [],
      recommendedSplit: null,
    },
    {
      id: 'spacenet',
      name: 'SpaceNet',
      shortPurpose: 'Downstream high-resolution building footprint analysis, road extraction, and urban mapping.',
      source: 'SpaceNet LLC · AWS Open Data',
      downloadUrl: 'https://www.spacenet.ai/datasets/',
      approxSize: 'Varies by AOI (typically 5–50 GB per AOI)',
      license: 'CC BY-SA 4.0',
      compatibilityStatus: 'downstream-urban-requires-registration',
      compatibilityNote:
        'SpaceNet imagery and labels must NOT automatically be treated as paired Sentinel-2 super-resolution training targets without verified geographic, temporal, sensor, and spatial registration compatibility.',
      directoryPath: path.join(DATA_DIR, 'raw', 'spacenet'),
      downloadStatus: 'not_downloaded',
      extractionStatus: 'not_extracted',
      availableSamples: 0,
      lastCheckedAt: null,
      integrityErrors: [],
      recommendedSplit: null,
    },
    {
      id: 'sentinel2_l2a',
      name: 'Sentinel-2 L2A',
      shortPurpose: 'Primary real-world bottom-of-atmosphere reflectance inference source.',
      source: 'Copernicus Data Space / User-provided GeoTIFF or JP2',
      downloadUrl: 'https://dataspace.copernicus.eu/',
      approxSize: 'User-provided scenes (~0.5–1.1 GB per full tile)',
      license: 'Copernicus Open Access',
      compatibilityStatus: 'inference-source',
      compatibilityNote:
        'Load user-provided GeoTIFF (.tif/.tiff) or JPEG2000 (.jp2/.j2k) scenes. Native spatial resolution is read directly from raster metadata.',
      directoryPath: path.join(DATA_DIR, 'raw', 'sentinel2'),
      downloadStatus: 'not_downloaded',
      extractionStatus: 'not_extracted',
      availableSamples: 0,
      lastCheckedAt: null,
      integrityErrors: [],
      recommendedSplit: null,
    },
  ];
}

function loadState(): PersistedState {
  try {
    if (fs.existsSync(STATE_FILE)) {
      const parsed = JSON.parse(fs.readFileSync(STATE_FILE, 'utf-8')) as Partial<PersistedState>;
      return {
        rasters: Array.isArray(parsed.rasters) ? parsed.rasters : [],
        jobs: Array.isArray(parsed.jobs) ? parsed.jobs : [],
        datasets: Array.isArray(parsed.datasets) && parsed.datasets.length === 4 ? parsed.datasets : defaultDatasets(),
        checkpoints: Array.isArray(parsed.checkpoints) ? parsed.checkpoints : [],
        inferences: Array.isArray(parsed.inferences) ? parsed.inferences : [],
        analyses: Array.isArray(parsed.analyses) ? parsed.analyses : [],
        adminHash: parsed.adminHash ?? null,
        settings: {
          pythonServiceUrl: parsed.settings?.pythonServiceUrl || RAW_PYTHON_URL,
          dataDir: DATA_DIR,
          defaultDevice: parsed.settings?.defaultDevice || 'auto',
        },
      };
    }
  } catch {
    // Fall back to clean initial state if state file is unreadable
  }
  return {
    rasters: [],
    jobs: [],
    datasets: defaultDatasets(),
    checkpoints: [],
    inferences: [],
    analyses: [],
    adminHash: null,
    settings: {
      pythonServiceUrl: RAW_PYTHON_URL,
      dataDir: DATA_DIR,
      defaultDevice: 'auto',
    },
  };
}

let state: PersistedState = loadState();

function saveState() {
  fs.writeFileSync(STATE_FILE, JSON.stringify(state, null, 2), 'utf-8');
}

// ---------- Password Hashing & Ephemeral Bearer Session Helpers ----------

function hashPassword(password: string, salt?: string): { salt: string; hash: string } {
  const s = salt || crypto.randomBytes(16).toString('hex');
  const derived = crypto.scryptSync(password, s, 64).toString('hex');
  return { salt: s, hash: derived };
}

function safeEqualHex(a: string, b: string): boolean {
  const bufA = Buffer.from(a, 'utf-8');
  const bufB = Buffer.from(b, 'utf-8');
  if (bufA.length !== bufB.length) return false;
  return crypto.timingSafeEqual(bufA, bufB);
}

function createSessionToken(): string {
  const payload = Buffer.from(
    JSON.stringify({ sub: 'operator', iat: Date.now(), exp: Date.now() + 12 * 3600 * 1000 })
  ).toString('base64url');
  const sig = crypto.createHmac('sha256', SESSION_SECRET).update(payload).digest('base64url');
  return `${payload}.${sig}`;
}

function verifySessionToken(authHeader?: string): boolean {
  if (!authHeader || !authHeader.startsWith('Bearer ')) return false;
  const token = authHeader.slice(7).trim();
  const [payload, sig] = token.split('.');
  if (!payload || !sig) return false;
  const expected = crypto.createHmac('sha256', SESSION_SECRET).update(payload).digest('base64url');
  if (!safeEqualHex(sig, expected)) return false;
  try {
    const parsed = JSON.parse(Buffer.from(payload, 'base64url').toString('utf-8')) as { exp?: number };
    return Boolean(parsed.exp && parsed.exp > Date.now());
  } catch {
    return false;
  }
}

function isAuthConfigured(): boolean {
  return Boolean(ENV_ADMIN_PASSCODE || state.adminHash);
}

function requireOperatorIfConfigured(req: Request, res: ExpressResponse, next: NextFunction) {
  if (!isAuthConfigured()) {
    // Preview mode before operator sets ADMIN_ACCESS_PASSCODE or claims an admin password
    next();
    return;
  }
  if (!verifySessionToken(req.headers.authorization)) {
    res.status(401).json({ error: 'Operator authentication required. Sign in via System Settings.' });
    return;
  }
  next();
}

function safeResolveInside(baseDir: string, target: string): string | null {
  const resolved = path.resolve(baseDir, target);
  const normalizedBase = path.resolve(baseDir) + path.sep;
  if (resolved === path.resolve(baseDir) || resolved.startsWith(normalizedBase)) {
    return resolved;
  }
  return null;
}

function validateServiceUrl(urlStr: string): string | null {
  try {
    const parsed = new URL(urlStr);
    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
      return null;
    }
    const hostname = parsed.hostname.toLowerCase();
    const envHost = new URL(RAW_PYTHON_URL).hostname.toLowerCase();
    const isCloudRun = hostname.endsWith('.run.app');
    const allowed = hostname === '127.0.0.1' || hostname === 'localhost' || hostname === envHost || isCloudRun;
    if (!allowed) {
      return null;
    }
    return parsed.origin + parsed.pathname.replace(/\/+$/, '');
  } catch {
    return null;
  }
}

async function fetchPython(endpoint: string, init?: RequestInit, timeoutMs = 4000): Promise<Response | null> {
  const baseUrl = state.settings.pythonServiceUrl || RAW_PYTHON_URL;
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const headers = new Headers(init?.headers || undefined);
    if (ML_SERVICE_API_KEY) {
      headers.set('X-ML-API-Key', ML_SERVICE_API_KEY);
    }
    const res = await fetch(`${baseUrl}${endpoint}`, {
      ...init,
      headers,
      signal: controller.signal,
    });
    clearTimeout(timer);
    return res;
  } catch {
    clearTimeout(timer);
    return null;
  }
}

async function probeSystemHealth(): Promise<SystemHealth> {
  let diskFreeGb: number | null = null;
  try {
    if (typeof fs.statfsSync === 'function') {
      const stat = fs.statfsSync(DATA_DIR);
      diskFreeGb = Number(((stat.bavail * stat.bsize) / (1024 ** 3)).toFixed(2));
    }
  } catch {
    diskFreeGb = null;
  }

  const pyRes = await fetchPython('/health', undefined, 2000);
  if (pyRes && pyRes.ok) {
    try {
      const py = (await pyRes.json()) as {
        python_version?: string;
        pytorch_available?: boolean;
        gpu_available?: boolean;
        rasterio_available?: boolean;
        gdal_available?: boolean;
        storage?: StorageStatus;
      };
      return {
        nodeServer: 'online',
        pythonServiceConnected: true,
        pythonServiceUrl: state.settings.pythonServiceUrl,
        pythonServiceError: null,
        pythonVersion: py.python_version || null,
        pytorchAvailable: Boolean(py.pytorch_available),
        gpuAvailable: Boolean(py.gpu_available),
        rasterioAvailable: Boolean(py.rasterio_available),
        gdalAvailable: Boolean(py.gdal_available),
        dataDir: DATA_DIR,
        diskFreeGb,
        storage: py.storage,
      };
    } catch {
      // Fall through to disconnected state
    }
  }

  return {
    nodeServer: 'online',
    pythonServiceConnected: false,
    pythonServiceUrl: state.settings.pythonServiceUrl,
    pythonServiceError:
      'Python FastAPI ML/Geospatial service is not reachable at PYTHON_ML_SERVICE_URL. Deploy it to Cloud Run or start backend/run_local.bat to enable PyTorch training, Rasterio preprocessing, GCS storage, and model inference.',
    pythonVersion: null,
    pytorchAvailable: false,
    gpuAvailable: false,
    rasterioAvailable: false,
    gdalAvailable: false,
    dataDir: DATA_DIR,
    diskFreeGb,
    storage: {
      mode: 'local',
      bucketName: null,
      prefix: null,
      gcsLibraryInstalled: false,
      gcsError: null,
      localDataDir: DATA_DIR,
    },
  };
}

function dtypeFromSampleFormat(format: number | undefined, bits: number | undefined): string {
  const b = bits ?? 8;
  if (format === 3) return `float${b}`;
  if (format === 2) return `int${b}`;
  return `uint${b}`;
}

function scanLocalDatasetFolder(dirPath: string): { fileCount: number; validExtensions: string[]; errors: string[] } {
  const allowedRoot = safeResolveInside(DATA_DIR, path.relative(DATA_DIR, dirPath));
  if (!allowedRoot || !fs.existsSync(allowedRoot)) {
    return { fileCount: 0, validExtensions: [], errors: ['Directory does not exist inside configured DATA_DIR.'] };
  }
  const exts = new Set<string>();
  let count = 0;
  const walk = (d: string, depth: number) => {
    if (depth > 4) return;
    const entries = fs.readdirSync(d, { withFileTypes: true });
    for (const entry of entries) {
      if (entry.name.startsWith('.')) continue;
      const full = path.join(d, entry.name);
      if (entry.isDirectory()) {
        walk(full, depth + 1);
      } else {
        const ext = path.extname(entry.name).toLowerCase();
        if (['.tif', '.tiff', '.jp2', '.j2k', '.pt', '.pth', '.zip', '.tar', '.gz'].includes(ext)) {
          count += 1;
          exts.add(ext);
        }
      }
    }
  };
  try {
    walk(allowedRoot, 0);
  } catch (err) {
    return { fileCount: 0, validExtensions: [], errors: [err instanceof Error ? err.message : 'Unable to scan directory'] };
  }
  return { fileCount: count, validExtensions: Array.from(exts), errors: [] };
}

function scanLocalCheckpoints(): ModelCheckpoint[] {
  const found: ModelCheckpoint[] = [];
  if (!fs.existsSync(MODELS_DIR)) return found;
  const files = fs.readdirSync(MODELS_DIR);
  for (const f of files) {
    const ext = path.extname(f).toLowerCase();
    if (ext === '.pt' || ext === '.pth') {
      const full = path.join(MODELS_DIR, f);
      const stat = fs.statSync(full);
      const existing = state.checkpoints.find((c) => c.filename === f);
      found.push(
        existing || {
          id: crypto.createHash('sha1').update(f).digest('hex').slice(0, 12),
          filename: f,
          path: full,
          architecture: 'EDSR-baseline',
          scale: 2,
          dataset: 'Unknown (metadata JSON missing)',
          epochsTrained: 0,
          valLoss: null,
          valPsnr: null,
          valSsim: null,
          createdAt: stat.mtime.toISOString(),
          sizeBytes: stat.size,
        }
      );
    }
  }
  return found;
}

const allowedExts = new Set(['.tif', '.tiff', '.jp2', '.j2k']);

const storageEngine = multer.diskStorage({
  destination: (_req, _file, cb) => cb(null, UPLOADS_DIR),
  filename: (_req, file, cb) => {
    const ext = path.extname(file.originalname).toLowerCase();
    const safeName = `${Date.now()}-${crypto.randomUUID()}${allowedExts.has(ext) ? ext : '.bin'}`;
    cb(null, safeName);
  },
});

const upload = multer({
  storage: storageEngine,
  limits: { fileSize: Number(process.env.MAX_UPLOAD_MB || 150) * 1024 * 1024 },
  fileFilter: (_req, file, cb) => {
    const ext = path.extname(file.originalname).toLowerCase();
    if (!allowedExts.has(ext)) {
      cb(new Error('Unsupported raster format. Only GeoTIFF (.tif, .tiff), JP2 (.jp2), and J2K (.j2k) are allowed.'));
      return;
    }
    cb(null, true);
  },
});

async function extractGeoTiffMetadata(
  filePath: string,
  originalFilename: string,
  storedFilename: string,
  sizeBytes: number
): Promise<UploadedRaster> {
  const ext = path.extname(originalFilename).toLowerCase();
  const format: UploadedRaster['format'] = ext === '.jp2' ? 'JP2' : ext === '.j2k' ? 'J2K' : 'GeoTIFF';
  const id = crypto.randomUUID();
  const warnings: string[] = [];

  const raster: UploadedRaster = {
    id,
    originalFilename: path.basename(originalFilename).replace(/[^\w.\-() ]+/g, '_'),
    storedFilename,
    format,
    fileSizeBytes: sizeBytes,
    uploadedAt: new Date().toISOString(),
    width: null,
    height: null,
    bandCount: null,
    crs: null,
    bounds: null,
    pixelSizeX: null,
    pixelSizeY: null,
    estimatedGsdMeters: null,
    noDataValue: null,
    dataType: null,
    bands: [],
    metadataSource: 'header-unavailable',
    isTestFixture: false,
    previewUrl: null,
    warnings,
    preprocessingStatus: 'pending',
    lastJobId: null,
  };

  if (format === 'GeoTIFF') {
    try {
      const fileBuf = fs.readFileSync(filePath);
      const ab = fileBuf.buffer.slice(fileBuf.byteOffset, fileBuf.byteOffset + fileBuf.byteLength);
      const tiff = await fromArrayBuffer(ab);
      const img = await tiff.getImage();
      const width = img.getWidth();
      const height = img.getHeight();
      const samples = img.getSamplesPerPixel();
      const fileDirectory = img.getFileDirectory();
      const rawSampleFormat = fileDirectory.getValue('SampleFormat') as number[] | number | undefined;
      const rawBitsPerSample = fileDirectory.getValue('BitsPerSample') as number[] | number | undefined;
      const sampleFormat = Array.isArray(rawSampleFormat) ? rawSampleFormat[0] : rawSampleFormat;
      const bitsPerSample = Array.isArray(rawBitsPerSample) ? rawBitsPerSample[0] : rawBitsPerSample;
      const dtype = dtypeFromSampleFormat(sampleFormat, bitsPerSample);

      raster.width = width;
      raster.height = height;
      raster.bandCount = samples;
      raster.dataType = dtype;
      raster.metadataSource = 'geotiff-js';

      try {
        const bbox = img.getBoundingBox();
        if (bbox && bbox.length === 4 && bbox.every((n) => Number.isFinite(n))) {
          raster.bounds = [bbox[0], bbox[1], bbox[2], bbox[3]];
        }
      } catch {
        warnings.push('No geospatial bounding box tags found in TIFF header.');
      }

      try {
        const res = img.getResolution();
        if (res && res.length >= 2 && Number.isFinite(res[0]) && Number.isFinite(res[1])) {
          raster.pixelSizeX = Math.abs(res[0]);
          raster.pixelSizeY = Math.abs(res[1]);
        }
      } catch {
        warnings.push('Pixel scale / resolution tag unavailable.');
      }

      try {
        const geoKeys = img.getGeoKeys();
        if (geoKeys?.ProjectedCSTypeGeoKey) {
          raster.crs = `EPSG:${geoKeys.ProjectedCSTypeGeoKey}`;
          if (raster.pixelSizeX) {
            raster.estimatedGsdMeters = Number(raster.pixelSizeX.toFixed(3));
          }
        } else if (geoKeys?.GeographicTypeGeoKey) {
          raster.crs = `EPSG:${geoKeys.GeographicTypeGeoKey}`;
          if (raster.pixelSizeX && raster.bounds) {
            const midLatRad = (((raster.bounds[1] + raster.bounds[3]) / 2) * Math.PI) / 180;
            const metersPerDegLon = 111320 * Math.cos(midLatRad);
            raster.estimatedGsdMeters = Number(Math.abs(raster.pixelSizeX * metersPerDegLon).toFixed(3));
          }
        } else {
          warnings.push('No EPSG CRS GeoKey detected; raster may require georeferencing.');
        }
      } catch {
        warnings.push('Unable to read GeoKeys for CRS extraction.');
      }

      try {
        const nd = img.getGDALNoData();
        raster.noDataValue = nd !== null && nd !== undefined ? nd : null;
      } catch {
        raster.noDataValue = null;
      }

      const bands: RasterBandInfo[] = [];
      for (let i = 0; i < samples; i++) {
        bands.push({ index: i + 1, name: `Band ${i + 1}`, dtype, min: null, max: null, mean: null });
      }
      raster.bands = bands;
    } catch (err) {
      warnings.push(`GeoTIFF parsing error: ${err instanceof Error ? err.message : 'Unable to parse TIFF headers.'}`);
      warnings.push('Connect the Python Rasterio service for full GDAL/GeoTIFF band inspection.');
    }
  } else {
    warnings.push(
      'JPEG2000 (.jp2/.j2k) header inspection requires Python Rasterio/GDAL. File saved safely for backend processing.'
    );
  }

  return raster;
}

async function startServer() {
  const app = express();

  // Explicit CORS allowlist (never wildcard on authenticated routes)
  if (ALLOWED_ORIGINS.length > 0) {
    app.use((req, res, next) => {
      const origin = req.headers.origin;
      if (origin && ALLOWED_ORIGINS.includes(origin)) {
        res.setHeader('Access-Control-Allow-Origin', origin);
        res.setHeader('Vary', 'Origin');
        res.setHeader('Access-Control-Allow-Methods', 'GET,POST,PUT,DELETE,OPTIONS');
        res.setHeader('Access-Control-Allow-Headers', 'Content-Type, Authorization');
      }
      if (req.method === 'OPTIONS') {
        res.sendStatus(204);
        return;
      }
      next();
    });
  }

  app.use(express.json({ limit: '10mb' }));

  // ---------- Authentication Routes ----------
  app.get('/api/auth/status', (req, res) => {
    const status: AuthStatus = {
      authRequired: isAuthConfigured(),
      needsSetup: !ENV_ADMIN_PASSCODE && !state.adminHash,
      envPasscodeConfigured: Boolean(ENV_ADMIN_PASSCODE),
      authenticated: verifySessionToken(req.headers.authorization),
    };
    res.json(status);
  });

  app.post('/api/auth/claim', (req, res) => {
    if (ENV_ADMIN_PASSCODE || state.adminHash) {
      res.status(409).json({ error: 'Operator passcode is already configured.' });
      return;
    }
    const { password } = req.body as { password?: string };
    if (!password || password.length < 8) {
      res.status(400).json({ error: 'Passcode must be at least 8 characters.' });
      return;
    }
    state.adminHash = hashPassword(password);
    saveState();
    res.json({ token: createSessionToken(), authenticated: true });
  });

  app.post('/api/auth/login', (req, res) => {
    const { password } = req.body as { password?: string };
    if (!password) {
      res.status(400).json({ error: 'Passcode is required.' });
      return;
    }
    let valid = false;
    if (ENV_ADMIN_PASSCODE) {
      valid = safeEqualHex(password, ENV_ADMIN_PASSCODE);
    } else if (state.adminHash) {
      const attempt = hashPassword(password, state.adminHash.salt);
      valid = safeEqualHex(attempt.hash, state.adminHash.hash);
    }
    if (!valid) {
      res.status(401).json({ error: 'Invalid operator passcode.' });
      return;
    }
    res.json({ token: createSessionToken(), authenticated: true });
  });

  // ---------- Health, Storage & Dashboard ----------
  app.get('/api/health', async (_req, res) => {
    const health = await probeSystemHealth();
    res.json(health);
  });

  app.get('/api/storage/status', async (_req, res) => {
    const pyRes = await fetchPython('/storage/status', undefined, 2500);
    if (pyRes && pyRes.ok) {
      res.json(await pyRes.json());
      return;
    }
    res.json({
      mode: 'local',
      bucketName: null,
      prefix: null,
      gcsLibraryInstalled: false,
      gcsError: 'Python FastAPI service offline.',
      localDataDir: DATA_DIR,
    } satisfies StorageStatus);
  });

  app.post('/api/storage/sync-models', requireOperatorIfConfigured, async (_req, res) => {
    const pyRes = await fetchPython('/storage/sync-models', { method: 'POST' }, 15000);
    if (!pyRes) {
      res.status(503).json({ error: 'Python ML service is offline.' });
      return;
    }
    const body = await pyRes.json().catch(() => ({ error: 'Invalid response' }));
    res.status(pyRes.status).json(body);
  });

  app.get('/api/dashboard', async (_req, res) => {
    const health = await probeSystemHealth();
    const localCheckpoints = scanLocalCheckpoints();
    state.checkpoints = localCheckpoints;

    let trainingState: TrainingStatus['state'] = 'idle';
    if (health.pythonServiceConnected) {
      const trRes = await fetchPython('/training/status', undefined, 1500);
      if (trRes && trRes.ok) {
        const tr = (await trRes.json()) as { state?: TrainingStatus['state'] };
        if (tr.state) trainingState = tr.state;
      }
    }

    const registeredDatasets = state.datasets.filter((d) => d.availableSamples > 0 || d.downloadStatus === 'verified');
    const latestRaster = state.rasters[0] || null;
    const latestInference = state.inferences[0] || null;
    const latestJob = state.jobs.find((j) => j.durationMs !== undefined) || null;

    const summary: DashboardSummary = {
      health,
      rasterCount: state.rasters.length,
      processedCount: state.inferences.length,
      checkpointCount: localCheckpoints.length,
      modelStatus: localCheckpoints.length > 0 ? 'TRAINED CHECKPOINT AVAILABLE' : 'MODEL NOT TRAINED',
      datasetStatus: registeredDatasets.length > 0 ? `${registeredDatasets.length} REGISTERED` : 'NO DATASET REGISTERED',
      validationStatus:
        latestInference && latestInference.metrics.referenceAvailable ? 'REFERENCE VALIDATED' : 'NOT EVALUATED',
      inputResolutionM: latestRaster?.estimatedGsdMeters ?? null,
      outputResolutionM: latestInference?.outputSamplingResolutionM ?? null,
      lastProcessingDurationMs: latestJob?.durationMs ?? null,
      recentJobs: state.jobs.slice(0, 10),
      rasters: state.rasters,
      trainingState,
    };
    res.json(summary);
  });

  // ---------- Upload, Outputs & Previews ----------
  app.post('/api/rasters/upload', requireOperatorIfConfigured, upload.single('file'), async (req, res) => {
    if (!req.file) {
      res.status(400).json({ error: 'No raster file provided.' });
      return;
    }

    const startedAt = Date.now();
    const filePath = safeResolveInside(UPLOADS_DIR, req.file.filename);
    if (!filePath) {
      res.status(400).json({ error: 'Invalid upload destination.' });
      return;
    }

    const health = await probeSystemHealth();
    let raster: UploadedRaster | null = null;

    if (health.pythonServiceConnected) {
      try {
        const formData = new FormData();
        const fileBlob = new Blob([fs.readFileSync(filePath)]);
        formData.append('file', fileBlob, req.file.originalname);
        const pyRes = await fetchPython('/upload', { method: 'POST', body: formData }, 30000);
        if (pyRes && pyRes.ok) {
          const pyData = (await pyRes.json()) as UploadedRaster;
          raster = { ...pyData, storedFilename: req.file.filename };
        }
      } catch {
        // Fallback to local geotiff-js header extraction
      }
    }

    if (!raster) {
      raster = await extractGeoTiffMetadata(filePath, req.file.originalname, req.file.filename, req.file.size);
    }

    const job: ProcessingJob = {
      id: crypto.randomUUID(),
      type: 'upload',
      status: 'completed',
      rasterId: raster.id,
      createdAt: new Date(startedAt).toISOString(),
      completedAt: new Date().toISOString(),
      durationMs: Date.now() - startedAt,
      summary: `Uploaded ${raster.originalFilename} (${raster.format}, ${(raster.fileSizeBytes / 1024).toFixed(1)} KB)`,
    };

    state.rasters.unshift(raster);
    state.jobs.unshift(job);
    saveState();

    res.status(201).json({ raster, job });
  });

  app.get('/api/rasters', (_req, res) => {
    res.json({ rasters: state.rasters });
  });

  app.get('/api/rasters/:id/raw', (req, res) => {
    const raster = state.rasters.find((r) => r.id === req.params.id);
    if (!raster) {
      res.status(404).json({ error: 'Raster not found.' });
      return;
    }
    const filePath = safeResolveInside(UPLOADS_DIR, raster.storedFilename);
    if (!filePath || !fs.existsSync(filePath)) {
      res.status(404).json({ error: 'Raster file missing on disk.' });
      return;
    }
    res.sendFile(filePath);
  });

  app.delete('/api/rasters/:id', requireOperatorIfConfigured, (req, res) => {
    const idx = state.rasters.findIndex((r) => r.id === req.params.id);
    if (idx === -1) {
      res.status(404).json({ error: 'Raster not found.' });
      return;
    }
    const [removed] = state.rasters.splice(idx, 1);
    const filePath = safeResolveInside(UPLOADS_DIR, removed.storedFilename);
    if (filePath && fs.existsSync(filePath)) {
      fs.unlinkSync(filePath);
    }
    saveState();
    res.json({ deleted: removed.id });
  });

  app.get('/api/previews/:filename', async (req, res) => {
    const fname = path.basename(req.params.filename);
    const pyRes = await fetchPython(`/previews/${encodeURIComponent(fname)}`, undefined, 10000);
    if (pyRes && pyRes.ok) {
      const buf = Buffer.from(await pyRes.arrayBuffer());
      res.setHeader('Content-Type', 'image/png');
      res.send(buf);
      return;
    }
    res.status(404).json({ error: 'Preview not found.' });
  });

  app.get('/api/outputs/:filename', async (req, res) => {
    const fname = path.basename(req.params.filename);
    const pyRes = await fetchPython(`/outputs/${encodeURIComponent(fname)}`, undefined, 30000);
    if (pyRes && pyRes.ok) {
      const buf = Buffer.from(await pyRes.arrayBuffer());
      res.setHeader('Content-Type', 'image/tiff');
      res.setHeader('Content-Disposition', `attachment; filename="${fname}"`);
      res.send(buf);
      return;
    }
    res.status(404).json({ error: 'Output GeoTIFF not found.' });
  });

  // ---------- Preprocessing ----------
  app.post('/api/preprocess', requireOperatorIfConfigured, async (req, res) => {
    const { rasterId, bands, patchSize, normalize } = req.body as {
      rasterId?: string;
      bands?: number[];
      patchSize?: number;
      normalize?: boolean;
    };

    const raster = state.rasters.find((r) => r.id === rasterId);
    if (!raster) {
      res.status(404).json({ error: 'Selected raster was not found.' });
      return;
    }

    const health = await probeSystemHealth();
    if (health.pythonServiceConnected) {
      const pyRes = await fetchPython(
        '/preprocess',
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            raster_id: raster.id,
            filename: raster.storedFilename,
            bands: bands || [],
            patch_size: patchSize || 128,
            normalize: normalize !== false,
          }),
        },
        60000
      );
      if (pyRes && pyRes.ok) {
        const result = (await pyRes.json()) as ProcessingJob;
        raster.preprocessingStatus = result.status === 'completed' ? 'completed' : 'failed';
        raster.lastJobId = result.id;
        state.jobs.unshift(result);
        saveState();
        res.json(result);
        return;
      }
      const errText = pyRes ? await pyRes.text() : 'Python service request failed';
      res.status(502).json({ error: `Python Rasterio preprocessing failed: ${errText}` });
      return;
    }

    res.status(503).json({
      error:
        'Python Rasterio/GDAL preprocessing service is offline. Deploy or start backend/app.py to execute cloud-masking, reflectance normalization, spatial alignment, and patch tiling.',
    });
  });

  // ---------- Dataset Manager ----------
  app.get('/api/datasets', (_req, res) => {
    res.json({ datasets: state.datasets });
  });

  app.post('/api/datasets/:id/verify', requireOperatorIfConfigured, async (req, res) => {
    const dataset = state.datasets.find((d) => d.id === req.params.id);
    if (!dataset) {
      res.status(404).json({ error: 'Dataset entry not found.' });
      return;
    }
    const { directoryPath } = req.body as { directoryPath?: string };
    if (directoryPath) {
      const resolved = safeResolveInside(DATA_DIR, path.relative(DATA_DIR, path.resolve(directoryPath)));
      if (!resolved) {
        res.status(400).json({ error: `Dataset directory must reside inside DATA_DIR (${DATA_DIR}).` });
        return;
      }
      dataset.directoryPath = resolved;
    }

    const scan = scanLocalDatasetFolder(dataset.directoryPath);
    dataset.availableSamples = scan.fileCount;
    dataset.lastCheckedAt = new Date().toISOString();
    dataset.integrityErrors = scan.errors;
    if (scan.fileCount > 0) {
      dataset.downloadStatus = 'verified';
      dataset.extractionStatus = scan.validExtensions.some((e) => ['.tif', '.tiff', '.jp2', '.j2k'].includes(e))
        ? 'extracted'
        : 'not_extracted';
    } else {
      dataset.downloadStatus = 'not_downloaded';
      dataset.extractionStatus = 'not_extracted';
    }
    saveState();
    res.json({ dataset, scan });
  });

  // ---------- Training Pipeline ----------
  app.get('/api/training/status', async (_req, res) => {
    const health = await probeSystemHealth();
    if (health.pythonServiceConnected) {
      const pyRes = await fetchPython('/training/status', undefined, 2500);
      if (pyRes && pyRes.ok) {
        const pyStatus = await pyRes.json();
        res.json({ ...pyStatus, pythonBackendConnected: true });
        return;
      }
    }
    const fallback: TrainingStatus = {
      state: 'idle',
      jobId: null,
      deviceAvailable: 'Unknown (Python PyTorch service offline)',
      gpuAvailable: false,
      pythonBackendConnected: false,
      currentEpoch: 0,
      totalEpochs: 0,
      config: null,
      history: [],
      logs: [
        'Python PyTorch training backend is not connected.',
        'Deploy backend/app.py to Cloud Run or run backend/run_local.bat to execute real EDSR training.',
      ],
      error: null,
      startedAt: null,
      updatedAt: null,
    };
    res.json(fallback);
  });

  app.post('/api/training/start', requireOperatorIfConfigured, async (req, res) => {
    const health = await probeSystemHealth();
    if (!health.pythonServiceConnected) {
      res.status(503).json({
        error:
          'Cannot start training: Python PyTorch FastAPI service is not reachable. Training is never simulated in the web runtime.',
      });
      return;
    }
    const pyRes = await fetchPython(
      '/training/start',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(req.body),
      },
      15000
    );
    if (!pyRes) {
      res.status(502).json({ error: 'Failed to reach Python training endpoint.' });
      return;
    }
    const body = await pyRes.json().catch(() => ({ error: 'Invalid response from Python service.' }));
    res.status(pyRes.status).json(body);
  });

  app.post('/api/training/stop', requireOperatorIfConfigured, async (_req, res) => {
    const health = await probeSystemHealth();
    if (!health.pythonServiceConnected) {
      res.status(503).json({ error: 'Python PyTorch service is offline.' });
      return;
    }
    const pyRes = await fetchPython('/training/stop', { method: 'POST' }, 5000);
    if (!pyRes) {
      res.status(502).json({ error: 'Failed to reach Python training stop endpoint.' });
      return;
    }
    const body = await pyRes.json().catch(() => ({ error: 'Invalid response' }));
    res.status(pyRes.status).json(body);
  });

  // ---------- Checkpoints & Inference ----------
  app.get('/api/checkpoints', async (_req, res) => {
    const health = await probeSystemHealth();
    if (health.pythonServiceConnected) {
      const pyRes = await fetchPython('/checkpoints', undefined, 5000);
      if (pyRes && pyRes.ok) {
        res.json(await pyRes.json());
        return;
      }
    }
    const local = scanLocalCheckpoints();
    state.checkpoints = local;
    res.json({ checkpoints: local });
  });

  app.post('/api/inference', requireOperatorIfConfigured, async (req, res) => {
    const health = await probeSystemHealth();
    if (!health.pythonServiceConnected) {
      res.status(503).json({
        error:
          'Super-resolution inference requires the Python PyTorch/Rasterio backend and a trained EDSR checkpoint. Bicubic interpolation is never substituted for AI inference.',
      });
      return;
    }
    const pyRes = await fetchPython(
      '/inference',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(req.body),
      },
      120000
    );
    if (!pyRes) {
      res.status(502).json({ error: 'Failed to reach Python inference endpoint.' });
      return;
    }
    const data = await pyRes.json().catch(() => ({ error: 'Invalid inference response' }));
    if (pyRes.ok && data.id) {
      state.inferences.unshift(data as InferenceRecord);
      saveState();
    }
    res.status(pyRes.status).json(data);
  });

  app.get('/api/inferences', (_req, res) => {
    res.json({ inferences: state.inferences });
  });

  // ---------- Domain Analysis ----------
  app.post('/api/analysis/:module', requireOperatorIfConfigured, async (req, res) => {
    const mod = req.params.module;
    if (!['agriculture', 'urban', 'disaster', 'change-detection', 'trust-layer'].includes(mod)) {
      res.status(400).json({ error: 'Unknown analysis module.' });
      return;
    }
    const health = await probeSystemHealth();
    if (!health.pythonServiceConnected) {
      res.status(503).json({
        error: `Analysis module '${mod}' requires the Python FastAPI geospatial service (Rasterio/NumPy/OpenCV/PyTorch) to run on actual uploaded rasters.`,
      });
      return;
    }
    const pyRes = await fetchPython(
      `/analysis/${mod}`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(req.body),
      },
      45000
    );
    if (!pyRes) {
      res.status(502).json({ error: 'Failed to communicate with Python analysis endpoint.' });
      return;
    }
    const data = await pyRes.json().catch(() => ({ error: 'Invalid response from Python service.' }));
    if (pyRes.ok && mod !== 'trust-layer') {
      state.analyses.unshift(data as AnalysisResult);
      saveState();
    }
    res.status(pyRes.status).json(data);
  });

  // ---------- Jobs ----------
  app.get('/api/jobs', async (_req, res) => {
    const pyRes = await fetchPython('/jobs', undefined, 2500);
    if (pyRes && pyRes.ok) {
      const pyJobs = (await pyRes.json()) as { jobs?: ProcessingJob[] };
      res.json({ jobs: [...(pyJobs.jobs || []), ...state.jobs].slice(0, 100) });
      return;
    }
    res.json({ jobs: state.jobs });
  });

  app.get('/api/jobs/:id', async (req, res) => {
    const local = state.jobs.find((j) => j.id === req.params.id);
    if (local) {
      res.json(local);
      return;
    }
    const pyRes = await fetchPython(`/jobs/${encodeURIComponent(req.params.id)}`, undefined, 2500);
    if (pyRes && pyRes.ok) {
      res.json(await pyRes.json());
      return;
    }
    res.status(404).json({ error: 'Job not found.' });
  });

  app.get('/api/analyses', (_req, res) => {
    res.json({ analyses: state.analyses });
  });

  // ---------- Settings ----------
  app.get('/api/settings', (_req, res) => {
    res.json(state.settings);
  });

  app.put('/api/settings', requireOperatorIfConfigured, (req, res) => {
    const { pythonServiceUrl, defaultDevice } = req.body as {
      pythonServiceUrl?: string;
      defaultDevice?: 'auto' | 'cuda' | 'cpu';
    };
    if (pythonServiceUrl) {
      const validated = validateServiceUrl(pythonServiceUrl);
      if (!validated) {
        res.status(400).json({
          error: 'Only loopback URLs (localhost / 127.0.0.1), Cloud Run (*.run.app) HTTPS URLs, or the server env host are permitted.',
        });
        return;
      }
      state.settings.pythonServiceUrl = validated;
    }
    if (defaultDevice && ['auto', 'cuda', 'cpu'].includes(defaultDevice)) {
      state.settings.defaultDevice = defaultDevice;
    }
    saveState();
    res.json(state.settings);
  });

  // ---------- Vite Dev / Static Prod Serving ----------
  if (process.env.NODE_ENV !== 'production') {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(process.cwd(), 'dist');
    app.use(express.static(distDir));
    app.use((_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`Sentinel Bharat AI server listening on http://localhost:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start Sentinel Bharat AI server:', err);
  process.exit(1);
});
