export type RouteId =
  | 'landing'
  | 'dashboard'
  | 'upload'
  | 'preprocessing'
  | 'super-resolution'
  | 'trust-layer'
  | 'agriculture'
  | 'urban'
  | 'disaster'
  | 'change-detection'
  | 'reports'
  | 'training'
  | 'datasets'
  | 'settings';

export interface RasterBandInfo {
  index: number;
  name: string;
  dtype: string;
  min?: number | null;
  max?: number | null;
  mean?: number | null;
}

export interface UploadedRaster {
  id: string;
  originalFilename: string;
  storedFilename: string;
  format: 'GeoTIFF' | 'JP2' | 'J2K';
  fileSizeBytes: number;
  uploadedAt: string;
  width: number | null;
  height: number | null;
  bandCount: number | null;
  crs: string | null;
  bounds: [number, number, number, number] | null; // [minLon, minLat, maxLon, maxLat]
  pixelSizeX: number | null;
  pixelSizeY: number | null;
  estimatedGsdMeters: number | null;
  noDataValue: string | number | null;
  dataType: string | null;
  bands: RasterBandInfo[];
  metadataSource: 'rasterio' | 'geotiff-js' | 'header-unavailable';
  isTestFixture?: boolean;
  previewUrl?: string | null;
  warnings: string[];
  preprocessingStatus: 'pending' | 'completed' | 'failed';
  lastJobId?: string | null;
}

export interface PreprocessingStageResult {
  stage: string;
  status: 'pending' | 'running' | 'completed' | 'skipped' | 'failed';
  detail: string;
  durationMs?: number;
}

export interface ProcessingJob {
  id: string;
  type: 'upload' | 'preprocess' | 'training' | 'inference' | 'validation' | 'analysis';
  status: 'queued' | 'running' | 'completed' | 'failed' | 'stopped';
  rasterId?: string;
  createdAt: string;
  completedAt?: string;
  durationMs?: number;
  summary: string;
  error?: string;
  stages?: PreprocessingStageResult[];
}

export interface DatasetEntry {
  id: 'sen2venus' | 'bigearthnet' | 'spacenet' | 'sentinel2_l2a';
  name: string;
  shortPurpose: string;
  source: string;
  downloadUrl: string;
  approxSize: string;
  license: string;
  compatibilityStatus: 'paired-sr-10m-to-5m' | 'downstream-classification-only' | 'downstream-urban-requires-registration' | 'inference-source';
  compatibilityNote: string;
  directoryPath: string;
  downloadStatus: 'not_downloaded' | 'user_registered' | 'verified';
  extractionStatus: 'not_extracted' | 'extracted' | 'error';
  availableSamples: number;
  lastCheckedAt: string | null;
  integrityErrors: string[];
  recommendedSplit?: { train: number; val: number; test: number } | null;
}

export interface TrainingConfig {
  datasetId: 'sen2venus';
  datasetPath: string;
  architecture: 'EDSR-baseline';
  scale: 2; // 10m -> 5m supervised benchmark for SEN2VENµS
  epochs: number;
  batchSize: number;
  learningRate: number;
  optimizer: 'Adam' | 'AdamW';
  lossFunction: 'L1';
  device: 'auto' | 'cuda' | 'cpu';
  checkpointDir: string;
  valFrequency: number;
  seed: number;
}

export interface TrainingEpochLog {
  epoch: number;
  trainLoss: number;
  valLoss?: number;
  psnrDb?: number;
  ssim?: number;
  elapsedSeconds: number;
}

export interface TrainingStatus {
  state: 'idle' | 'running' | 'paused' | 'completed' | 'failed' | 'stopped';
  jobId: string | null;
  deviceAvailable: string;
  gpuAvailable: boolean;
  pythonBackendConnected: boolean;
  currentEpoch: number;
  totalEpochs: number;
  config: TrainingConfig | null;
  history: TrainingEpochLog[];
  logs: string[];
  error: string | null;
  startedAt: string | null;
  updatedAt: string | null;
}

export interface ModelCheckpoint {
  id: string;
  filename: string;
  path: string;
  architecture: string;
  scale: number;
  dataset: string;
  epochsTrained: number;
  valLoss: number | null;
  valPsnr: number | null;
  valSsim: number | null;
  createdAt: string;
  sizeBytes: number;
}

export interface ValidationMetrics {
  psnrDb: number | null;
  ssim: number | null;
  samDeg: number | null;
  ergas: number | null;
  referenceAvailable: boolean;
  referenceDescription: string;
  evaluatedAt: string | null;
  method: string;
}

export interface InferenceRecord {
  id: string;
  rasterId: string;
  checkpointId: string;
  outputFilename: string;
  outputPath: string;
  inputResolutionM: number | null;
  trainingRefResolutionM: number | null;
  outputSamplingResolutionM: number | null;
  validatedEffectiveDetail: string;
  createdAt: string;
  durationMs: number;
  metrics: ValidationMetrics;
  previewUrl?: string | null;
  originalPreviewUrl?: string | null;
  trustHeatmapUrl?: string | null;
  trustSummary?: {
    method: string;
    highConfidencePct: number | null;
    moderateConfidencePct: number | null;
    lowerConfidencePct: number | null;
    notEvaluatedPct: number;
  };
}

export interface AuthStatus {
  authRequired: boolean;
  needsSetup: boolean;
  envPasscodeConfigured: boolean;
  authenticated: boolean;
}

export interface StorageStatus {
  mode: 'gcs' | 'local';
  bucketName: string | null;
  prefix: string | null;
  gcsLibraryInstalled: boolean;
  gcsError: string | null;
  localDataDir: string;
  gcsCheckpoints?: Array<{ name: string; path: string; sizeBytes: number; updatedAt: string | null }>;
  gcsUploads?: number;
  gcsOutputs?: number;
}

export interface SystemHealth {
  nodeServer: 'online';
  pythonServiceConnected: boolean;
  pythonServiceUrl: string;
  pythonServiceError: string | null;
  pythonVersion: string | null;
  pytorchAvailable: boolean;
  gpuAvailable: boolean;
  rasterioAvailable: boolean;
  gdalAvailable: boolean;
  dataDir: string;
  diskFreeGb: number | null;
  storage?: StorageStatus;
}

export interface DashboardSummary {
  health: SystemHealth;
  rasterCount: number;
  processedCount: number;
  checkpointCount: number;
  modelStatus: 'MODEL NOT TRAINED' | 'TRAINED CHECKPOINT AVAILABLE';
  datasetStatus: 'NO DATASET REGISTERED' | string;
  validationStatus: 'NOT EVALUATED' | 'REFERENCE VALIDATED';
  inputResolutionM: number | null;
  outputResolutionM: number | null;
  lastProcessingDurationMs: number | null;
  recentJobs: ProcessingJob[];
  rasters: UploadedRaster[];
  trainingState: TrainingStatus['state'];
}

export interface AnalysisResult {
  module: 'agriculture' | 'urban' | 'disaster' | 'change-detection';
  rasterId: string;
  secondaryRasterId?: string;
  algorithm: string;
  computedAt: string;
  metrics: Record<string, number | string | null>;
  notes: string[];
  warning: string | null;
}
