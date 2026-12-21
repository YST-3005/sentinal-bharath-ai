import { useCallback, useEffect, useState } from 'react';
import { AppShell } from './components/layout/AppShell';
import { LandingPage } from './components/pages/LandingPage';
import { DashboardPage } from './components/pages/DashboardPage';
import { UploadImageryPage } from './components/pages/UploadImageryPage';
import { PreprocessingPage } from './components/pages/PreprocessingPage';
import { SuperResolutionPage } from './components/pages/SuperResolutionPage';
import { TrustLayerPage } from './components/pages/TrustLayerPage';
import { DomainAnalysisPage } from './components/pages/DomainAnalysisPage';
import { ReportsPage } from './components/pages/ReportsPage';
import { ModelTrainingPage } from './components/pages/ModelTrainingPage';
import { DatasetManagerPage } from './components/pages/DatasetManagerPage';
import { SystemSettingsPage } from './components/pages/SystemSettingsPage';
import { api } from './services/api';
import type {
  AnalysisResult,
  DashboardSummary,
  DatasetEntry,
  InferenceRecord,
  ModelCheckpoint,
  RouteId,
} from './types/platform';

export default function App() {
  const [activeRoute, setActiveRoute] = useState<RouteId>('landing');
  const [summary, setSummary] = useState<DashboardSummary | null>(null);
  const [datasets, setDatasets] = useState<DatasetEntry[]>([]);
  const [checkpoints, setCheckpoints] = useState<ModelCheckpoint[]>([]);
  const [inferences, setInferences] = useState<InferenceRecord[]>([]);
  const [analyses, setAnalyses] = useState<AnalysisResult[]>([]);
  const [loading, setLoading] = useState(true);

  const refreshAll = useCallback(async () => {
    setLoading(true);
    try {
      const [sumRes, dsRes, ckptRes, infRes, anaRes] = await Promise.all([
        api.getDashboard(),
        api.getDatasets(),
        api.getCheckpoints(),
        api.getInferences(),
        api.getAnalyses(),
      ]);
      setSummary(sumRes);
      setDatasets(dsRes.datasets);
      setCheckpoints(ckptRes.checkpoints);
      setInferences(infRes.inferences);
      setAnalyses(anaRes.analyses);
    } catch {
      // Keep UI functional even if a single request fails
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void refreshAll();
  }, [refreshAll]);

  if (activeRoute === 'landing') {
    return <LandingPage onLaunch={() => setActiveRoute('dashboard')} />;
  }

  const rasters = summary?.rasters || [];

  return (
    <AppShell
      activeRoute={activeRoute}
      onNavigate={setActiveRoute}
      health={summary?.health || null}
    >
      {activeRoute === 'dashboard' && (
        <DashboardPage summary={summary} loading={loading} onNavigate={setActiveRoute} />
      )}
      {activeRoute === 'upload' && (
        <UploadImageryPage rasters={rasters} onRefresh={() => void refreshAll()} />
      )}
      {activeRoute === 'preprocessing' && (
        <PreprocessingPage rasters={rasters} onRefresh={() => void refreshAll()} />
      )}
      {activeRoute === 'super-resolution' && (
        <SuperResolutionPage
          rasters={rasters}
          checkpoints={checkpoints}
          inferences={inferences}
          onRefresh={() => void refreshAll()}
        />
      )}
      {activeRoute === 'trust-layer' && <TrustLayerPage inferences={inferences} />}
      {activeRoute === 'agriculture' && (
        <DomainAnalysisPage
          module="agriculture"
          rasters={rasters}
          analyses={analyses}
          onRefresh={() => void refreshAll()}
        />
      )}
      {activeRoute === 'urban' && (
        <DomainAnalysisPage
          module="urban"
          rasters={rasters}
          analyses={analyses}
          onRefresh={() => void refreshAll()}
        />
      )}
      {activeRoute === 'disaster' && (
        <DomainAnalysisPage
          module="disaster"
          rasters={rasters}
          analyses={analyses}
          onRefresh={() => void refreshAll()}
        />
      )}
      {activeRoute === 'change-detection' && (
        <DomainAnalysisPage
          module="change-detection"
          rasters={rasters}
          analyses={analyses}
          onRefresh={() => void refreshAll()}
        />
      )}
      {activeRoute === 'reports' && (
        <ReportsPage
          summary={summary}
          rasters={rasters}
          checkpoints={checkpoints}
          inferences={inferences}
          analyses={analyses}
        />
      )}
      {activeRoute === 'training' && (
        <ModelTrainingPage
          datasets={datasets}
          checkpoints={checkpoints}
          onRefresh={() => void refreshAll()}
        />
      )}
      {activeRoute === 'datasets' && (
        <DatasetManagerPage datasets={datasets} onRefresh={() => void refreshAll()} />
      )}
      {activeRoute === 'settings' && (
        <SystemSettingsPage health={summary?.health || null} onRefresh={() => void refreshAll()} />
      )}
    </AppShell>
  );
}
