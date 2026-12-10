import { useCallback, useEffect, useRef, useState } from "react";
import { bioSoundApi } from "./api/client";
import { AudioAnalyzer } from "./components/AudioAnalyzer";
import { Dashboard } from "./components/Dashboard";
import { HeaderBar } from "./components/HeaderBar";
import { MLLab } from "./components/MLLab";
import { Observations } from "./components/Observations";
import { Sidebar } from "./components/Sidebar";
import { SpeciesExplorer } from "./components/SpeciesExplorer";
import type {
  AnalysisResultsResponse,
  FeedbackAction,
  HealthResponse,
  ModelMetricsResponse,
  NavTab,
  RecordingSummaryOut,
  SpeciesItem,
} from "./types/api";

const TAB_TITLES: Record<NavTab, string> = {
  dashboard: "Dashboard Overview",
  analyzer: "Audio Analyzer",
  species: "Species Explorer",
  observations: "Observation History",
  "ml-lab": "ML Lab & Metrics",
};

export function App() {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [activeTab, setActiveTab] = useState<NavTab>("analyzer");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [species, setSpecies] = useState<SpeciesItem[]>([]);
  const [recordings, setRecordings] = useState<RecordingSummaryOut[]>([]);
  const [metrics, setMetrics] = useState<ModelMetricsResponse | null>(null);
  const [currentResult, setCurrentResult] = useState<AnalysisResultsResponse | null>(null);
  const [isBusy, setIsBusy] = useState(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const loadWorkspaceData = useCallback(async () => {
    try {
      const [h, sp, recs, m] = await Promise.all([
        bioSoundApi.getHealth(),
        bioSoundApi.getSpecies(),
        bioSoundApi.listRecordings(50),
        bioSoundApi.getModelMetrics(),
      ]);
      setHealth(h);
      setSpecies(sp.classes);
      setRecordings(recs);
      setMetrics(m);
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Failed to connect to BioSound API";
      setErrorMessage(msg);
    }
  }, []);

  useEffect(() => {
    void loadWorkspaceData();
  }, [loadWorkspaceData]);

  const pollResultsUntilDone = useCallback(
    async (recordingId: string) => {
      for (let attempt = 0; attempt < 60; attempt += 1) {
        const res = await bioSoundApi.getAnalysisResults(recordingId);
        setCurrentResult(res);
        if (res.status === "completed" || res.status === "failed") {
          await loadWorkspaceData();
          return;
        }
        await new Promise((resolve) => setTimeout(resolve, 600));
      }
    },
    [loadWorkspaceData]
  );

  const handleUploadFile = async (file: File) => {
    setErrorMessage(null);
    setIsBusy(true);
    setActiveTab("analyzer");
    try {
      const uploaded = await bioSoundApi.uploadRecording(file);
      await bioSoundApi.triggerAnalysis(uploaded.recording_id);
      await pollResultsUntilDone(uploaded.recording_id);
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : "Upload or analysis failed");
    } finally {
      setIsBusy(false);
    }
  };

  const handleOpenRecording = async (recordingId: string) => {
    setErrorMessage(null);
    setActiveTab("analyzer");
    try {
      const res = await bioSoundApi.getAnalysisResults(recordingId);
      setCurrentResult(res);
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : "Failed to load recording");
    }
  };

  const handleSubmitFeedback = async (payload: {
    detectionId: string;
    action: FeedbackAction;
    correctedCode?: string;
    notes?: string;
  }) => {
    if (!currentResult) return;
    await bioSoundApi.submitFeedback({
      recording_id: currentResult.recording_id,
      detection_id: payload.detectionId,
      action: payload.action,
      corrected_ebird_code: payload.correctedCode ?? null,
      notes: payload.notes ?? null,
    });
    const [refreshed, refreshedMetrics] = await Promise.all([
      bioSoundApi.getAnalysisResults(currentResult.recording_id),
      bioSoundApi.getModelMetrics(),
    ]);
    setCurrentResult(refreshed);
    setMetrics(refreshedMetrics);
  };

  const handleExportReport = () => {
    if (!currentResult) return;
    const blob = new Blob([JSON.stringify(currentResult, null, 2)], {
      type: "application/json",
    });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = `${currentResult.filename.replace(/\.[^.]+$/, "")}_report.json`;
    anchor.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="flex h-screen w-screen overflow-hidden bg-acoustic-bg text-slate-100">
      <Sidebar activeTab={activeTab} onSelectTab={setActiveTab} health={health} />

      <div className="flex flex-1 flex-col overflow-hidden">
        <HeaderBar
          title={TAB_TITLES[activeTab]}
          currentResult={currentResult}
          isBusy={isBusy}
          onTriggerUploadPicker={() => fileInputRef.current?.click()}
          onExportReport={handleExportReport}
        />

        <input
          ref={fileInputRef}
          type="file"
          accept=".wav,.mp3,.ogg,.flac,audio/*"
          className="hidden"
          onChange={(e) => {
            const file = e.target.files?.[0];
            if (file) {
              void handleUploadFile(file);
              e.target.value = "";
            }
          }}
        />

        <main className="flex flex-1 flex-col overflow-y-auto">
          {activeTab === "analyzer" && (
            <AudioAnalyzer
              result={currentResult}
              speciesCatalog={species}
              isUploading={isBusy}
              errorMessage={errorMessage}
              onUploadFile={(f) => void handleUploadFile(f)}
              onSubmitFeedback={handleSubmitFeedback}
            />
          )}
          {activeTab === "dashboard" && (
            <Dashboard
              recordings={recordings}
              metrics={metrics}
              speciesCount={species.length || 16}
              onNavigate={setActiveTab}
              onOpenRecording={(id) => void handleOpenRecording(id)}
            />
          )}
          {activeTab === "species" && <SpeciesExplorer species={species} />}
          {activeTab === "observations" && (
            <Observations
              recordings={recordings}
              onOpenRecording={(id) => void handleOpenRecording(id)}
              onRefresh={() => void loadWorkspaceData()}
            />
          )}
          {activeTab === "ml-lab" && <MLLab metrics={metrics} />}
        </main>
      </div>
    </div>
  );
}

export default App;
