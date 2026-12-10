import { useEffect, useMemo, useRef, useState } from "react";
import WaveSurfer from "wavesurfer.js";
import RegionsPlugin, { type Region } from "wavesurfer.js/dist/plugins/regions.esm.js";
import {
  Check,
  Edit3,
  Pause,
  Play,
  UploadCloud,
  Volume2,
  X,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import { apiUrl } from "../api/client";
import type {
  AnalysisResultsResponse,
  AnnotationOut,
  DetectionOut,
  FeedbackAction,
  SpeciesItem,
} from "../types/api";
import { formatTimecode, getSpeciesColor } from "../utils/speciesColors";

interface AudioAnalyzerProps {
  result: AnalysisResultsResponse | null;
  speciesCatalog: SpeciesItem[];
  isUploading: boolean;
  errorMessage: string | null;
  onUploadFile: (file: File) => void;
  onSubmitFeedback: (payload: {
    detectionId: string;
    action: FeedbackAction;
    correctedCode?: string;
    notes?: string;
  }) => Promise<void>;
}

const SPEEDS = [0.75, 1.0, 1.25, 1.5];

export function AudioAnalyzer({
  result,
  speciesCatalog,
  isUploading,
  errorMessage,
  onUploadFile,
  onSubmitFeedback,
}: AudioAnalyzerProps) {
  const waveformContainerRef = useRef<HTMLDivElement | null>(null);
  const wsRef = useRef<WaveSurfer | null>(null);
  const regionsRef = useRef<RegionsPlugin | null>(null);
  const activeRegionPlayRef = useRef<Region | null>(null);

  const [isDragging, setIsDragging] = useState(false);
  const [isPlaying, setIsPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const [playbackRate, setPlaybackRate] = useState(1.0);
  const [zoomPxPerSec, setZoomPxPerSec] = useState(0);
  const [selectedDetectionId, setSelectedDetectionId] = useState<string | null>(null);

  const [editingDetectionId, setEditingDetectionId] = useState<string | null>(null);
  const [correctedCode, setCorrectedCode] = useState<string>("");
  const [feedbackBusyId, setFeedbackBusyId] = useState<string | null>(null);

  const birdSpecies = useMemo(
    () => speciesCatalog.filter((s) => s.is_bird),
    [speciesCatalog]
  );

  // Map latest human annotation per detection_id for instant status pills.
  const latestAnnotationByDetection = useMemo(() => {
    const map = new Map<string, AnnotationOut>();
    if (!result) return map;
    for (const ann of result.annotations) {
      if (ann.detection_id && !map.has(ann.detection_id)) {
        map.set(ann.detection_id, ann);
      }
    }
    return map;
  }, [result]);

  useEffect(() => {
    const container = waveformContainerRef.current;
    if (!container || !result?.audio_url) {
      return;
    }

    const regions = RegionsPlugin.create();
    regionsRef.current = regions;

    const ws = WaveSurfer.create({
      container,
      waveColor: "#475569",
      progressColor: "#10b981",
      cursorColor: "#fbbf24",
      cursorWidth: 2,
      height: 88,
      normalize: true,
      barWidth: 2,
      barGap: 1,
      plugins: [regions],
    });
    wsRef.current = ws;

    ws.on("ready", () => {
      setDuration(ws.getDuration());
      setCurrentTime(0);
      setIsPlaying(false);
    });
    ws.on("timeupdate", (t) => {
      setCurrentTime(t);
      const activeReg = activeRegionPlayRef.current;
      if (activeReg && t >= activeReg.end) {
        ws.pause();
        activeRegionPlayRef.current = null;
      }
    });
    ws.on("play", () => setIsPlaying(true));
    ws.on("pause", () => setIsPlaying(false));
    ws.on("finish", () => {
      setIsPlaying(false);
      activeRegionPlayRef.current = null;
    });

    regions.on("region-clicked", (region, e) => {
      e.stopPropagation();
      setSelectedDetectionId(region.id);
      activeRegionPlayRef.current = region;
      region.play();
    });

    ws.load(apiUrl(result.audio_url));

    return () => {
      activeRegionPlayRef.current = null;
      ws.destroy();
      wsRef.current = null;
      regionsRef.current = null;
    };
  }, [result?.recording_id, result?.audio_url]);

  // Populate colored Wavesurfer regions whenever detections change.
  useEffect(() => {
    const regions = regionsRef.current;
    const ws = wsRef.current;
    if (!regions || !ws || !result) return;

    const syncRegions = () => {
      regions.clearRegions();
      for (const det of result.detections) {
        const palette = getSpeciesColor(det.species_index);
        regions.addRegion({
          id: det.id,
          start: det.start_sec,
          end: det.end_sec,
          color: palette.regionFill,
          drag: false,
          resize: false,
        });
      }
    };

    if (ws.getDuration() > 0) {
      syncRegions();
    } else {
      ws.once("ready", syncRegions);
    }
  }, [result?.detections]);

  // Sync playback rate & zoom.
  useEffect(() => {
    wsRef.current?.setPlaybackRate(playbackRate);
  }, [playbackRate]);

  useEffect(() => {
    if (wsRef.current && wsRef.current.getDuration() > 0) {
      wsRef.current.zoom(zoomPxPerSec);
    }
  }, [zoomPxPerSec]);

  const effectiveDuration = duration || result?.duration_sec || 0;
  const playheadPct =
    effectiveDuration > 0 ? Math.min(100, Math.max(0, (currentTime / effectiveDuration) * 100)) : 0;

  const handleTogglePlay = () => {
    activeRegionPlayRef.current = null;
    wsRef.current?.playPause();
  };

  const handlePlayDetection = (det: DetectionOut) => {
    setSelectedDetectionId(det.id);
    const ws = wsRef.current;
    const regions = regionsRef.current;
    if (!ws) return;
    const targetRegion = regions?.getRegions().find((r) => r.id === det.id) ?? null;
    if (targetRegion) {
      activeRegionPlayRef.current = targetRegion;
      targetRegion.play();
    } else {
      activeRegionPlayRef.current = null;
      ws.setTime(det.start_sec);
      ws.play();
    }
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
    const file = e.dataTransfer.files?.[0];
    if (file) onUploadFile(file);
  };

  const handleFeedbackClick = async (
    det: DetectionOut,
    action: FeedbackAction,
    overrideCode?: string
  ) => {
    setFeedbackBusyId(det.id);
    try {
      await onSubmitFeedback({
        detectionId: det.id,
        action,
        correctedCode: overrideCode,
      });
      if (action === "corrected") {
        setEditingDetectionId(null);
      }
    } finally {
      setFeedbackBusyId(null);
    }
  };

  if (!result) {
    return (
      <div className="flex flex-1 items-center justify-center p-8">
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setIsDragging(true);
          }}
          onDragLeave={() => setIsDragging(false)}
          onDrop={handleDrop}
          className={`flex w-full max-w-xl flex-col items-center rounded-2xl border-2 border-dashed p-12 text-center transition ${
            isDragging
              ? "border-emerald-400 bg-emerald-500/10"
              : "border-acoustic-border bg-acoustic-panel"
          }`}
        >
          <div className="flex h-14 w-14 items-center justify-center rounded-full bg-emerald-500/15 text-emerald-400">
            <UploadCloud className="h-7 w-7" />
          </div>
          <h2 className="mt-4 text-lg font-semibold text-slate-100">
            Drop an Indian bird field recording to analyze
          </h2>
          <p className="mt-1.5 text-xs text-slate-400">
            Supports <code>.wav</code>, <code>.mp3</code>, <code>.ogg</code>, and{" "}
            <code>.flac</code> (resampled to 32 kHz mono, 5 s sliding ONNX windows).
          </p>
          {errorMessage && (
            <div className="mt-4 rounded-lg border border-rose-500/40 bg-rose-500/10 px-4 py-2 text-xs text-rose-300">
              {errorMessage}
            </div>
          )}
          <label className="mt-6 cursor-pointer rounded-lg bg-emerald-500 px-5 py-2.5 text-xs font-semibold text-slate-950 transition hover:bg-emerald-400">
            {isUploading ? "Uploading & Analyzing..." : "Select Audio File"}
            <input
              type="file"
              accept=".wav,.mp3,.ogg,.flac,audio/*"
              className="hidden"
              disabled={isUploading}
              onChange={(e) => {
                const file = e.target.files?.[0];
                if (file) onUploadFile(file);
              }}
            />
          </label>
        </div>
      </div>
    );
  }

  return (
    <div className="grid flex-1 grid-cols-1 overflow-hidden lg:grid-cols-[1fr_360px]">
      {/* Center Acoustic Canvas */}
      <div className="flex flex-col gap-4 overflow-y-auto p-6">
        {errorMessage && (
          <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-4 py-2.5 text-xs text-rose-300">
            {errorMessage}
          </div>
        )}

        {/* Transport & Zoom Strip */}
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-acoustic-border bg-acoustic-panel px-4 py-3">
          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={handleTogglePlay}
              disabled={result.status !== "completed"}
              className="flex h-9 w-9 items-center justify-center rounded-lg bg-emerald-500 text-slate-950 transition hover:bg-emerald-400 disabled:opacity-40"
              aria-label={isPlaying ? "Pause audio" : "Play audio"}
            >
              {isPlaying ? <Pause className="h-4 w-4" /> : <Play className="h-4 w-4" />}
            </button>

            <div className="font-mono text-xs text-slate-200">
              <span>{formatTimecode(currentTime)}</span>
              <span className="mx-1 text-slate-500">/</span>
              <span className="text-slate-400">{formatTimecode(effectiveDuration)}</span>
            </div>

            <div className="ml-2 flex items-center gap-1 rounded-lg border border-acoustic-border bg-acoustic-surface p-0.5">
              {SPEEDS.map((spd) => (
                <button
                  key={spd}
                  type="button"
                  onClick={() => setPlaybackRate(spd)}
                  className={`rounded px-2 py-0.5 text-[11px] font-mono transition ${
                    playbackRate === spd
                      ? "bg-emerald-500/20 text-emerald-300"
                      : "text-slate-400 hover:text-slate-200"
                  }`}
                >
                  {spd}x
                </button>
              ))}
            </div>
          </div>

          <div className="flex items-center gap-2 text-xs text-slate-400">
            <ZoomOut className="h-3.5 w-3.5" />
            <input
              type="range"
              min={0}
              max={120}
              step={10}
              value={zoomPxPerSec}
              onChange={(e) => setZoomPxPerSec(Number(e.target.value))}
              aria-label="Waveform zoom"
              className="w-24 accent-emerald-500"
            />
            <ZoomIn className="h-3.5 w-3.5" />
          </div>
        </div>

        {/* Waveform + Time-Aligned Spectrogram */}
        <div className="rounded-xl border border-acoustic-border bg-acoustic-panel p-4 space-y-3">
          <div className="flex items-center justify-between text-[11px] font-mono text-slate-400">
            <span>WAVEFORM &amp; ACTIVE CALL REGIONS</span>
            <span>32.0 kHz Log-Mel • 128 bands</span>
          </div>

          <div
            ref={waveformContainerRef}
            className="w-full rounded-lg border border-acoustic-border bg-acoustic-bg/80 px-1 py-2"
          />

          {result.status === "processing" ? (
            <div className="flex h-56 items-center justify-center rounded-lg border border-acoustic-border bg-acoustic-bg text-xs text-amber-300">
              Running sliding-window ONNX inference and generating spectrogram PNG...
            </div>
          ) : result.status === "failed" ? (
            <div className="flex h-56 items-center justify-center rounded-lg border border-rose-500/30 bg-rose-500/10 p-4 text-center text-xs text-rose-300">
              Analysis failed: {result.error_message || "Unknown inference error"}
            </div>
          ) : result.spectrogram_url ? (
            <div className="relative w-full overflow-hidden rounded-lg border border-acoustic-border bg-acoustic-bg">
              <img
                src={apiUrl(result.spectrogram_url)}
                alt="Mel spectrogram"
                className="block h-56 w-full object-fill select-none"
              />

              {/* Color-coded interactive detection bounding boxes aligned to recording timeline */}
              {effectiveDuration > 0 &&
                result.detections.map((det) => {
                  const leftPct = (det.start_sec / effectiveDuration) * 100;
                  const widthPct = Math.max(
                    1.5,
                    ((det.end_sec - det.start_sec) / effectiveDuration) * 100
                  );
                  const palette = getSpeciesColor(det.species_index);
                  const isSelected = selectedDetectionId === det.id;

                  return (
                    <button
                      key={det.id}
                      type="button"
                      onClick={() => handlePlayDetection(det)}
                      title={`${det.common_name} (${Math.round(det.confidence * 100)}%)`}
                      style={{
                        left: `${leftPct}%`,
                        width: `${widthPct}%`,
                        borderColor: palette.border,
                        backgroundColor: palette.bg,
                      }}
                      className={`absolute top-2 bottom-2 rounded border-2 text-left transition ${
                        isSelected ? "ring-2 ring-white/70" : "hover:brightness-125"
                      }`}
                    >
                      <span
                        className="inline-block max-w-full truncate rounded-br px-1.5 py-0.5 text-[10px] font-semibold"
                        style={{
                          backgroundColor: "#090d16cc",
                          color: palette.badgeText,
                        }}
                      >
                        {formatTimecode(det.start_sec)}–{formatTimecode(det.end_sec)}{" "}
                        {det.common_name}
                      </span>
                    </button>
                  );
                })}

              {/* Synced Playhead Cursor */}
              <div
                className="pointer-events-none absolute top-0 bottom-0 w-0.5 bg-amber-400 shadow-[0_0_8px_#fbbf24]"
                style={{ left: `${playheadPct}%` }}
              />
            </div>
          ) : null}

          {/* Clickable Timeline Markers */}
          {result.detections.length > 0 && (
            <div className="flex flex-wrap items-center gap-2 pt-1">
              <span className="text-[11px] font-mono text-slate-500">JUMP TO CALL:</span>
              {result.detections.map((det) => {
                const palette = getSpeciesColor(det.species_index);
                return (
                  <button
                    key={det.id}
                    type="button"
                    onClick={() => handlePlayDetection(det)}
                    className="inline-flex items-center gap-1.5 rounded-md border border-acoustic-border bg-acoustic-surface px-2 py-1 text-[11px] text-slate-200 transition hover:border-slate-500"
                  >
                    <span
                      className="h-2 w-2 rounded-full"
                      style={{ backgroundColor: palette.dot }}
                    />
                    <span className="font-mono text-slate-400">
                      {formatTimecode(det.start_sec)}
                    </span>
                    <span>{det.common_name}</span>
                  </button>
                );
              })}
            </div>
          )}
        </div>
      </div>

      {/* Right Detection & HITL Panel */}
      <aside className="flex flex-col border-t border-acoustic-border bg-acoustic-panel lg:border-l lg:border-t-0 overflow-hidden">
        <div className="border-b border-acoustic-border px-4 py-3.5">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold text-slate-100">Detected Species</h2>
            <span className="rounded bg-acoustic-surface px-2 py-0.5 text-xs font-mono text-slate-300">
              {result.detections.length} calls
            </span>
          </div>
          {result.ambient_noise_score !== null && (
            <div className="mt-1.5 flex items-center gap-1.5 text-[11px] text-slate-400">
              <Volume2 className="h-3.5 w-3.5 text-slate-500" />
              <span>
                Ambient noise score:{" "}
                <strong className="font-mono text-slate-200">
                  {Math.round(result.ambient_noise_score * 100)}%
                </strong>
              </span>
            </div>
          )}
        </div>

        <div className="flex-1 space-y-3 overflow-y-auto p-4">
          {result.status === "completed" && result.detections.length === 0 ? (
            <div className="rounded-xl border border-dashed border-acoustic-border p-6 text-center text-xs text-slate-400">
              No bird calls crossed the confidence threshold. Try lowering threshold or inspect
              the spectrogram.
            </div>
          ) : (
            result.detections.map((det) => {
              const palette = getSpeciesColor(det.species_index);
              const ann = latestAnnotationByDetection.get(det.id);
              const isEditing = editingDetectionId === det.id;
              const busy = feedbackBusyId === det.id;

              return (
                <div
                  key={det.id}
                  className={`rounded-xl border bg-acoustic-surface/60 p-3.5 transition ${
                    selectedDetectionId === det.id
                      ? "border-emerald-500/60"
                      : "border-acoustic-border"
                  }`}
                >
                  <div className="flex items-start justify-between gap-2">
                    <button
                      type="button"
                      onClick={() => handlePlayDetection(det)}
                      className="text-left"
                    >
                      <div className="flex items-center gap-2">
                        <span
                          className="h-2.5 w-2.5 rounded-full"
                          style={{ backgroundColor: palette.dot }}
                        />
                        <span className="text-sm font-semibold text-slate-100">
                          {det.common_name}
                        </span>
                      </div>
                      <div className="ml-4 text-[11px] italic text-slate-400">
                        {det.scientific_name} ({det.ebird_code})
                      </div>
                    </button>

                    <span className="font-mono text-xs font-semibold text-emerald-300">
                      {Math.round(det.confidence * 100)}%
                    </span>
                  </div>

                  {/* Confidence bar */}
                  <div className="mt-2.5 h-1.5 w-full overflow-hidden rounded-full bg-acoustic-bg">
                    <div
                      className="h-full rounded-full"
                      style={{
                        width: `${Math.min(100, Math.round(det.confidence * 100))}%`,
                        backgroundColor: palette.dot,
                      }}
                    />
                  </div>

                  <div className="mt-2 flex items-center justify-between text-[11px] font-mono text-slate-400">
                    <span>
                      {formatTimecode(det.start_sec)} – {formatTimecode(det.end_sec)}
                    </span>
                    <span>{det.window_count} win</span>
                  </div>

                  {ann && (
                    <div className="mt-2 rounded bg-acoustic-bg px-2 py-1 text-[11px] text-slate-300">
                      Status:{" "}
                      <span
                        className={
                          ann.action === "verified"
                            ? "text-emerald-400 font-medium"
                            : ann.action === "corrected"
                              ? "text-amber-300 font-medium"
                              : "text-rose-400 font-medium"
                        }
                      >
                        {ann.action === "corrected"
                          ? `Corrected → ${ann.corrected_common_name}`
                          : ann.action}
                      </span>
                    </div>
                  )}

                  {/* Verify / Correct / Reject Buttons */}
                  <div className="mt-3 flex items-center gap-1.5">
                    <button
                      type="button"
                      disabled={busy}
                      onClick={() => handleFeedbackClick(det, "verified")}
                      className="inline-flex flex-1 items-center justify-center gap-1 rounded-lg bg-emerald-500/15 px-2.5 py-1.5 text-[11px] font-medium text-emerald-300 hover:bg-emerald-500/25 disabled:opacity-50"
                    >
                      <Check className="h-3 w-3" />
                      Verify
                    </button>
                    <button
                      type="button"
                      disabled={busy}
                      onClick={() => {
                        setEditingDetectionId(isEditing ? null : det.id);
                        setCorrectedCode(birdSpecies[0]?.ebird_code ?? det.ebird_code);
                      }}
                      className="inline-flex flex-1 items-center justify-center gap-1 rounded-lg bg-amber-500/15 px-2.5 py-1.5 text-[11px] font-medium text-amber-300 hover:bg-amber-500/25 disabled:opacity-50"
                    >
                      <Edit3 className="h-3 w-3" />
                      Correct
                    </button>
                    <button
                      type="button"
                      disabled={busy}
                      onClick={() => handleFeedbackClick(det, "rejected")}
                      className="inline-flex items-center justify-center rounded-lg bg-rose-500/15 px-2.5 py-1.5 text-[11px] font-medium text-rose-300 hover:bg-rose-500/25 disabled:opacity-50"
                      title="Reject false positive"
                    >
                      <X className="h-3.5 w-3.5" />
                    </button>
                  </div>

                  {isEditing && (
                    <div className="mt-2.5 flex items-center gap-1.5">
                      <select
                        value={correctedCode}
                        onChange={(e) => setCorrectedCode(e.target.value)}
                        className="flex-1 rounded border border-acoustic-border bg-acoustic-bg px-2 py-1 text-[11px] text-slate-200"
                      >
                        {speciesCatalog.map((sp) => (
                          <option key={sp.ebird_code} value={sp.ebird_code}>
                            {sp.common_name} ({sp.ebird_code})
                          </option>
                        ))}
                      </select>
                      <button
                        type="button"
                        disabled={busy || !correctedCode}
                        onClick={() => handleFeedbackClick(det, "corrected", correctedCode)}
                        className="rounded bg-amber-500 px-2.5 py-1 text-[11px] font-semibold text-slate-950 hover:bg-amber-400"
                      >
                        Save
                      </button>
                    </div>
                  )}
                </div>
              );
            })
          )}
        </div>
      </aside>
    </div>
  );
}
