import { ArrowRight, AudioWaveform, Bird, CheckCircle2, FlaskConical } from "lucide-react";
import type { ModelMetricsResponse, NavTab, RecordingSummaryOut } from "../types/api";

interface DashboardProps {
  recordings: RecordingSummaryOut[];
  metrics: ModelMetricsResponse | null;
  speciesCount: number;
  onNavigate: (tab: NavTab) => void;
  onOpenRecording: (recordingId: string) => void;
}

export function Dashboard({
  recordings,
  metrics,
  speciesCount,
  onNavigate,
  onOpenRecording,
}: DashboardProps) {
  const completedCount = recordings.filter((r) => r.status === "completed").length;
  const totalFeedback = metrics
    ? metrics.annotation_stats.verified +
      metrics.annotation_stats.corrected +
      metrics.annotation_stats.rejected
    : 0;
  const activeF1 = metrics?.active_model?.macro_f1;

  return (
    <div className="space-y-6 p-6">
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-acoustic-border bg-gradient-to-r from-acoustic-panel via-acoustic-surface to-acoustic-panel p-6">
        <div>
          <span className="text-xs font-semibold uppercase tracking-wider text-emerald-400">
            BioSound AI Workstation
          </span>
          <h2 className="mt-1 text-2xl font-bold text-slate-100">
            Indian Avian Bioacoustic Classification &amp; Spectrogram Analysis
          </h2>
          <p className="mt-1 max-w-2xl text-sm text-slate-400">
            Upload field recordings to detect 15 Indian bird species with sliding-window ONNX
            inference, aligned Mel spectrograms, and human-in-the-loop verification.
          </p>
        </div>
        <button
          type="button"
          onClick={() => onNavigate("analyzer")}
          className="inline-flex items-center gap-2 rounded-lg bg-emerald-500 px-4 py-2.5 text-sm font-semibold text-slate-950 transition hover:bg-emerald-400"
        >
          <AudioWaveform className="h-4 w-4" />
          Open Audio Analyzer
          <ArrowRight className="h-4 w-4" />
        </button>
      </div>

      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <div className="rounded-xl border border-acoustic-border bg-acoustic-panel p-4">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Analyzed Recordings</span>
            <AudioWaveform className="h-4 w-4 text-emerald-400" />
          </div>
          <div className="mt-2 text-2xl font-bold text-slate-100">{completedCount}</div>
          <div className="mt-1 text-xs text-slate-500">{recordings.length} total uploaded</div>
        </div>

        <div className="rounded-xl border border-acoustic-border bg-acoustic-panel p-4">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Target Classes</span>
            <Bird className="h-4 w-4 text-cyan-400" />
          </div>
          <div className="mt-2 text-2xl font-bold text-slate-100">{speciesCount}</div>
          <div className="mt-1 text-xs text-slate-500">15 Indian species + background</div>
        </div>

        <div className="rounded-xl border border-acoustic-border bg-acoustic-panel p-4">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>HITL Annotations</span>
            <CheckCircle2 className="h-4 w-4 text-amber-400" />
          </div>
          <div className="mt-2 text-2xl font-bold text-slate-100">{totalFeedback}</div>
          <div className="mt-1 text-xs text-slate-500">
            {metrics?.annotation_stats.verified ?? 0} verified •{" "}
            {metrics?.annotation_stats.corrected ?? 0} corrected
          </div>
        </div>

        <div className="rounded-xl border border-acoustic-border bg-acoustic-panel p-4">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Active Model Macro-F1</span>
            <FlaskConical className="h-4 w-4 text-emerald-400" />
          </div>
          <div className="mt-2 text-2xl font-bold text-slate-100">
            {activeF1 !== null && activeF1 !== undefined ? `${(activeF1 * 100).toFixed(1)}%` : "Pending"}
          </div>
          <div className="mt-1 text-xs text-slate-500">
            {metrics?.active_model?.arch ?? "efficientnet_b0"}
          </div>
        </div>
      </div>

      <div className="rounded-xl border border-acoustic-border bg-acoustic-panel p-5">
        <div className="mb-3 flex items-center justify-between">
          <h3 className="text-sm font-semibold text-slate-200">Recent Acoustic Sessions</h3>
          <button
            type="button"
            onClick={() => onNavigate("observations")}
            className="text-xs font-medium text-emerald-400 hover:text-emerald-300"
          >
            View all observations →
          </button>
        </div>

        {recordings.length === 0 ? (
          <div className="rounded-lg border border-dashed border-acoustic-border py-10 text-center text-sm text-slate-400">
            No recordings uploaded yet. Open <span className="text-emerald-400">Audio Analyzer</span>{" "}
            to upload your first field clip.
          </div>
        ) : (
          <div className="divide-y divide-acoustic-border">
            {recordings.slice(0, 6).map((rec) => (
              <button
                key={rec.id}
                type="button"
                onClick={() => onOpenRecording(rec.id)}
                className="flex w-full items-center justify-between py-3 text-left transition hover:bg-acoustic-surface/50 px-2 rounded"
              >
                <div>
                  <div className="text-sm font-medium text-slate-200">{rec.filename}</div>
                  <div className="text-xs text-slate-400">
                    {rec.top_species ?? "No bird species detected"} • {rec.detection_count} intervals
                  </div>
                </div>
                <span className="rounded-full bg-acoustic-surface px-2.5 py-0.5 text-xs font-mono text-slate-300">
                  {rec.status}
                </span>
              </button>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
