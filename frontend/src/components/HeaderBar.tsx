import { Download, Upload } from "lucide-react";
import type { AnalysisResultsResponse } from "../types/api";
import { formatTimecode } from "../utils/speciesColors";

interface HeaderBarProps {
  title: string;
  currentResult: AnalysisResultsResponse | null;
  isBusy: boolean;
  onTriggerUploadPicker: () => void;
  onExportReport: () => void;
}

export function HeaderBar({
  title,
  currentResult,
  isBusy,
  onTriggerUploadPicker,
  onExportReport,
}: HeaderBarProps) {
  const status = currentResult?.status;
  const statusStyles =
    status === "completed"
      ? "bg-emerald-500/15 text-emerald-300 ring-emerald-500/30"
      : status === "processing" || isBusy
        ? "bg-amber-500/15 text-amber-300 ring-amber-500/30"
        : status === "failed"
          ? "bg-rose-500/15 text-rose-300 ring-rose-500/30"
          : "bg-slate-700/40 text-slate-300 ring-slate-600/40";

  const statusLabel = isBusy
    ? "Analyzing..."
    : status === "completed"
      ? "Completed"
      : status === "failed"
        ? "Failed"
        : "Ready";

  const srText = currentResult?.native_sample_rate
    ? `${(currentResult.native_sample_rate / 1000).toFixed(1)} kHz`
    : currentResult?.processed_sample_rate
      ? `${(currentResult.processed_sample_rate / 1000).toFixed(1)} kHz`
      : "32.0 kHz";

  const channelText =
    currentResult?.channels === 2
      ? "Stereo"
      : currentResult?.channels === 1
        ? "Mono"
        : "Mono 32k resample";

  return (
    <header className="flex flex-wrap items-center justify-between gap-4 border-b border-acoustic-border bg-acoustic-panel/80 px-6 py-3.5">
      <div className="flex flex-wrap items-center gap-3">
        <h1 className="text-base font-semibold text-slate-100">{title}</h1>
        {currentResult && (
          <div className="flex flex-wrap items-center gap-2 text-xs font-mono text-slate-400">
            <span className="rounded bg-acoustic-surface px-2 py-0.5 text-slate-200">
              {currentResult.filename}
            </span>
            <span>{srText}</span>
            <span>•</span>
            <span>{channelText}</span>
            {currentResult.duration_sec !== null && (
              <>
                <span>•</span>
                <span>{formatTimecode(currentResult.duration_sec)}</span>
              </>
            )}
          </div>
        )}
        <span
          className={`inline-flex items-center rounded-full px-2.5 py-0.5 text-xs font-medium ring-1 ${statusStyles}`}
        >
          {statusLabel}
        </span>
      </div>

      <div className="flex items-center gap-2.5">
        <button
          type="button"
          onClick={onTriggerUploadPicker}
          className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-500 px-3.5 py-1.5 text-xs font-semibold text-slate-950 transition hover:bg-emerald-400"
        >
          <Upload className="h-3.5 w-3.5" />
          Upload New
        </button>
        <button
          type="button"
          onClick={onExportReport}
          disabled={!currentResult || currentResult.status !== "completed"}
          className="inline-flex items-center gap-1.5 rounded-lg border border-acoustic-border bg-acoustic-surface px-3.5 py-1.5 text-xs font-medium text-slate-200 transition hover:border-slate-500 disabled:cursor-not-allowed disabled:opacity-40"
        >
          <Download className="h-3.5 w-3.5" />
          Export Report
        </button>
      </div>
    </header>
  );
}
