import { ExternalLink, RefreshCw } from "lucide-react";
import type { RecordingSummaryOut } from "../types/api";
import { formatTimecode } from "../utils/speciesColors";

interface ObservationsProps {
  recordings: RecordingSummaryOut[];
  onOpenRecording: (recordingId: string) => void;
  onRefresh: () => void;
}

export function Observations({ recordings, onOpenRecording, onRefresh }: ObservationsProps) {
  return (
    <div className="space-y-4 p-6">
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-lg font-semibold text-slate-100">Observation Log</h2>
          <p className="text-xs text-slate-400">
            Click any recording to load its synchronized waveform, spectrogram, and HITL annotations.
          </p>
        </div>
        <button
          type="button"
          onClick={onRefresh}
          className="inline-flex items-center gap-1.5 rounded-lg border border-acoustic-border bg-acoustic-panel px-3 py-1.5 text-xs font-medium text-slate-200 hover:border-slate-500"
        >
          <RefreshCw className="h-3.5 w-3.5" />
          Refresh
        </button>
      </div>

      <div className="overflow-x-auto rounded-xl border border-acoustic-border bg-acoustic-panel">
        <table className="w-full text-left text-xs">
          <thead className="border-b border-acoustic-border bg-acoustic-surface/60 text-slate-400">
            <tr>
              <th className="px-4 py-3 font-medium">Recording</th>
              <th className="px-4 py-3 font-medium">Status</th>
              <th className="px-4 py-3 font-medium">Duration</th>
              <th className="px-4 py-3 font-medium">Top Species</th>
              <th className="px-4 py-3 font-medium">Detections</th>
              <th className="px-4 py-3 font-medium">Noise Score</th>
              <th className="px-4 py-3 font-medium text-right">Action</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-acoustic-border">
            {recordings.length === 0 ? (
              <tr>
                <td colSpan={7} className="px-4 py-10 text-center text-slate-400">
                  No observations recorded yet.
                </td>
              </tr>
            ) : (
              recordings.map((rec) => (
                <tr key={rec.id} className="hover:bg-acoustic-surface/40">
                  <td className="px-4 py-3 font-medium text-slate-200">{rec.filename}</td>
                  <td className="px-4 py-3 font-mono text-slate-300">{rec.status}</td>
                  <td className="px-4 py-3 font-mono text-slate-300">
                    {rec.duration_sec !== null ? formatTimecode(rec.duration_sec) : "—"}
                  </td>
                  <td className="px-4 py-3 text-emerald-300">{rec.top_species ?? "—"}</td>
                  <td className="px-4 py-3 font-mono text-slate-300">{rec.detection_count}</td>
                  <td className="px-4 py-3 font-mono text-slate-400">
                    {rec.ambient_noise_score !== null
                      ? `${Math.round(rec.ambient_noise_score * 100)}%`
                      : "—"}
                  </td>
                  <td className="px-4 py-3 text-right">
                    <button
                      type="button"
                      onClick={() => onOpenRecording(rec.id)}
                      className="inline-flex items-center gap-1 rounded bg-emerald-500/15 px-2.5 py-1 text-emerald-300 hover:bg-emerald-500/25"
                    >
                      Inspect
                      <ExternalLink className="h-3 w-3" />
                    </button>
                  </td>
                </tr>
              ))
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
}
