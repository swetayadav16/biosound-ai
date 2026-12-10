import {
  Activity,
  AudioWaveform,
  Bird,
  FlaskConical,
  LayoutDashboard,
  ListChecks,
} from "lucide-react";
import type { HealthResponse, NavTab } from "../types/api";

interface SidebarProps {
  activeTab: NavTab;
  onSelectTab: (tab: NavTab) => void;
  health: HealthResponse | null;
}

const NAV_ITEMS: Array<{ id: NavTab; label: string; icon: typeof LayoutDashboard }> = [
  { id: "dashboard", label: "Dashboard", icon: LayoutDashboard },
  { id: "analyzer", label: "Audio Analyzer", icon: AudioWaveform },
  { id: "species", label: "Species Explorer", icon: Bird },
  { id: "observations", label: "Observations", icon: ListChecks },
  { id: "ml-lab", label: "ML Lab", icon: FlaskConical },
];

export function Sidebar({ activeTab, onSelectTab, health }: SidebarProps) {
  return (
    <aside className="flex w-60 shrink-0 flex-col border-r border-acoustic-border bg-acoustic-panel">
      <div className="flex items-center gap-3 border-b border-acoustic-border px-5 py-4">
        <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-emerald-500/15 text-emerald-400 ring-1 ring-emerald-500/30">
          <Activity className="h-5 w-5" />
        </div>
        <div>
          <div className="text-sm font-semibold tracking-wide text-slate-100">BioSound AI</div>
          <div className="text-[11px] font-mono text-slate-400">Acoustic Workstation</div>
        </div>
      </div>

      <nav className="flex-1 space-y-1 p-3" aria-label="Primary Navigation">
        {NAV_ITEMS.map(({ id, label, icon: Icon }) => {
          const isActive = activeTab === id;
          return (
            <button
              key={id}
              type="button"
              onClick={() => onSelectTab(id)}
              className={`flex w-full items-center gap-3 rounded-lg px-3 py-2.5 text-left text-sm font-medium transition ${
                isActive
                  ? "bg-emerald-500/15 text-emerald-300 ring-1 ring-emerald-500/30"
                  : "text-slate-400 hover:bg-acoustic-surface hover:text-slate-200"
              }`}
            >
              <Icon className={`h-4 w-4 ${isActive ? "text-emerald-400" : "text-slate-500"}`} />
              <span>{label}</span>
            </button>
          );
        })}
      </nav>

      <div className="border-t border-acoustic-border p-4">
        <div className="rounded-lg border border-acoustic-border bg-acoustic-surface/70 p-3">
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium text-slate-300">
              Model {health?.active_model_version ?? "v2.0"}
            </span>
            <span className="inline-flex items-center gap-1.5 text-[11px] font-medium text-emerald-400">
              <span className="h-2 w-2 rounded-full bg-emerald-400 animate-pulse" />
              Active
            </span>
          </div>
          <p className="mt-1 text-[11px] text-slate-400">
            {health?.onnx_model_ready
              ? "ONNX Runtime CPU ready"
              : "ONNX checkpoint awaiting export"}
          </p>
        </div>
      </div>
    </aside>
  );
}
