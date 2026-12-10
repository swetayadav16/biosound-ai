import { useMemo, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { ExperimentReport, ModelMetricsResponse } from "../types/api";

interface MLLabProps {
  metrics: ModelMetricsResponse | null;
}

export function MLLab({ metrics }: MLLabProps) {
  const experimentKeys = Object.keys(metrics?.experiments ?? {});
  const [selectedRun, setSelectedRun] = useState<string>("");

  const activeRunKey =
    selectedRun && metrics?.experiments[selectedRun]
      ? selectedRun
      : experimentKeys[experimentKeys.length - 1] ?? "";

  const activeReport: ExperimentReport | null = activeRunKey
    ? metrics?.experiments[activeRunKey] ?? null
    : null;

  const modelComparisonData = useMemo(() => {
    if (!metrics) return [];
    return Object.entries(metrics.experiments).map(([name, rep]) => ({
      name,
      macroF1: Number((rep.test_metrics.macro_f1 * 100).toFixed(1)),
      microF1: Number((rep.test_metrics.micro_f1 * 100).toFixed(1)),
      mAP: Number((rep.test_metrics.mAP * 100).toFixed(1)),
    }));
  }, [metrics]);

  const perClassData = useMemo(() => {
    if (!activeReport) return [];
    return activeReport.test_metrics.per_class.map((c) => ({
      code: c.ebird_code,
      f1: Number((c.f1 * 100).toFixed(1)),
      precision: Number((c.precision * 100).toFixed(1)),
      recall: Number((c.recall * 100).toFixed(1)),
    }));
  }, [activeReport]);

  return (
    <div className="space-y-6 p-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-lg font-semibold text-slate-100">ML Lab &amp; Evaluation Metrics</h2>
          <p className="text-xs text-slate-400">
            Live experiment artifacts from <code>ml/experiments/*.json</code> (CNN Baseline vs.
            EfficientNet-B0 with BCEWithLogitsLoss).
          </p>
        </div>

        <div className="flex items-center gap-2 text-xs">
          <span className="rounded-lg border border-acoustic-border bg-acoustic-panel px-3 py-1.5 text-emerald-300">
            Verified: {metrics?.annotation_stats.verified ?? 0}
          </span>
          <span className="rounded-lg border border-acoustic-border bg-acoustic-panel px-3 py-1.5 text-amber-300">
            Corrected: {metrics?.annotation_stats.corrected ?? 0}
          </span>
          <span className="rounded-lg border border-acoustic-border bg-acoustic-panel px-3 py-1.5 text-rose-300">
            Rejected: {metrics?.annotation_stats.rejected ?? 0}
          </span>
        </div>
      </div>

      {experimentKeys.length === 0 ? (
        <div className="rounded-xl border border-dashed border-acoustic-border bg-acoustic-panel p-8 text-center">
          <p className="text-sm font-medium text-slate-200">
            No training experiment JSONs found yet in <code>ml/experiments/</code>.
          </p>
          <p className="mt-1 text-xs text-slate-400">
            Run <code>ml/notebooks/02_days3_5_train_and_export.ipynb</code> on Colab or Kaggle GPU
            to populate CNN baseline vs. EfficientNet-B0 Macro-F1, mAP, and confusion matrix charts.
          </p>
        </div>
      ) : (
        <>
          <div className="grid gap-6 lg:grid-cols-2">
            <div className="rounded-xl border border-acoustic-border bg-acoustic-panel p-5">
              <h3 className="mb-4 text-sm font-semibold text-slate-200">
                Model Comparison (% Macro-F1, Micro-F1, mAP)
              </h3>
              <div className="h-64 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={modelComparisonData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#233047" />
                    <XAxis dataKey="name" stroke="#94a3b8" fontSize={12} />
                    <YAxis domain={[0, 100]} stroke="#94a3b8" fontSize={12} />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "#0f1623",
                        borderColor: "#233047",
                        color: "#f1f5f9",
                      }}
                    />
                    <Legend />
                    <Bar dataKey="macroF1" name="Macro-F1 %" fill="#10b981" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="mAP" name="mAP %" fill="#06b6d4" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="microF1" name="Micro-F1 %" fill="#f59e0b" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="rounded-xl border border-acoustic-border bg-acoustic-panel p-5">
              <div className="mb-4 flex items-center justify-between">
                <h3 className="text-sm font-semibold text-slate-200">Validation Learning Curve</h3>
                <select
                  value={activeRunKey}
                  onChange={(e) => setSelectedRun(e.target.value)}
                  className="rounded border border-acoustic-border bg-acoustic-surface px-2.5 py-1 text-xs text-slate-200"
                >
                  {experimentKeys.map((k) => (
                    <option key={k} value={k}>
                      {k}
                    </option>
                  ))}
                </select>
              </div>
              <div className="h-64 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={activeReport?.history ?? []}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#233047" />
                    <XAxis dataKey="epoch" stroke="#94a3b8" fontSize={12} />
                    <YAxis stroke="#94a3b8" fontSize={12} />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "#0f1623",
                        borderColor: "#233047",
                        color: "#f1f5f9",
                      }}
                    />
                    <Legend />
                    <Line
                      type="monotone"
                      dataKey="val_macro_f1"
                      name="Val Macro-F1"
                      stroke="#10b981"
                      strokeWidth={2}
                    />
                    <Line
                      type="monotone"
                      dataKey="val_loss"
                      name="Val BCE Loss"
                      stroke="#f59e0b"
                      strokeWidth={2}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          {activeReport && (
            <div className="rounded-xl border border-acoustic-border bg-acoustic-panel p-5">
              <h3 className="mb-4 text-sm font-semibold text-slate-200">
                Per-Class F1 Breakdown ({activeRunKey})
              </h3>
              <div className="h-64 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={perClassData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#233047" />
                    <XAxis dataKey="code" stroke="#94a3b8" fontSize={11} />
                    <YAxis domain={[0, 100]} stroke="#94a3b8" fontSize={12} />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "#0f1623",
                        borderColor: "#233047",
                        color: "#f1f5f9",
                      }}
                    />
                    <Bar dataKey="f1" name="F1 %" fill="#10b981" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}
        </>
      )}
    </div>
  );
}
