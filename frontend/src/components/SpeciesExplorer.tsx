import { useMemo, useState } from "react";
import { Search } from "lucide-react";
import type { SpeciesItem } from "../types/api";
import { getSpeciesColor } from "../utils/speciesColors";

interface SpeciesExplorerProps {
  species: SpeciesItem[];
}

export function SpeciesExplorer({ species }: SpeciesExplorerProps) {
  const [query, setQuery] = useState("");

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return species;
    return species.filter(
      (s) =>
        s.common_name.toLowerCase().includes(q) ||
        s.scientific_name.toLowerCase().includes(q) ||
        s.ebird_code.toLowerCase().includes(q)
    );
  }, [species, query]);

  return (
    <div className="space-y-5 p-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-lg font-semibold text-slate-100">Indian Avian Species Catalog</h2>
          <p className="text-xs text-slate-400">
            Canonical 15 Indian species + ambient background class aligned with BirdCLEF 2024 &amp;
            Xeno-canto v3.
          </p>
        </div>

        <div className="relative w-72">
          <Search className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-slate-500" />
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Filter by name or eBird code..."
            className="w-full rounded-lg border border-acoustic-border bg-acoustic-panel py-2 pl-9 pr-3 text-xs text-slate-100 placeholder:text-slate-500 focus:border-emerald-500 focus:outline-none"
          />
        </div>
      </div>

      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4">
        {filtered.map((item) => {
          const palette = getSpeciesColor(item.index);
          return (
            <div
              key={item.ebird_code}
              className="rounded-xl border border-acoustic-border bg-acoustic-panel p-4 transition hover:border-slate-500"
            >
              <div className="flex items-start justify-between gap-2">
                <span
                  className="inline-flex items-center gap-1.5 rounded-full px-2 py-0.5 text-[11px] font-mono"
                  style={{ backgroundColor: palette.bg, color: palette.badgeText }}
                >
                  <span
                    className="h-1.5 w-1.5 rounded-full"
                    style={{ backgroundColor: palette.dot }}
                  />
                  {item.ebird_code}
                </span>
                <span className="text-[11px] font-mono text-slate-500">#{item.index}</span>
              </div>
              <div className="mt-3 text-sm font-semibold text-slate-100">{item.common_name}</div>
              <div className="text-xs italic text-slate-400">{item.scientific_name}</div>
              <div className="mt-3 text-[11px] text-slate-500">
                {item.is_bird ? "Avian Target Class" : "Negative / Noise Gate Class"}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
