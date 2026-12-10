export interface SpeciesColorScheme {
  border: string;
  bg: string;
  regionFill: string;
  badgeText: string;
  dot: string;
}

const PALETTE: SpeciesColorScheme[] = [
  {
    border: "#10b981",
    bg: "rgba(16, 185, 129, 0.16)",
    regionFill: "rgba(16, 185, 129, 0.22)",
    badgeText: "#34d399",
    dot: "#10b981",
  },
  {
    border: "#f59e0b",
    bg: "rgba(245, 158, 11, 0.16)",
    regionFill: "rgba(245, 158, 11, 0.22)",
    badgeText: "#fbbf24",
    dot: "#f59e0b",
  },
  {
    border: "#06b6d4",
    bg: "rgba(6, 182, 212, 0.16)",
    regionFill: "rgba(6, 182, 212, 0.22)",
    badgeText: "#22d3ee",
    dot: "#06b6d4",
  },
  {
    border: "#ec4899",
    bg: "rgba(236, 72, 153, 0.16)",
    regionFill: "rgba(236, 72, 153, 0.22)",
    badgeText: "#f472b6",
    dot: "#ec4899",
  },
  {
    border: "#8b5cf6",
    bg: "rgba(139, 92, 246, 0.16)",
    regionFill: "rgba(139, 92, 246, 0.22)",
    badgeText: "#a78bfa",
    dot: "#8b5cf6",
  },
  {
    border: "#3b82f6",
    bg: "rgba(59, 130, 246, 0.16)",
    regionFill: "rgba(59, 130, 246, 0.22)",
    badgeText: "#60a5fa",
    dot: "#3b82f6",
  },
];

export function getSpeciesColor(speciesIndex: number): SpeciesColorScheme {
  return PALETTE[Math.abs(speciesIndex) % PALETTE.length];
}

export function formatTimecode(seconds: number): string {
  const safe = Math.max(0, seconds);
  const mins = Math.floor(safe / 60);
  const secs = Math.floor(safe % 60);
  const tenths = Math.floor((safe - Math.floor(safe)) * 10);
  return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}.${tenths}`;
}
