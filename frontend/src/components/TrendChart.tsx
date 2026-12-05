import { useState } from "react";
import type { TimelinePoint } from "../types/wellness";

interface TrendChartProps {
  points: TimelinePoint[];
}

function buildPath(coords: Array<[number, number]>): string {
  if (coords.length < 2) return "";
  let d = `M${coords[0][0].toFixed(1)},${coords[0][1].toFixed(1)}`;
  for (let i = 1; i < coords.length; i++) {
    const prev = coords[i - 1];
    const curr = coords[i];
    const midX = ((prev[0] + curr[0]) / 2).toFixed(1);
    d += ` C${midX},${prev[1].toFixed(1)} ${midX},${curr[1].toFixed(1)} ${curr[0].toFixed(1)},${curr[1].toFixed(1)}`;
  }
  return d;
}

export function TrendChart({ points }: TrendChartProps) {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  const W = 520;
  const H = 188;
  const padL = 28;
  const padR = 10;
  const padT = 14;
  const padB = 22;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const baseY = padT + plotH;

  if (points.length < 2) {
    return (
      <div className="flex h-[188px] items-center justify-center rounded-lg bg-[var(--bg-subtle)] text-[12.5px] text-[var(--ink-3)]">
        等待人脸入镜约 3 秒后绘制实时曲线
      </div>
    );
  }

  const toCoords = (key: "wellness_score" | "stress_score" | "fatigue_score") =>
    points.map((pt, idx): [number, number] => {
      const x = padL + (idx / (points.length - 1)) * plotW;
      const val = Math.max(0, Math.min(100, pt[key]));
      const y = padT + (1 - val / 100) * plotH;
      return [x, y];
    });

  const wellCoords = toCoords("wellness_score");
  const stressCoords = toCoords("stress_score");
  const fatCoords = toCoords("fatigue_score");

  const wellPath = buildPath(wellCoords);
  const activeIdx = hoverIdx !== null && hoverIdx < points.length ? hoverIdx : null;
  const activePt = activeIdx !== null ? points[activeIdx] : null;

  return (
    <div className="relative">
      <svg
        viewBox={`0 0 ${W} ${H}`}
        className="block h-[188px] w-full select-none"
        role="img"
        aria-label="活力、压力与疲劳实时趋势图"
        onMouseLeave={() => setHoverIdx(null)}
        onMouseMove={(e) => {
          const rect = e.currentTarget.getBoundingClientRect();
          const relX = ((e.clientX - rect.left) / rect.width) * W;
          const ratio = Math.max(0, Math.min(1, (relX - padL) / plotW));
          setHoverIdx(Math.round(ratio * (points.length - 1)));
        }}
      >
        {[0, 50, 100].map((v) => {
          const y = padT + (1 - v / 100) * plotH;
          return (
            <g key={v}>
              <line
                x1={padL}
                y1={y}
                x2={W - padR}
                y2={y}
                stroke="#e5e7eb"
                strokeWidth="1"
              />
              <text
                x={padL - 6}
                y={y + 3.5}
                textAnchor="end"
                fill="#788088"
                fontFamily="JetBrains Mono, monospace"
                fontSize="10"
              >
                {v}
              </text>
            </g>
          );
        })}

        <path d={buildPath(stressCoords)} fill="none" stroke="#b8620b" strokeWidth="1.5" />
        <path d={buildPath(fatCoords)} fill="none" stroke="#c53429" strokeWidth="1.5" />
        <path d={wellPath} fill="none" stroke="#0f6b4e" strokeWidth="2.2" />

        {activeIdx !== null && (
          <g>
            <line
              x1={wellCoords[activeIdx][0]}
              y1={padT}
              x2={wellCoords[activeIdx][0]}
              y2={baseY}
              stroke="#9ca3af"
              strokeDasharray="2 2"
              strokeWidth="1"
            />
            <circle cx={wellCoords[activeIdx][0]} cy={wellCoords[activeIdx][1]} r="3.5" fill="#0f6b4e" />
            <circle cx={stressCoords[activeIdx][0]} cy={stressCoords[activeIdx][1]} r="3" fill="#b8620b" />
            <circle cx={fatCoords[activeIdx][0]} cy={fatCoords[activeIdx][1]} r="3" fill="#c53429" />
          </g>
        )}

        <text x={padL} y={H - 4} fill="#788088" fontFamily="JetBrains Mono, monospace" fontSize="10">
          {points[0].time_label}
        </text>
        <text
          x={W - padR}
          y={H - 4}
          textAnchor="end"
          fill="#788088"
          fontFamily="JetBrains Mono, monospace"
          fontSize="10"
        >
          {points[points.length - 1].time_label}
        </text>
      </svg>

      {activePt && (
        <div className="num pointer-events-none absolute right-1 top-0 flex items-center gap-3 rounded border border-[var(--line)] bg-white/95 px-2.5 py-1 text-[11px]">
          <span className="text-[var(--ink-3)]">{activePt.time_label}</span>
          <span className="text-[var(--pine)]">活力 {activePt.wellness_score}</span>
          <span className="text-[var(--amber)]">压力 {activePt.stress_score}</span>
          <span className="text-[var(--red)]">疲劳 {activePt.fatigue_score}</span>
        </div>
      )}
    </div>
  );
}
