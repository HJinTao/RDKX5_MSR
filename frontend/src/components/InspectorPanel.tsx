import { Check, FileText, Volume2 } from "lucide-react";
import { useState } from "react";
import type { AdviceLevel, HealthReport, WellnessSnapshot } from "../types/wellness";
import { TrendChart } from "./TrendChart";

interface InspectorPanelProps {
  snapshot: WellnessSnapshot | null;
  report: HealthReport | null;
  reportLoading: boolean;
  reportError: string | null;
  onGenerateReport: () => void;
  onSpeakAdvice: () => void;
}

type TabKey = "overview" | "metrics" | "report";

const LEVEL_STYLES: Record<AdviceLevel, { bg: string; text: string }> = {
  good: { bg: "bg-[var(--pine-tint)]", text: "text-[var(--pine)]" },
  notice: { bg: "bg-[var(--amber-tint)]", text: "text-[var(--amber)]" },
  warning: { bg: "bg-[var(--red-tint)]", text: "text-[var(--red)]" },
};

const EMOTION_BAR_COLOR: Record<string, string> = {
  calm: "#0f6b4e",
  happy: "#2c8a6b",
  tense: "#b8620b",
  fatigued: "#c46c38",
  anxious: "#c53429",
  surprised: "#3b6e8c",
};

export function InspectorPanel({
  snapshot,
  report,
  reportLoading,
  reportError,
  onGenerateReport,
  onSpeakAdvice,
}: InspectorPanelProps) {
  const [tab, setTab] = useState<TabKey>("overview");

  const wellness = snapshot?.wellness_score ?? 85;
  const stress = snapshot?.stress_score ?? 20;
  const fatigue = snapshot?.fatigue_score ?? 15;
  const advice = snapshot?.advice;
  const isStandby = Boolean(snapshot && !snapshot.face_detected && advice?.badge === "等待入镜");
  const hasReading = Boolean(snapshot && !isStandby);
  const level: AdviceLevel = advice?.level ?? "good";
  const physio = snapshot?.physio;
  const distEntries = Object.entries(snapshot?.emotion_distribution ?? {});
  const labelsCn = snapshot?.emotion_labels_cn ?? {};

  return (
    <aside className="flex min-h-0 flex-col border-t border-[var(--line)] bg-[var(--bg-surface)] lg:border-l lg:border-t-0">
      {/* 清晰的标准三分段导航栏 */}
      <nav
        aria-label="数据面板切换"
        className="flex shrink-0 border-b border-[var(--line)] px-5 lg:px-6"
      >
        {(
          [
            { id: "overview", label: "当下状态" },
            { id: "metrics", label: "趋势与指标" },
            { id: "report", label: "阶段小结" },
          ] as const
        ).map((item) => {
          const active = tab === item.id;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => setTab(item.id)}
              className={`relative mr-6 cursor-pointer py-3.5 text-[13.5px] font-medium transition-colors ${
                active ? "text-[var(--ink-1)]" : "text-[var(--ink-3)] hover:text-[var(--ink-2)]"
              }`}
            >
              {item.label}
              {active && (
                <span className="absolute inset-x-0 bottom-0 h-[2px] bg-[var(--ink-1)]" />
              )}
            </button>
          );
        })}
      </nav>

      {/* 面板内容区（在桌面端独立滚动，保证整屏稳定） */}
      <div className="flex-1 overflow-y-auto px-5 py-6 lg:px-6">
        {tab === "overview" && (
          <div className="space-y-6">
            {/* 核心状态读数 */}
            <div>
              <div className="flex items-baseline justify-between">
                <div className="flex items-baseline gap-2.5">
                  <span className="num text-[44px] font-semibold leading-none tracking-[-0.03em] text-[var(--ink-1)]">
                    {hasReading ? wellness : "--"}
                  </span>
                  <span className="text-[13px] text-[var(--ink-3)]">综合健康分</span>
                </div>
                <span
                  className={`rounded-md px-2.5 py-1 text-[12px] font-medium ${
                    isStandby
                      ? "bg-[var(--bg-subtle)] text-[var(--ink-2)]"
                      : `${LEVEL_STYLES[level].bg} ${LEVEL_STYLES[level].text}`
                  }`}
                >
                  {advice?.badge ?? "等待入镜"}
                </span>
              </div>

              <div className="mt-5 grid grid-cols-2 gap-6 border-y border-[var(--line)] py-4">
                <div>
                  <div className="flex items-baseline justify-between text-[12.5px]">
                    <span className="text-[var(--ink-2)]">情绪压力</span>
                    <span className="num font-semibold text-[var(--ink-1)]">
                      {hasReading ? stress : "--"}
                    </span>
                  </div>
                  <div className="mt-2 h-1 w-full overflow-hidden rounded-full bg-[var(--bg-subtle)]">
                    <div
                      className="bar-transition h-full rounded-full bg-[var(--amber)]"
                      style={{ width: `${hasReading ? stress : 0}%` }}
                    />
                  </div>
                </div>

                <div>
                  <div className="flex items-baseline justify-between text-[12.5px]">
                    <span className="text-[var(--ink-2)]">用眼疲劳</span>
                    <span className="num font-semibold text-[var(--ink-1)]">
                      {hasReading ? fatigue : "--"}
                    </span>
                  </div>
                  <div className="mt-2 h-1 w-full overflow-hidden rounded-full bg-[var(--bg-subtle)]">
                    <div
                      className="bar-transition h-full rounded-full bg-[var(--red)]"
                      style={{ width: `${hasReading ? fatigue : 0}%` }}
                    />
                  </div>
                </div>
              </div>
            </div>

            {/* 离线养生调理建议 */}
            <div>
              <h2 className="text-[16px] font-semibold tracking-[-0.01em] text-[var(--ink-1)]">
                {advice ? advice.title.replace(/\s*·\s*/g, "，") : "等待采集面部状态"}
              </h2>
              <p className="mt-2 text-[13.5px] leading-relaxed text-[var(--ink-2)]">
                {advice?.summary ?? "正对摄像头数秒后，系统将根据你的实时微表情与疲劳迹象给出离线养生建议。"}
              </p>

              {advice?.actions && advice.actions.length > 0 && (
                <ul className="mt-4 space-y-2.5">
                  {advice.actions.map((step, idx) => (
                    <li
                      key={idx}
                      className="flex items-start gap-2.5 text-[13.5px] leading-snug text-[var(--ink-1)]"
                    >
                      <Check
                        className="mt-0.5 h-4 w-4 shrink-0 text-[var(--pine)]"
                        strokeWidth={2}
                      />
                      <span>{step}</span>
                    </li>
                  ))}
                </ul>
              )}

              {advice?.tcm_tip && (
                <p className="mt-5 rounded-lg bg-[var(--bg-subtle)] px-3.5 py-3 text-[12.5px] leading-relaxed text-[var(--ink-2)]">
                  {advice.tcm_tip}
                </p>
              )}
            </div>

            {/* 底部轻操作栏 */}
            <div className="flex items-center gap-2.5 pt-1">
              <button
                type="button"
                onClick={() => {
                  setTab("report");
                  onGenerateReport();
                }}
                className="inline-flex h-9 cursor-pointer items-center gap-2 rounded-lg bg-[var(--pine)] px-4 text-[13px] font-medium text-white transition-colors hover:bg-[var(--pine-hover)]"
              >
                <FileText className="h-4 w-4" strokeWidth={1.8} />
                生成本次小结
              </button>

              <button
                type="button"
                onClick={onSpeakAdvice}
                disabled={!advice?.voice_text}
                className="inline-flex h-9 cursor-pointer items-center gap-2 rounded-lg border border-[var(--line-strong)] bg-[var(--bg-surface)] px-3.5 text-[13px] font-medium text-[var(--ink-1)] transition-colors hover:bg-[var(--bg-subtle)] disabled:opacity-40"
              >
                <Volume2 className="h-4 w-4 text-[var(--ink-2)]" strokeWidth={1.8} />
                语音播报
              </button>
            </div>
          </div>
        )}

        {tab === "metrics" && (
          <div className="space-y-6">
            <div>
              <div className="mb-3 flex items-center justify-between">
                <h2 className="text-[14px] font-semibold text-[var(--ink-1)]">60 秒趋势曲线</h2>
                <div className="flex items-center gap-3 text-[11.5px] text-[var(--ink-2)]">
                  <span className="inline-flex items-center gap-1">
                    <span className="h-2 w-2 rounded-full bg-[var(--pine)]" />
                    活力
                  </span>
                  <span className="inline-flex items-center gap-1">
                    <span className="h-2 w-2 rounded-full bg-[var(--amber)]" />
                    压力
                  </span>
                  <span className="inline-flex items-center gap-1">
                    <span className="h-2 w-2 rounded-full bg-[var(--red)]" />
                    疲劳
                  </span>
                </div>
              </div>
              <TrendChart points={snapshot?.timeline ?? []} />
            </div>

            {/* 106 关键点生理细项表 */}
            <div>
              <h2 className="mb-3 text-[14px] font-semibold text-[var(--ink-1)]">
                面部关键点生理指标
              </h2>
              <dl className="grid grid-cols-2 gap-x-6 gap-y-3 border-y border-[var(--line)] py-3.5 text-[13px]">
                <div className="flex items-baseline justify-between">
                  <dt className="text-[var(--ink-2)]">闭眼占比 PERCLOS</dt>
                  <dd className="num font-semibold text-[var(--ink-1)]">
                    {((physio?.perclos ?? 0) * 100).toFixed(1)}%
                  </dd>
                </div>
                <div className="flex items-baseline justify-between">
                  <dt className="text-[var(--ink-2)]">眨眼频次</dt>
                  <dd className="num font-semibold text-[var(--ink-1)]">
                    {Math.round(physio?.blink_rate ?? 0)} 次/分
                  </dd>
                </div>
                <div className="flex items-baseline justify-between">
                  <dt className="text-[var(--ink-2)]">打哈欠次数</dt>
                  <dd className="num font-semibold text-[var(--ink-1)]">
                    {physio?.yawn_count ?? 0} 次
                  </dd>
                </div>
                <div className="flex items-baseline justify-between">
                  <dt className="text-[var(--ink-2)]">眉心紧绷 AU4</dt>
                  <dd className="num font-semibold text-[var(--ink-1)]">
                    {Math.round((physio?.brow_tension ?? 0) * 100)}%
                  </dd>
                </div>
                <div className="flex items-baseline justify-between">
                  <dt className="text-[var(--ink-2)]">情绪效价 Valence</dt>
                  <dd className="num font-semibold text-[var(--ink-1)]">
                    {(physio?.valence ?? 0) >= 0 ? "+" : ""}
                    {(physio?.valence ?? 0).toFixed(2)}
                  </dd>
                </div>
                <div className="flex items-baseline justify-between">
                  <dt className="text-[var(--ink-2)]">视距与坐姿</dt>
                  <dd
                    className={`font-semibold ${
                      physio?.posture_status && physio.posture_status !== "端正自然"
                        ? "text-[var(--amber)]"
                        : "text-[var(--pine)]"
                    }`}
                  >
                    {snapshot?.face_detected ? (physio?.posture_status ?? "端正自然") : "待机"}
                  </dd>
                </div>
              </dl>
            </div>

            {/* 六维情绪占比 */}
            <div>
              <h2 className="mb-3 text-[14px] font-semibold text-[var(--ink-1)]">情绪分布</h2>
              <div className="space-y-2.5">
                {distEntries.map(([key, pct]) => (
                  <div key={key} className="grid grid-cols-[68px_1fr_46px] items-center gap-3 text-[12.5px]">
                    <span className="text-[var(--ink-2)]">{labelsCn[key] ?? key}</span>
                    <div className="h-1.5 overflow-hidden rounded-full bg-[var(--bg-subtle)]">
                      <div
                        className="bar-transition h-full rounded-full"
                        style={{
                          width: `${Math.min(100, pct)}%`,
                          backgroundColor: EMOTION_BAR_COLOR[key] ?? "#0f6b4e",
                        }}
                      />
                    </div>
                    <span className="num text-right text-[var(--ink-1)]">
                      {Number(pct).toFixed(1)}%
                    </span>
                  </div>
                ))}
              </div>
            </div>
          </div>
        )}

        {tab === "report" && (
          <div className="space-y-5">
            <div className="flex items-center justify-between gap-3">
              <div>
                <h2 className="text-[15px] font-semibold text-[var(--ink-1)]">阶段健康评估小结</h2>
                <p className="mt-0.5 text-[12.5px] text-[var(--ink-3)]">
                  仅汇总脱敏数字统计，断网自动使用本地养生规则库
                </p>
              </div>
              <button
                type="button"
                disabled={reportLoading}
                onClick={onGenerateReport}
                className="inline-flex h-9 shrink-0 cursor-pointer items-center gap-1.5 rounded-lg bg-[var(--pine)] px-3.5 text-[13px] font-medium text-white transition-colors hover:bg-[var(--pine-hover)] disabled:opacity-50"
              >
                <FileText className="h-4 w-4" strokeWidth={1.8} />
                {reportLoading ? "生成中..." : "刷新报告"}
              </button>
            </div>

            {reportError && <p className="text-[13px] text-[var(--red)]">{reportError}</p>}

            {report ? (
              <div className="space-y-4 border-t border-[var(--line)] pt-4">
                <div className="flex items-baseline justify-between gap-2">
                  <h3 className="text-[16px] font-semibold text-[var(--ink-1)]">
                    {report.headline.replace(/\s*·\s*/g, "，")}
                  </h3>
                  <span className="num shrink-0 text-[18px] font-semibold text-[var(--pine)]">
                    {report.overall_score} 分
                  </span>
                </div>

                <div className="flex flex-wrap items-center justify-between gap-2 text-[11.5px]">
                  <span className="num text-[var(--ink-3)]">生成时间 {report.generated_at}</span>
                  <span
                    className={`rounded px-2 py-0.5 font-medium ${
                      report.mode === "llm_enhanced"
                        ? "bg-[var(--pine-tint)] text-[var(--pine)]"
                        : "bg-[var(--bg-subtle)] text-[var(--ink-2)]"
                    }`}
                  >
                    {report.mode_label ??
                      (report.mode === "llm_enhanced" ? "大模型润色（仅脱敏统计）" : "本地离线规则库")}
                  </span>
                </div>

                <p className="text-[13.5px] leading-relaxed text-[var(--ink-2)]">
                  {report.summary}
                </p>

                <div className="border-t border-[var(--line)] pt-4">
                  <h4 className="mb-2.5 text-[13px] font-semibold text-[var(--ink-1)]">
                    监测数据摘要
                  </h4>
                  <ul className="space-y-2 text-[13px] leading-relaxed text-[var(--ink-2)]">
                    {report.key_findings.map((item, idx) => (
                      <li key={idx} className="flex items-start gap-2">
                        <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-[var(--ink-3)]" />
                        <span>{item}</span>
                      </li>
                    ))}
                  </ul>
                </div>

                {report.recommendations && report.recommendations.length > 0 && (
                  <div className="border-t border-[var(--line)] pt-4">
                    <h4 className="mb-2.5 text-[13px] font-semibold text-[var(--ink-1)]">
                      可执行调理建议
                    </h4>
                    <ul className="space-y-2 text-[13px] leading-snug text-[var(--ink-1)]">
                      {report.recommendations.map((rec, idx) => (
                        <li key={idx} className="flex items-start gap-2">
                          <Check
                            className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[var(--pine)]"
                            strokeWidth={2}
                          />
                          <span>{rec}</span>
                        </li>
                      ))}
                    </ul>
                  </div>
                )}
              </div>
            ) : (
              <div className="rounded-lg bg-[var(--bg-subtle)] p-5 text-[13px] text-[var(--ink-2)]">
                点击右上角「刷新报告」，即可汇总当前时间窗内的微表情分布、压力与疲劳数据生成文字小结。
              </div>
            )}
          </div>
        )}
      </div>
    </aside>
  );
}
