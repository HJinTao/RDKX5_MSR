import type { WellnessSnapshot } from "../types/wellness";

interface VisionMirrorStageProps {
  snapshot: WellnessSnapshot | null;
  onSwitchScenario: (scenario: string) => void;
}

const DEMO_SCENARIOS = [
  { id: "auto", label: "自动" },
  { id: "calm", label: "平和" },
  { id: "happy", label: "愉悦" },
  { id: "tense", label: "紧张" },
  { id: "fatigued", label: "疲惫" },
  { id: "anxious", label: "焦虑" },
] as const;

export function VisionMirrorStage({ snapshot, onSwitchScenario }: VisionMirrorStageProps) {
  const isLive = snapshot?.scenario === "live";
  const events = snapshot?.recent_micro_events ?? [];
  const calibPct = Math.round((snapshot?.calibration_progress ?? 0) * 100);
  const physio = snapshot?.physio;

  return (
    <section className="flex min-h-0 flex-col bg-[var(--bg-subtle)] p-4 lg:p-6">
      {/* 主光学取景视窗：干净大比例，无四角黑胶囊遮挡 */}
      <div className="relative flex-1 overflow-hidden rounded-xl bg-[var(--bg-optical)] aspect-[4/3] lg:aspect-auto">
        <img
          src="/api/video"
          alt="RDK X5 实时摄像头画面"
          className="block h-full w-full object-cover"
        />

        {/* 左上仅保留极简摄像头来源字样 */}
        <div className="pointer-events-none absolute left-3.5 top-3.5 rounded bg-black/55 px-2.5 py-1 text-[11.5px] font-medium text-white/90">
          {snapshot?.source_name ?? "摄像头初始化中"}
        </div>

        {/* 底部整条极简光学状态带：直接读出当前情绪与微表情信号 */}
        <div className="pointer-events-none absolute inset-x-0 bottom-0 flex items-end justify-between gap-4 bg-gradient-to-t from-black/75 via-black/35 to-transparent px-4 pb-3.5 pt-10 text-white">
          <div className="min-w-0">
            <div className="text-[11.5px] text-white/70">实时微表情捕捉</div>
            <div className="mt-0.5 truncate text-[16px] font-semibold tracking-[-0.01em]">
              {snapshot?.face_detected
                ? snapshot.micro_expression_tag.replace(/\s*·\s*/g, " / ")
                : "等待人脸进入画面"}
            </div>
          </div>

          <div className="shrink-0 text-right">
            <div className="text-[11.5px] text-white/70">主导状态</div>
            <div className="mt-0.5 text-[15px] font-medium text-white">
              {snapshot?.face_detected ? snapshot.dominant_emotion_cn : "待机"}
            </div>
          </div>
        </div>
      </div>

      {/* 底部精简信息轨：校准进度 + 瞬态微表情事件（或模拟切换） */}
      <div className="mt-3.5 flex flex-wrap items-center justify-between gap-3">
        {isLive ? (
          <>
            <div className="flex items-center gap-2.5 text-[12.5px]">
              <span
                className={`h-2 w-2 rounded-full ${
                  snapshot?.calibrated ? "bg-[var(--pine)]" : "bg-[var(--amber)]"
                }`}
              />
              <span className="text-[var(--ink-2)]">
                {snapshot?.calibrated
                  ? "个人基线已校准"
                  : snapshot?.face_detected
                    ? `基线采集中 ${calibPct}%`
                    : "正视镜头 3 秒自动校准基线"}
              </span>
            </div>

            <div className="flex flex-wrap items-center gap-2 text-[12px]">
              {events.length > 0 ? (
                events.slice(0, 3).map((ev, idx) => (
                  <span
                    key={`${ev.timestamp}-${idx}`}
                    className="num rounded bg-[var(--bg-surface)] px-2 py-0.5 text-[11.5px] text-[var(--ink-1)] ring-1 ring-[var(--line)]"
                  >
                    {ev.time_label} {ev.label_cn} {ev.duration_ms}ms
                  </span>
                ))
              ) : (
                <span className="num text-[12px] text-[var(--ink-3)]">
                  近 1 分钟微表情闪现 {physio?.micro_events_per_min ?? 0} 次
                </span>
              )}
            </div>
          </>
        ) : (
          <div className="flex w-full flex-wrap items-center justify-between gap-2">
            <span className="text-[12px] text-[var(--ink-3)]">模拟场景调试</span>
            <div className="inline-flex rounded-lg border border-[var(--line)] bg-[var(--bg-surface)] p-0.5">
              {DEMO_SCENARIOS.map((item) => {
                const active = snapshot?.scenario === item.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => onSwitchScenario(item.id)}
                    className={`cursor-pointer rounded-md px-2.5 py-1 text-[12px] transition-colors ${
                      active
                        ? "bg-[var(--ink-1)] font-medium text-white"
                        : "text-[var(--ink-2)] hover:text-[var(--ink-1)]"
                    }`}
                  >
                    {item.label}
                  </button>
                );
              })}
            </div>
          </div>
        )}
      </div>
    </section>
  );
}
