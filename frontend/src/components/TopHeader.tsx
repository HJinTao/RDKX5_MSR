import { Maximize2, Minimize2, RotateCcw, Volume2, VolumeX } from "lucide-react";
import { useEffect, useState } from "react";
import type { ConnectionMode, InputMode, WellnessSnapshot } from "../types/wellness";

interface TopHeaderProps {
  snapshot: WellnessSnapshot | null;
  connection: ConnectionMode;
  recalibrating: boolean;
  sourceSwitching: boolean;
  onRecalibrate: () => void;
  onSwitchInputMode: (mode: InputMode) => void;
  onToggleTts: () => void;
}

const INPUT_MODES: readonly { id: InputMode; label: string }[] = [
  { id: "camera", label: "实景镜头" },
  { id: "video", label: "演示视频" },
  { id: "mock", label: "模拟场景" },
];

export function TopHeader({
  snapshot,
  connection,
  recalibrating,
  sourceSwitching,
  onRecalibrate,
  onSwitchInputMode,
  onToggleTts,
}: TopHeaderProps) {
  const [isFullscreen, setIsFullscreen] = useState(false);

  useEffect(() => {
    const onFsChange = () => setIsFullscreen(Boolean(document.fullscreenElement));
    document.addEventListener("fullscreenchange", onFsChange);
    return () => document.removeEventListener("fullscreenchange", onFsChange);
  }, []);

  const toggleFullscreen = () => {
    if (!document.fullscreenElement) {
      void document.documentElement.requestFullscreen?.();
    } else {
      void document.exitFullscreen?.();
    }
  };

  const backendShort = snapshot?.backend_name.includes("BPU")
    ? "RDK X5 BPU"
    : snapshot?.backend_name.includes("ONNX")
      ? "ONNX CPU"
      : "模拟后端";

  const statusDot =
    connection === "live"
      ? "bg-[var(--pine)]"
      : connection === "polling"
        ? "bg-[var(--amber)]"
        : "bg-[var(--red)]";

  const activeMode: InputMode = snapshot?.input_mode ?? "camera";
  const ttsOn = Boolean(snapshot?.tts_enabled);

  return (
    <header className="flex min-h-13 shrink-0 flex-wrap items-center justify-between gap-3 border-b border-[var(--line)] bg-[var(--bg-surface)] px-4 py-2 lg:h-13 lg:flex-nowrap lg:px-6 lg:py-0">
      {/* 左侧：品牌字标与隐私标记 */}
      <div className="flex min-w-0 items-center gap-3">
        <span className={`h-2 w-2 shrink-0 rounded-full ${statusDot}`} aria-hidden="true" />
        <h1 className="truncate text-[15px] font-semibold tracking-[-0.015em] text-[var(--ink-1)]">
          微表情里的健康密码
        </h1>
        <span className="hidden text-[12px] text-[var(--ink-3)] xl:inline">本地离线推理</span>
      </div>

      {/* 中部：清爽的输入源三段切换器（答辩现场一键切换） */}
      <div
        role="group"
        aria-label="输入源切换"
        className="order-3 flex w-full items-center justify-center sm:order-none sm:w-auto"
      >
        <div className="inline-flex w-full rounded-lg border border-[var(--line)] bg-[var(--bg-subtle)] p-0.5 sm:w-auto">
          {INPUT_MODES.map((item) => {
            const active = activeMode === item.id;
            return (
              <button
                key={item.id}
                type="button"
                disabled={sourceSwitching}
                onClick={() => onSwitchInputMode(item.id)}
                className={`flex-1 cursor-pointer rounded-md px-2.5 py-1 text-[12px] transition-colors disabled:opacity-50 sm:flex-initial ${
                  active
                    ? "bg-[var(--bg-surface)] font-medium text-[var(--ink-1)] ring-1 ring-[var(--line)]"
                    : "text-[var(--ink-2)] hover:text-[var(--ink-1)]"
                }`}
              >
                {item.label}
              </button>
            );
          })}
        </div>
      </div>

      {/* 右侧：仪器读数与轻操作 */}
      <div className="flex items-center gap-3.5">
        <div className="num hidden items-center gap-3 text-[12px] text-[var(--ink-2)] lg:flex">
          <span className="font-medium text-[var(--ink-1)]">{backendShort}</span>
          <span className="h-3 w-px bg-[var(--line-strong)]" aria-hidden="true" />
          <span>{snapshot ? `${snapshot.fps.toFixed(1)} FPS` : "-- FPS"}</span>
          <span className="h-3 w-px bg-[var(--line-strong)]" aria-hidden="true" />
          <span>{snapshot ? `${snapshot.inference_ms.toFixed(1)} ms` : "-- ms"}</span>
        </div>

        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={onToggleTts}
            aria-pressed={ttsOn}
            title={ttsOn ? "点击静音自动语音提醒" : "点击开启自动语音陪伴提醒"}
            className={`inline-flex h-8 cursor-pointer items-center gap-1.5 rounded-md border px-2.5 text-[12px] font-medium transition-colors ${
              ttsOn
                ? "border-[var(--pine)] bg-[var(--pine-tint)] text-[var(--pine)]"
                : "border-[var(--line)] bg-[var(--bg-surface)] text-[var(--ink-2)] hover:bg-[var(--bg-subtle)] hover:text-[var(--ink-1)]"
            }`}
          >
            {ttsOn ? (
              <>
                <Volume2 className="h-3.5 w-3.5" strokeWidth={1.75} />
                <span className="hidden sm:inline">语音开启</span>
              </>
            ) : (
              <>
                <VolumeX className="h-3.5 w-3.5" strokeWidth={1.75} />
                <span className="hidden sm:inline">语音静音</span>
              </>
            )}
          </button>

          {activeMode !== "mock" && (
            <button
              type="button"
              disabled={recalibrating}
              onClick={onRecalibrate}
              className="inline-flex h-8 cursor-pointer items-center gap-1.5 rounded-md border border-[var(--line)] bg-[var(--bg-surface)] px-2.5 text-[12px] font-medium text-[var(--ink-1)] transition-colors hover:bg-[var(--bg-subtle)] disabled:opacity-50"
            >
              <RotateCcw
                className={`h-3.5 w-3.5 text-[var(--ink-2)] ${recalibrating ? "animate-spin" : ""}`}
                strokeWidth={1.75}
              />
              <span className="hidden sm:inline">重新校准</span>
            </button>
          )}

          <button
            type="button"
            onClick={toggleFullscreen}
            aria-label={isFullscreen ? "退出全屏" : "全屏显示"}
            className="inline-flex h-8 cursor-pointer items-center gap-1.5 rounded-md border border-[var(--line)] bg-[var(--bg-surface)] px-2.5 text-[12px] font-medium text-[var(--ink-1)] transition-colors hover:bg-[var(--bg-subtle)]"
          >
            {isFullscreen ? (
              <>
                <Minimize2 className="h-3.5 w-3.5 text-[var(--ink-2)]" strokeWidth={1.75} />
                <span className="hidden md:inline">退出全屏</span>
              </>
            ) : (
              <>
                <Maximize2 className="h-3.5 w-3.5 text-[var(--ink-2)]" strokeWidth={1.75} />
                <span className="hidden md:inline">全屏</span>
              </>
            )}
          </button>
        </div>
      </div>
    </header>
  );
}
