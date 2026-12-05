import { Maximize2, Minimize2, RotateCcw } from "lucide-react";
import { useEffect, useState } from "react";
import type { ConnectionMode, WellnessSnapshot } from "../types/wellness";

interface TopHeaderProps {
  snapshot: WellnessSnapshot | null;
  connection: ConnectionMode;
  recalibrating: boolean;
  onRecalibrate: () => void;
}

export function TopHeader({
  snapshot,
  connection,
  recalibrating,
  onRecalibrate,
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

  return (
    <header className="flex h-13 shrink-0 items-center justify-between border-b border-[var(--line)] bg-[var(--bg-surface)] px-4 lg:px-6">
      {/* 左侧：克制的品牌字标与硬件状态点 */}
      <div className="flex items-center gap-3 min-w-0">
        <span className={`h-2 w-2 shrink-0 rounded-full ${statusDot}`} aria-hidden="true" />
        <h1 className="truncate text-[15px] font-semibold tracking-[-0.015em] text-[var(--ink-1)]">
          微表情里的健康密码
        </h1>
        <span className="hidden text-[12px] text-[var(--ink-3)] sm:inline">本地离线推理</span>
      </div>

      {/* 右侧：平直精密的仪器读数与操作（零花哨胶囊堆砌） */}
      <div className="flex items-center gap-4">
        <div className="num hidden items-center gap-3 text-[12px] text-[var(--ink-2)] md:flex">
          <span className="font-medium text-[var(--ink-1)]">{backendShort}</span>
          <span className="h-3 w-px bg-[var(--line-strong)]" aria-hidden="true" />
          <span>{snapshot ? `${snapshot.fps.toFixed(1)} FPS` : "-- FPS"}</span>
          <span className="h-3 w-px bg-[var(--line-strong)]" aria-hidden="true" />
          <span>{snapshot ? `${snapshot.inference_ms.toFixed(1)} ms` : "-- ms"}</span>
        </div>

        <div className="flex items-center gap-1.5">
          {snapshot?.scenario === "live" && (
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
              <span>重新校准</span>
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
                <span className="hidden sm:inline">退出全屏</span>
              </>
            ) : (
              <>
                <Maximize2 className="h-3.5 w-3.5 text-[var(--ink-2)]" strokeWidth={1.75} />
                <span className="hidden sm:inline">全屏</span>
              </>
            )}
          </button>
        </div>
      </div>
    </header>
  );
}
