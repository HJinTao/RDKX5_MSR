import { useCallback, useEffect, useRef, useState } from "react";
import type {
  ConnectionMode,
  HealthReport,
  InputMode,
  WellnessSnapshot,
} from "../types/wellness";

function speakInBrowser(text: string) {
  if (!text || typeof window === "undefined" || !("speechSynthesis" in window)) {
    return;
  }
  try {
    window.speechSynthesis.cancel();
    const utter = new SpeechSynthesisUtterance(text);
    utter.lang = "zh-CN";
    utter.rate = 0.96;
    window.speechSynthesis.speak(utter);
  } catch {
    // 兼容无本地语音引擎的精简浏览器环境
  }
}

export function useWellnessStream() {
  const [snapshot, setSnapshot] = useState<WellnessSnapshot | null>(null);
  const [connection, setConnection] = useState<ConnectionMode>("reconnecting");
  const [report, setReport] = useState<HealthReport | null>(null);
  const [reportLoading, setReportLoading] = useState(false);
  const [reportError, setReportError] = useState<string | null>(null);
  const [recalibrating, setRecalibrating] = useState(false);
  const [sourceSwitching, setSourceSwitching] = useState(false);
  const [sourceNotice, setSourceNotice] = useState<string | null>(null);

  const pollRef = useRef<number | null>(null);
  const reconnectRef = useRef<number | null>(null);
  const noticeTimerRef = useRef<number | null>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const lastVoiceEventIdRef = useRef<number | null>(null);

  const applyIncomingSnapshot = useCallback((data: WellnessSnapshot) => {
    if (lastVoiceEventIdRef.current === null) {
      lastVoiceEventIdRef.current = data.voice_event_id ?? 0;
    } else if ((data.voice_event_id ?? 0) > lastVoiceEventIdRef.current) {
      lastVoiceEventIdRef.current = data.voice_event_id;
      if (data.tts_enabled && data.voice_event_text) {
        speakInBrowser(data.voice_event_text);
      }
    }
    setSnapshot(data);
  }, []);

  const fetchOnce = useCallback(async () => {
    try {
      const res = await fetch("/api/state");
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data: WellnessSnapshot = await res.json();
      applyIncomingSnapshot(data);
      setConnection((prev) => (prev === "live" ? "live" : "polling"));
    } catch {
      setConnection("reconnecting");
    }
  }, [applyIncomingSnapshot]);

  useEffect(() => {
    let disposed = false;

    const clearPoll = () => {
      if (pollRef.current !== null) {
        window.clearInterval(pollRef.current);
        pollRef.current = null;
      }
    };

    const startPoll = () => {
      if (pollRef.current === null) {
        pollRef.current = window.setInterval(() => {
          void fetchOnce();
        }, 1000);
      }
    };

    const connectWs = () => {
      if (disposed) return;
      const proto = window.location.protocol === "https:" ? "wss" : "ws";
      const ws = new WebSocket(`${proto}://${window.location.host}/ws/state`);
      wsRef.current = ws;

      ws.onopen = () => {
        if (disposed) return;
        clearPoll();
        setConnection("live");
      };

      ws.onmessage = (event) => {
        if (disposed) return;
        try {
          const parsed: WellnessSnapshot = JSON.parse(event.data);
          applyIncomingSnapshot(parsed);
        } catch {
          // 忽略偶发不完整帧
        }
      };

      ws.onclose = () => {
        if (disposed) return;
        setConnection("polling");
        startPoll();
        reconnectRef.current = window.setTimeout(connectWs, 3500);
      };

      ws.onerror = () => {
        ws.close();
      };
    };

    void fetchOnce();
    connectWs();

    return () => {
      disposed = true;
      clearPoll();
      if (reconnectRef.current !== null) {
        window.clearTimeout(reconnectRef.current);
      }
      if (noticeTimerRef.current !== null) {
        window.clearTimeout(noticeTimerRef.current);
      }
      wsRef.current?.close();
    };
  }, [applyIncomingSnapshot, fetchOnce]);

  const showTransientNotice = useCallback((msg: string | null) => {
    if (noticeTimerRef.current !== null) {
      window.clearTimeout(noticeTimerRef.current);
      noticeTimerRef.current = null;
    }
    setSourceNotice(msg);
    if (msg) {
      noticeTimerRef.current = window.setTimeout(() => {
        setSourceNotice(null);
      }, 6000);
    }
  }, []);

  const generateReport = useCallback(async () => {
    setReportLoading(true);
    setReportError(null);
    try {
      const res = await fetch("/api/report", { method: "POST" });
      if (!res.ok) throw new Error(`请求失败 (${res.status})`);
      const data: HealthReport = await res.json();
      setReport(data);
    } catch {
      setReportError("无法生成阶段小结，请确认板端服务连接正常。");
    } finally {
      setReportLoading(false);
    }
  }, []);

  const recalibrateBaseline = useCallback(async () => {
    setRecalibrating(true);
    try {
      await fetch("/api/recalibrate", { method: "POST" });
      await fetchOnce();
    } finally {
      window.setTimeout(() => setRecalibrating(false), 600);
    }
  }, [fetchOnce]);

  const switchInputMode = useCallback(
    async (mode: InputMode, videoName?: string) => {
      setSourceSwitching(true);
      showTransientNotice(null);
      try {
        const res = await fetch("/api/source", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ mode, video_name: videoName ?? null }),
        });
        if (!res.ok) {
          const errBody = (await res.json().catch(() => ({}))) as { detail?: string };
          showTransientNotice(errBody.detail ?? "切换输入源失败，请稍后重试。");
          return;
        }
        await fetchOnce();
      } catch {
        showTransientNotice("无法连接后端切换输入源，请检查网络或服务状态。");
      } finally {
        setSourceSwitching(false);
      }
    },
    [fetchOnce, showTransientNotice],
  );

  const switchScenario = useCallback(
    async (scenario: string) => {
      await fetch("/api/demo/scenario", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ scenario }),
      });
      await fetchOnce();
    },
    [fetchOnce],
  );

  const toggleTts = useCallback(async () => {
    const nextEnabled = !(snapshot?.tts_enabled ?? false);
    if (!nextEnabled && typeof window !== "undefined" && "speechSynthesis" in window) {
      window.speechSynthesis.cancel();
    }
    await fetch("/api/tts", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ enabled: nextEnabled }),
    });
    await fetchOnce();
  }, [fetchOnce, snapshot?.tts_enabled]);

  const speakAdviceNow = useCallback(async () => {
    const text = snapshot?.advice?.voice_text ?? "";
    if (!text) return;
    speakInBrowser(text);
    try {
      const res = await fetch("/api/tts/speak", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text }),
      });
      if (res.ok) {
        const body = (await res.json()) as { voice_event_id?: number };
        if (typeof body.voice_event_id === "number") {
          lastVoiceEventIdRef.current = body.voice_event_id;
        }
      }
    } catch {
      // 网页本地已发声，忽略网络异常
    }
  }, [snapshot?.advice?.voice_text]);

  return {
    snapshot,
    connection,
    report,
    reportLoading,
    reportError,
    recalibrating,
    sourceSwitching,
    sourceNotice,
    dismissSourceNotice: () => showTransientNotice(null),
    generateReport,
    recalibrateBaseline,
    switchInputMode,
    switchScenario,
    toggleTts,
    speakAdviceNow,
  };
}
