import { useCallback, useEffect, useRef, useState } from "react";
import type { ConnectionMode, HealthReport, WellnessSnapshot } from "../types/wellness";

export function useWellnessStream() {
  const [snapshot, setSnapshot] = useState<WellnessSnapshot | null>(null);
  const [connection, setConnection] = useState<ConnectionMode>("reconnecting");
  const [report, setReport] = useState<HealthReport | null>(null);
  const [reportLoading, setReportLoading] = useState(false);
  const [reportError, setReportError] = useState<string | null>(null);
  const [recalibrating, setRecalibrating] = useState(false);

  const pollRef = useRef<number | null>(null);
  const reconnectRef = useRef<number | null>(null);
  const wsRef = useRef<WebSocket | null>(null);

  const fetchOnce = useCallback(async () => {
    try {
      const res = await fetch("/api/state");
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data: WellnessSnapshot = await res.json();
      setSnapshot(data);
      setConnection((prev) => (prev === "live" ? "live" : "polling"));
    } catch {
      setConnection("reconnecting");
    }
  }, []);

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
          setSnapshot(parsed);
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
      wsRef.current?.close();
    };
  }, [fetchOnce]);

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

  return {
    snapshot,
    connection,
    report,
    reportLoading,
    reportError,
    recalibrating,
    generateReport,
    recalibrateBaseline,
    switchScenario,
  };
}
