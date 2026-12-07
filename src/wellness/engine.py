"""健康密码评分引擎：基于滑动时间窗口汇总微表情，生成实时指标与阶段小结。"""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from collections.abc import Callable
from datetime import datetime
from typing import Any

from src.common.config import WellnessConfig
from src.common.models import (
    CANONICAL_EMOTIONS,
    EMOTION_LABELS_CN,
    ExpressionResult,
    HealthReport,
    MicroExpressionEvent,
    PhysioMetrics,
    TimelinePoint,
    WellnessSnapshot,
)
from src.wellness.llm_client import SanitizedStatsPayload, polish_report_with_llm
from src.wellness.rules import build_standby_advice, evaluate_offline_advice

MAX_TIMELINE_POINTS = 40
# 实时健康分指数时间衰减常数（秒）：兼顾静坐平稳（±3分）与答辩现场做动作 2~3 秒敏捷响应
SCORE_DECAY_TAU_SECONDS = 3.2
# 无人入镜超过该秒数后，实时卡片自动回到清爽待机态，不再挂着离开前的旧预警
NO_FACE_STANDBY_SECONDS = 3.0


class WellnessEngine:
    """线程安全的健康指数计算与养生建议引擎。"""

    def __init__(self, window_seconds: int = 60) -> None:
        self._window_seconds = max(10, window_seconds)
        self._samples: deque[ExpressionResult] = deque(maxlen=1800)
        self._timeline: deque[TimelinePoint] = deque(maxlen=MAX_TIMELINE_POINTS)
        self._micro_events: deque[MicroExpressionEvent] = deque(maxlen=12)
        self._latest_result: ExpressionResult | None = None
        self._latest_physio: PhysioMetrics = PhysioMetrics()
        self._last_timeline_ts: float = 0.0
        self._lock = threading.Lock()
        self._start_ts = time.time()

    def clear_micro_events(self) -> None:
        """清空近期微表情事件缓存（重新校准基线时调用）。"""
        with self._lock:
            self._micro_events.clear()

    def reset_short_term(self) -> None:
        """切换模拟场景时清空前序残留样本（保留趋势折线），使右侧处方卡立即响应。"""
        with self._lock:
            self._samples.clear()
            self._micro_events.clear()
            self._latest_result = None
            self._latest_physio = PhysioMetrics()

    def reset_window(self) -> None:
        """清空滑动窗口统计与趋势缓存（切换输入源时调用）。"""
        with self._lock:
            self._samples.clear()
            self._timeline.clear()
            self._micro_events.clear()
            self._latest_result = None
            self._latest_physio = PhysioMetrics()
            self._last_timeline_ts = 0.0
            self._start_ts = time.time()

    def update(self, result: ExpressionResult) -> None:
        """写入一帧新的微表情分析结果，并按需追加趋势图采样点。"""
        with self._lock:
            self._latest_result = result
            if result.physio is not None:
                self._latest_physio = result.physio
            if result.micro_event is not None:
                self._micro_events.append(result.micro_event)

            if result.face_detected:
                self._samples.append(result)
                self._prune_expired_locked(result.timestamp)

                if result.timestamp - self._last_timeline_ts >= 1.5:
                    wellness, stress, fatigue, dominant = self._compute_metrics_locked(
                        result.timestamp
                    )
                    self._timeline.append(
                        TimelinePoint(
                            timestamp=result.timestamp,
                            time_label=datetime.fromtimestamp(result.timestamp).strftime(
                                "%H:%M:%S"
                            ),
                            wellness_score=wellness,
                            stress_score=stress,
                            fatigue_score=fatigue,
                            emotion=dominant,
                        )
                    )
                    self._last_timeline_ts = result.timestamp

    def _prune_expired_locked(self, now_ts: float) -> None:
        cutoff = now_ts - self._window_seconds
        while self._samples and self._samples[0].timestamp < cutoff:
            self._samples.popleft()

    def _compute_metrics_locked(self, ref_ts: float | None = None) -> tuple[int, int, int, str]:
        if not self._samples:
            return 85, 20, 15, "calm"

        # 采用基于时间的指数衰减权重：近 3~5 秒动作快速主导状态切换，同时约 80 帧有效平滑抑制抖动
        anchor_ts = (
            self._samples[-1].timestamp
            if ref_ts is None
            else max(ref_ts, self._samples[-1].timestamp)
        )
        weight_sum = 0.0
        emo_acc = {emo: 0.0 for emo in CANONICAL_EMOTIONS}
        fatigue_acc = 0.0

        for sample in self._samples:
            age = max(0.0, anchor_ts - sample.timestamp)
            w = math.exp(-age / SCORE_DECAY_TAU_SECONDS)
            weight_sum += w
            for emo in CANONICAL_EMOTIONS:
                emo_acc[emo] += sample.emotion_scores.get(emo, 0.0) * w
            fatigue_acc += sample.fatigue_score * w

        weight_sum = max(weight_sum, 1e-6)

        avg_emo = {emo: emo_acc[emo] / weight_sum for emo in CANONICAL_EMOTIONS}
        dominant = max(avg_emo, key=lambda k: avg_emo[k])

        stress_raw = (
            avg_emo["tense"] * 88.0 + avg_emo["anxious"] * 100.0 + avg_emo["surprised"] * 35.0
        )
        stress = int(round(max(5.0, min(100.0, stress_raw * 1.15))))

        fatigue_raw = (fatigue_acc / weight_sum) * 0.72 + avg_emo["fatigued"] * 100.0 * 0.28
        fatigue = int(round(max(5.0, min(100.0, fatigue_raw))))

        positive_bonus = (avg_emo["calm"] * 6.0) + (avg_emo["happy"] * 10.0)
        wellness_raw = 100.0 - stress * 0.48 - fatigue * 0.46 + positive_bonus
        wellness = int(round(max(15.0, min(100.0, wellness_raw))))

        return wellness, stress, fatigue, dominant

    def _compute_distribution_locked(self) -> dict[str, float]:
        if not self._samples:
            return {emo: (100.0 if emo == "calm" else 0.0) for emo in CANONICAL_EMOTIONS}

        totals = {emo: 0.0 for emo in CANONICAL_EMOTIONS}
        for sample in self._samples:
            for emo in CANONICAL_EMOTIONS:
                totals[emo] += sample.emotion_scores.get(emo, 0.0)

        grand = sum(totals.values()) or 1.0
        return {emo: round((totals[emo] / grand) * 100.0, 1) for emo in CANONICAL_EMOTIONS}

    @staticmethod
    def _fatigue_level_label(fatigue: int) -> str:
        if fatigue >= 70:
            return "重度疲劳 · 急需休息"
        if fatigue >= 50:
            return "中度疲劳 · 建议小憩"
        if fatigue >= 30:
            return "轻度用眼疲劳"
        return "精力充沛"

    @staticmethod
    def _mood_state_label(wellness: int, stress: int) -> str:
        if stress >= 62:
            return "压力偏高"
        if wellness >= 82:
            return "身心舒畅"
        if wellness >= 65:
            return "平稳可控"
        return "需要调理放松"

    def build_snapshot(
        self,
        *,
        fps: float,
        source_name: str,
        backend_name: str,
        scenario: str,
        input_mode: str = "camera",
        available_videos: list[str] | None = None,
        active_video: str = "",
        tts_enabled: bool = False,
        tts_backend: str = "browser",
        voice_event_id: int = 0,
        voice_event_text: str = "",
        voice_key: str = "",
        voice_local_played: bool = False,
    ) -> WellnessSnapshot:
        """构建当前完整的健康快照，供看板 HTTP/WebSocket 直接消费。"""
        with self._lock:
            now_ts = time.time()
            self._prune_expired_locked(now_ts)
            latest = self._latest_result or (self._samples[-1] if self._samples else None)
            face_detected = latest.face_detected if latest else False
            no_recent_face = (not face_detected) and (
                not self._samples
                or (now_ts - self._samples[-1].timestamp) >= NO_FACE_STANDBY_SECONDS
            )

            if no_recent_face:
                wellness, stress, fatigue, dominant = 85, 20, 15, "calm"
                physio = PhysioMetrics(
                    calibrated=self._latest_physio.calibrated,
                    calibration_progress=self._latest_physio.calibration_progress,
                )
            else:
                wellness, stress, fatigue, dominant = self._compute_metrics_locked(now_ts)
                physio = self._latest_physio

            dist = self._compute_distribution_locked()
            micro_tag = latest.micro_expression_tag if latest else "等待人脸入镜"
            infer_ms = latest.inference_ms if latest else 0.0
            timeline = list(self._timeline)
            sample_count = len(self._samples)
            recent_events = list(reversed(self._micro_events))[:6]

        if no_recent_face:
            advice = build_standby_advice()
        else:
            advice = evaluate_offline_advice(
                wellness_score=wellness,
                stress_score=stress,
                fatigue_score=fatigue,
                dominant_emotion=dominant,
                micro_expression_tag=micro_tag,
                posture_status=physio.posture_status,
            )

        return WellnessSnapshot(
            timestamp=now_ts,
            wellness_score=wellness,
            stress_score=stress,
            fatigue_score=fatigue,
            fatigue_level=self._fatigue_level_label(fatigue),
            mood_state=self._mood_state_label(wellness, stress),
            dominant_emotion=dominant,
            dominant_emotion_cn=EMOTION_LABELS_CN.get(dominant, dominant),
            micro_expression_tag=micro_tag,
            face_detected=face_detected,
            emotion_distribution=dist,
            timeline=timeline,
            advice=advice,
            sample_count=sample_count,
            fps=round(fps, 1),
            inference_ms=round(infer_ms, 2),
            source_name=source_name,
            backend_name=backend_name,
            scenario=scenario,
            physio=physio,
            recent_micro_events=recent_events,
            calibrated=physio.calibrated,
            calibration_progress=physio.calibration_progress,
            input_mode=input_mode,
            available_videos=list(available_videos or []),
            active_video=active_video,
            tts_enabled=tts_enabled,
            tts_backend=tts_backend,
            voice_event_id=voice_event_id,
            voice_event_text=voice_event_text,
            voice_key=voice_key,
            voice_local_played=voice_local_played,
        )

    def generate_report(
        self,
        wellness_cfg: WellnessConfig | None = None,
        llm_transport: Callable[[str, dict[str, str], dict[str, Any], float], dict[str, Any]]
        | None = None,
    ) -> HealthReport:
        """生成本次检测的微表情健康小结（默认离线规则库；开启大模型时仅传脱敏数字统计）。"""
        with self._lock:
            now_ts = time.time()
            self._prune_expired_locked(now_ts)
            wellness, stress, fatigue, dominant = self._compute_metrics_locked()
            dist = self._compute_distribution_locked()
            sample_count = len(self._samples)
            duration = max(1, int(now_ts - self._start_ts))
            micro_tag = self._samples[-1].micro_expression_tag if self._samples else "平稳自然"
            physio = self._latest_physio

        fatigue_label = self._fatigue_level_label(fatigue)
        mood_label = self._mood_state_label(wellness, stress)
        advice = evaluate_offline_advice(
            wellness_score=wellness,
            stress_score=stress,
            fatigue_score=fatigue,
            dominant_emotion=dominant,
            micro_expression_tag=micro_tag,
            posture_status=physio.posture_status,
        )
        sorted_emos = sorted(dist.items(), key=lambda kv: kv[1], reverse=True)
        top_desc = "、".join(
            f"{EMOTION_LABELS_CN.get(k, k)} {v:.0f}%" for k, v in sorted_emos[:3] if v > 0
        )

        findings = [
            f"本次本地端侧共分析 {sample_count} 帧有效微表情样本（统计窗口 {self._window_seconds} 秒）。",
            f"主导情绪分布：{top_desc or '平和放松 100%'}。",
            f"情绪压力指数 {stress}/100，疲劳度指数 {fatigue}/100（{fatigue_label}）。",
            f"近期典型微表情信号：「{micro_tag}」——{advice.micro_decode}",
        ]
        if physio.ear > 0.0:
            findings.append(
                f"生理与体态指标：闭眼占比 PERCLOS {physio.perclos * 100:.1f}%、"
                f"眨眼节律 {physio.blink_rate:.0f} 次/分、打哈欠 {physio.yawn_count} 次、"
                f"瞬态微动作 {physio.micro_events_per_min} 次/分、视距与坐姿「{physio.posture_status}」。"
            )

        effective_duration = min(duration, self._window_seconds)
        baseline_report = HealthReport(
            generated_at=datetime.fromtimestamp(now_ts).strftime("%Y-%m-%d %H:%M:%S"),
            duration_seconds=effective_duration,
            sample_count=sample_count,
            mode="offline_rules",
            overall_score=wellness,
            headline=advice.title,
            summary=f"{advice.summary} {advice.tcm_tip}",
            key_findings=findings,
            recommendations=list(advice.actions),
            mode_label="本地离线规则库",
        )

        if wellness_cfg is None or not wellness_cfg.llm_enabled:
            return baseline_report

        sanitized_stats = SanitizedStatsPayload(
            duration_seconds=effective_duration,
            sample_count=sample_count,
            wellness_score=wellness,
            stress_score=stress,
            fatigue_score=fatigue,
            fatigue_level=fatigue_label,
            mood_state=mood_label,
            dominant_emotion_cn=EMOTION_LABELS_CN.get(dominant, dominant),
            micro_expression_tag=micro_tag,
            emotion_distribution_cn={
                EMOTION_LABELS_CN.get(k, k): v for k, v in sorted_emos if v > 0
            },
            perclos_pct=round(physio.perclos * 100.0, 1),
            blink_rate=round(physio.blink_rate, 1),
            yawn_count=physio.yawn_count,
            brow_tension_pct=int(round(physio.brow_tension * 100.0)),
            micro_events_per_min=physio.micro_events_per_min,
        )
        return polish_report_with_llm(
            baseline_report=baseline_report,
            stats=sanitized_stats,
            cfg=wellness_cfg,
            transport=llm_transport,
        )
