"""健康密码评分引擎：基于滑动时间窗口汇总微表情，生成实时指标与阶段小结。"""

from __future__ import annotations

import threading
import time
from collections import deque
from datetime import datetime

from src.common.models import (
    CANONICAL_EMOTIONS,
    EMOTION_LABELS_CN,
    ExpressionResult,
    HealthReport,
    TimelinePoint,
    WellnessSnapshot,
)
from src.wellness.rules import evaluate_offline_advice

MAX_TIMELINE_POINTS = 40


class WellnessEngine:
    """线程安全的健康指数计算与养生建议引擎。"""

    def __init__(self, window_seconds: int = 60) -> None:
        self._window_seconds = max(10, window_seconds)
        self._samples: deque[ExpressionResult] = deque(maxlen=1800)
        self._timeline: deque[TimelinePoint] = deque(maxlen=MAX_TIMELINE_POINTS)
        self._last_timeline_ts: float = 0.0
        self._lock = threading.Lock()
        self._start_ts = time.time()

    def update(self, result: ExpressionResult) -> None:
        """写入一帧新的微表情分析结果，并按需追加趋势图采样点。"""
        with self._lock:
            self._samples.append(result)
            self._prune_expired_locked(result.timestamp)

            if result.timestamp - self._last_timeline_ts >= 1.5:
                wellness, stress, fatigue, dominant = self._compute_metrics_locked()
                self._timeline.append(
                    TimelinePoint(
                        timestamp=result.timestamp,
                        time_label=datetime.fromtimestamp(result.timestamp).strftime("%H:%M:%S"),
                        wellness_score=wellness,
                        stress_score=stress,
                        fatigue_score=fatigue,
                        emotion=dominant,
                    )
                )
                self._last_timeline_ts = result.timestamp

    def _prune_expired_locked(self, now_ts: float) -> None:
        cutoff = now_ts - self._window_seconds
        while len(self._samples) > 1 and self._samples[0].timestamp < cutoff:
            self._samples.popleft()

    def _compute_metrics_locked(self) -> tuple[int, int, int, str]:
        if not self._samples:
            return 85, 20, 15, "calm"

        # 越近的帧权重略高，让仪表盘响应更敏锐同时保持平滑
        n = len(self._samples)
        weight_sum = 0.0
        emo_acc = {emo: 0.0 for emo in CANONICAL_EMOTIONS}
        fatigue_acc = 0.0

        for idx, sample in enumerate(self._samples):
            w = 0.5 + 0.5 * ((idx + 1) / n)
            weight_sum += w
            for emo in CANONICAL_EMOTIONS:
                emo_acc[emo] += sample.emotion_scores.get(emo, 0.0) * w
            fatigue_acc += sample.fatigue_score * w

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
    ) -> WellnessSnapshot:
        """构建当前完整的健康快照，供看板 HTTP/WebSocket 直接消费。"""
        with self._lock:
            now_ts = time.time()
            self._prune_expired_locked(now_ts)
            latest = self._samples[-1] if self._samples else None
            wellness, stress, fatigue, dominant = self._compute_metrics_locked()
            dist = self._compute_distribution_locked()
            micro_tag = latest.micro_expression_tag if latest else "等待人脸入镜"
            face_detected = latest.face_detected if latest else False
            infer_ms = latest.inference_ms if latest else 0.0
            timeline = list(self._timeline)
            sample_count = len(self._samples)

        advice = evaluate_offline_advice(
            wellness_score=wellness,
            stress_score=stress,
            fatigue_score=fatigue,
            dominant_emotion=dominant,
            micro_expression_tag=micro_tag,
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
        )

    def generate_report(self) -> HealthReport:
        """生成本次检测的离线微表情健康小结报告（不上传任何图像数据）。"""
        with self._lock:
            now_ts = time.time()
            self._prune_expired_locked(now_ts)
            wellness, stress, fatigue, dominant = self._compute_metrics_locked()
            dist = self._compute_distribution_locked()
            sample_count = len(self._samples)
            duration = max(1, int(now_ts - self._start_ts))
            micro_tag = self._samples[-1].micro_expression_tag if self._samples else "平稳自然"

        advice = evaluate_offline_advice(
            wellness_score=wellness,
            stress_score=stress,
            fatigue_score=fatigue,
            dominant_emotion=dominant,
            micro_expression_tag=micro_tag,
        )
        sorted_emos = sorted(dist.items(), key=lambda kv: kv[1], reverse=True)
        top_desc = "、".join(
            f"{EMOTION_LABELS_CN.get(k, k)} {v:.0f}%" for k, v in sorted_emos[:3] if v > 0
        )

        findings = [
            f"本次本地端侧共分析 {sample_count} 帧有效微表情样本（统计窗口 {self._window_seconds} 秒）。",
            f"主导情绪分布：{top_desc or '平和放松 100%'}。",
            f"情绪压力指数 {stress}/100，疲劳度指数 {fatigue}/100（{self._fatigue_level_label(fatigue)}）。",
            f"近期典型微表情信号：「{micro_tag}」——{advice.micro_decode}",
        ]

        return HealthReport(
            generated_at=datetime.fromtimestamp(now_ts).strftime("%Y-%m-%d %H:%M:%S"),
            duration_seconds=min(duration, self._window_seconds),
            sample_count=sample_count,
            mode="offline_rules",
            overall_score=wellness,
            headline=advice.title,
            summary=f"{advice.summary} {advice.tcm_tip}",
            key_findings=findings,
            recommendations=list(advice.actions),
        )
