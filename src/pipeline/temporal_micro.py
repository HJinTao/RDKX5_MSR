"""时序微表情捕获器与生理疲劳融合引擎。

核心能力：
1. 入镜 3 秒个人静息基线自校准（消除天生小眼睛、严肃脸的误报）；
2. 60 秒滑动窗计算 PERCLOS、眨眼率、微睡眠前兆、抗说话打哈欠检出；
3. 0.12s ~ 0.70s 短窗口瞬态微表情捕获（微皱眉闪现、隐性抿唇、瞬时挑眉、嘴角微扬）；
4. 将 EmotiEffNet 8 类表情 + Valence/Arousal 与几何生理指标融合为 6 大养生情绪状态。
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime

import numpy as np

from src.common.models import CANONICAL_EMOTIONS, MicroExpressionEvent, PhysioMetrics
from src.pipeline.face_geometry import GeometricFeatures

# EmotiEffNet (enet_b0_8_va_mtl) 官方 8 类顺序
EMOTIEFF_CLASSES: tuple[str, ...] = (
    "Anger",
    "Contempt",
    "Disgust",
    "Fear",
    "Happiness",
    "Neutral",
    "Sadness",
    "Surprise",
)

MICRO_CHANNEL_LABELS: dict[str, str] = {
    "brow_furrow": "微皱眉闪现",
    "lip_tight": "隐性抿唇",
    "brow_raise": "瞬时挑眉",
    "smile_flash": "嘴角微扬",
}


@dataclass
class _PulseTracker:
    """单通道瞬态微表情脉冲状态机（追踪 onset -> apex -> offset）。"""

    active: bool = False
    start_ts: float = 0.0
    peak_val: float = 0.0
    last_emit_ts: float = -100.0


@dataclass
class _BaselineProfile:
    """个人自然静息参考基线（按 2d106det 实测分布设默认初值）。"""

    ear: float = 0.23
    brow_inner_dist: float = 0.38
    brow_eye_height: float = 0.22
    lip_thickness: float = 0.28
    mouth_corner_lift: float = 0.0
    iod: float = 60.0
    head_pitch: float = 0.0
    head_roll: float = 0.0


class TemporalMicroAnalyzer:
    """有状态的时序微表情与生理疲劳解码器（单帧 CPU 耗时 < 0.5 ms）。"""

    def __init__(
        self,
        *,
        calibration_frames: int = 45,
        ema_alpha: float = 0.35,
        window_seconds: float = 60.0,
    ) -> None:
        self._calibration_target = max(10, calibration_frames)
        self._ema_alpha = max(0.1, min(0.8, ema_alpha))
        self._window_seconds = max(15.0, window_seconds)

        self._calib_samples: list[GeometricFeatures] = []
        self._baseline = _BaselineProfile()
        self._calibrated = False

        # 60s 生理事件窗口
        self._eye_closed_window: deque[tuple[float, bool]] = deque(maxlen=2400)
        self._blink_timestamps: deque[float] = deque(maxlen=300)
        self._yawn_timestamps: deque[float] = deque(maxlen=60)
        self._micro_events: deque[MicroExpressionEvent] = deque(maxlen=120)

        # 闭眼、哈欠与坐姿视距持续状态
        self._eye_closed_since: float | None = None
        self._micro_sleep_emitted = False
        self._yawn_since: float | None = None
        self._yawn_emitted = False
        self._too_close_since: float | None = None
        self._too_close_emitted = False
        self._bad_posture_since: float | None = None
        self._bad_posture_emitted = False

        # 上一帧头部姿态（用于过滤剧烈转头导致的几何假脉冲）
        self._prev_pitch: float | None = None
        self._prev_yaw: float | None = None

        # 4 个微表情脉冲状态机
        self._pulses: dict[str, _PulseTracker] = {
            key: _PulseTracker() for key in MICRO_CHANNEL_LABELS
        }

        # 快流平滑状态
        self._ema_scores: dict[str, float] | None = None
        self._ema_fatigue: float | None = None

    @property
    def is_calibrated(self) -> bool:
        return self._calibrated

    @property
    def calibration_progress(self) -> float:
        if self._calibrated:
            return 1.0
        return round(min(1.0, len(self._calib_samples) / float(self._calibration_target)), 2)

    def reset_calibration(self) -> None:
        """清空个人静息基线，重新进入 3 秒自校准流程。"""
        self._calib_samples.clear()
        self._baseline = _BaselineProfile()
        self._calibrated = False
        self._eye_closed_window.clear()
        self._blink_timestamps.clear()
        self._yawn_timestamps.clear()
        self._micro_events.clear()
        self._eye_closed_since = None
        self._yawn_since = None
        self._too_close_since = None
        self._too_close_emitted = False
        self._bad_posture_since = None
        self._bad_posture_emitted = False
        self._ema_scores = None
        self._ema_fatigue = None

    def _update_calibration(self, geom: GeometricFeatures) -> None:
        if self._calibrated:
            return
        # 仅采集正脸、自然坐姿、睁眼、未大张嘴的自然帧进入基线样本
        if (
            abs(geom.head_yaw) <= 28.0
            and abs(geom.head_pitch) <= 28.0
            and abs(geom.head_roll) <= 22.0
            and geom.ear >= 0.14
            and geom.mar <= 0.42
        ):
            self._calib_samples.append(geom)

        # 校准未满前用已采集样本的实时中位数平滑过渡，防止前 3 秒误报
        if len(self._calib_samples) >= 3:
            self._baseline = _BaselineProfile(
                ear=float(np.median([s.ear for s in self._calib_samples])),
                brow_inner_dist=float(np.median([s.brow_inner_dist for s in self._calib_samples])),
                brow_eye_height=float(np.median([s.brow_eye_height for s in self._calib_samples])),
                lip_thickness=float(np.median([s.lip_thickness for s in self._calib_samples])),
                mouth_corner_lift=float(
                    np.median([s.mouth_corner_lift for s in self._calib_samples])
                ),
                iod=float(np.median([s.iod for s in self._calib_samples])),
                head_pitch=float(np.median([s.head_pitch for s in self._calib_samples])),
                head_roll=float(np.median([s.head_roll for s in self._calib_samples])),
            )

        if len(self._calib_samples) >= self._calibration_target:
            self._calibrated = True

    def _prune_windows(self, now_ts: float) -> None:
        cutoff = now_ts - self._window_seconds
        while self._eye_closed_window and self._eye_closed_window[0][0] < cutoff:
            self._eye_closed_window.popleft()
        while self._blink_timestamps and self._blink_timestamps[0] < cutoff:
            self._blink_timestamps.popleft()
        while self._yawn_timestamps and self._yawn_timestamps[0] < cutoff:
            self._yawn_timestamps.popleft()
        while self._micro_events and self._micro_events[0].timestamp < cutoff:
            self._micro_events.popleft()

    def _make_event(
        self,
        now_ts: float,
        event_type: str,
        label_cn: str,
        duration_ms: int,
        intensity: float,
    ) -> MicroExpressionEvent:
        return MicroExpressionEvent(
            timestamp=now_ts,
            time_label=datetime.fromtimestamp(now_ts).strftime("%H:%M:%S"),
            event_type=event_type,
            label_cn=label_cn,
            duration_ms=int(max(80, duration_ms)),
            intensity=round(max(0.0, min(1.0, intensity)), 2),
        )

    def update(
        self,
        *,
        timestamp: float,
        geom: GeometricFeatures,
        emotion_probs_8: np.ndarray,
        valence: float,
        arousal: float,
    ) -> tuple[dict[str, float], str, float, str, PhysioMetrics, MicroExpressionEvent | None]:
        """输入单帧几何特征与情绪模型输出，返回融合后的养生情绪、疲劳分与微表情事件。"""
        self._prune_windows(timestamp)
        self._update_calibration(geom)

        # 1. 头部稳定性门控（过滤快速转头时的几何伪波动）
        head_stable = True
        if self._prev_yaw is not None and self._prev_pitch is not None:
            if (
                abs(geom.head_yaw - self._prev_yaw) > 5.0
                or abs(geom.head_pitch - self._prev_pitch) > 5.0
            ):
                head_stable = False
        self._prev_yaw = geom.head_yaw
        self._prev_pitch = geom.head_pitch

        # 2. 眼部疲劳（自适应 EAR -> PERCLOS / 眨眼率 / 微睡眠）
        ear_thresh = max(0.15, min(0.24, self._baseline.ear * 0.72))
        is_closed = geom.ear < ear_thresh
        self._eye_closed_window.append((timestamp, is_closed))

        emitted_event: MicroExpressionEvent | None = None
        if is_closed:
            if self._eye_closed_since is None:
                self._eye_closed_since = timestamp
                self._micro_sleep_emitted = False
            closed_dur = timestamp - self._eye_closed_since
            if closed_dur >= 0.48 and not self._micro_sleep_emitted:
                self._micro_sleep_emitted = True
                emitted_event = self._make_event(
                    timestamp,
                    "micro_sleep",
                    "眼睑微闭",
                    int(closed_dur * 1000),
                    min(1.0, closed_dur / 1.2),
                )
                self._micro_events.append(emitted_event)
        else:
            if self._eye_closed_since is not None:
                closed_dur = timestamp - self._eye_closed_since
                if 0.06 <= closed_dur <= 0.48:
                    self._blink_timestamps.append(timestamp)
            self._eye_closed_since = None
            self._micro_sleep_emitted = False

        total_eye_frames = len(self._eye_closed_window)
        closed_frames = sum(1 for _, closed in self._eye_closed_window if closed)
        perclos = closed_frames / float(max(1, total_eye_frames))

        window_span = max(
            10.0,
            (
                self._eye_closed_window[-1][0] - self._eye_closed_window[0][0]
                if total_eye_frames >= 2
                else 10.0
            ),
        )
        blink_rate = len(self._blink_timestamps) * (60.0 / window_span)

        # 3. 抗说话打哈欠检测（持续张大嘴 >= 1.2s，普通说话张嘴通常 < 0.45s）
        if geom.mar >= 0.50:
            if self._yawn_since is None:
                self._yawn_since = timestamp
                self._yawn_emitted = False
            yawn_dur = timestamp - self._yawn_since
            if yawn_dur >= 1.2 and not self._yawn_emitted:
                self._yawn_emitted = True
                self._yawn_timestamps.append(timestamp)
                emitted_event = self._make_event(
                    timestamp,
                    "yawn",
                    "明显打哈欠",
                    int(yawn_dur * 1000),
                    min(1.0, (geom.mar - 0.45) / 0.35),
                )
                self._micro_events.append(emitted_event)
        else:
            self._yawn_since = None
            self._yawn_emitted = False

        # 3.5 相对个人静息基线的视距（凑屏过近）与坐姿（持续低头/歪头）检测
        distance_ratio = geom.iod / max(12.0, self._baseline.iod)
        delta_pitch = geom.head_pitch - self._baseline.head_pitch
        delta_roll = abs(geom.head_roll - self._baseline.head_roll)

        too_close_active = False
        bad_posture_active = False
        if len(self._calib_samples) >= 5 and abs(geom.head_yaw) <= 28.0:
            if distance_ratio >= 1.35:
                if self._too_close_since is None:
                    self._too_close_since = timestamp
                    self._too_close_emitted = False
                close_dur = timestamp - self._too_close_since
                if close_dur >= 1.1:
                    too_close_active = True
                    if not self._too_close_emitted:
                        self._too_close_emitted = True
                        ev = self._make_event(
                            timestamp,
                            "too_close",
                            "距离屏幕过近",
                            int(close_dur * 1000),
                            min(1.0, (distance_ratio - 1.25) / 0.45),
                        )
                        self._micro_events.append(ev)
                        if emitted_event is None:
                            emitted_event = ev
            else:
                self._too_close_since = None
                self._too_close_emitted = False

            if delta_pitch <= -13.0 or delta_roll >= 15.0:
                if self._bad_posture_since is None:
                    self._bad_posture_since = timestamp
                    self._bad_posture_emitted = False
                posture_dur = timestamp - self._bad_posture_since
                if posture_dur >= 1.4:
                    bad_posture_active = True
                    if not self._bad_posture_emitted:
                        self._bad_posture_emitted = True
                        label = "持续低头" if delta_pitch <= -13.0 else "歪头偏斜"
                        ev = self._make_event(
                            timestamp,
                            "bad_posture",
                            label,
                            int(posture_dur * 1000),
                            min(1.0, max(abs(delta_pitch), delta_roll) / 28.0),
                        )
                        self._micro_events.append(ev)
                        if emitted_event is None:
                            emitted_event = ev
            else:
                self._bad_posture_since = None
                self._bad_posture_emitted = False
        else:
            self._too_close_since = None
            self._bad_posture_since = None

        if too_close_active:
            posture_status = "凑屏过近"
        elif bad_posture_active:
            posture_status = "低头偏斜" if delta_roll >= 15.0 else "持续低头"
        else:
            posture_status = "端正自然"

        # 4. 相对个人基线的 FACS 微动作强度（0 ~ 1）
        brow_dist_drop = max(
            0.0,
            (self._baseline.brow_inner_dist - geom.brow_inner_dist)
            / max(0.05, self._baseline.brow_inner_dist),
        )
        brow_height_drop = max(
            0.0,
            (self._baseline.brow_eye_height - geom.brow_eye_height)
            / max(0.05, self._baseline.brow_eye_height),
        )
        brow_tension = min(1.0, brow_dist_drop * 2.8 + brow_height_drop * 2.2)

        brow_raise = min(
            1.0,
            max(
                0.0,
                (geom.brow_eye_height - self._baseline.brow_eye_height)
                / max(0.05, self._baseline.brow_eye_height)
                * 3.2,
            ),
        )

        # 仅在闭嘴或微张时计算抿唇紧绷度（避免打哈欠/说话误算）
        if geom.mar < 0.25:
            lip_compress = max(
                0.0,
                (self._baseline.lip_thickness - geom.lip_thickness)
                / max(0.05, self._baseline.lip_thickness),
            )
            lip_tension = min(1.0, lip_compress * 2.6)
        else:
            lip_tension = 0.0

        smile_lift = min(
            1.0,
            max(0.0, (geom.mouth_corner_lift - self._baseline.mouth_corner_lift) * 9.0),
        )

        # 5. 短窗口（0.12s ~ 0.70s）瞬态微表情脉冲捕获
        if head_stable:
            channels = {
                "brow_furrow": (brow_tension, 0.30),
                "lip_tight": (lip_tension, 0.34),
                "brow_raise": (brow_raise, 0.36),
                "smile_flash": (smile_lift, 0.38),
            }
            for ch_name, (val, thresh) in channels.items():
                tracker = self._pulses[ch_name]
                if not tracker.active:
                    if val >= thresh and (timestamp - tracker.last_emit_ts) >= 1.5:
                        tracker.active = True
                        tracker.start_ts = timestamp
                        tracker.peak_val = val
                else:
                    tracker.peak_val = max(tracker.peak_val, val)
                    dur = timestamp - tracker.start_ts
                    if val < thresh * 0.55:
                        if 0.12 <= dur <= 0.70:
                            ev = self._make_event(
                                timestamp,
                                ch_name,
                                MICRO_CHANNEL_LABELS[ch_name],
                                int(dur * 1000),
                                tracker.peak_val,
                            )
                            self._micro_events.append(ev)
                            tracker.last_emit_ts = timestamp
                            if emitted_event is None:
                                emitted_event = ev
                        tracker.active = False
                    elif dur > 0.85:
                        # 超过 0.85 秒属于宏表情/持续态，不再算短促闪现
                        tracker.active = False

        # 6. 融合 8 类情绪 + Valence/Arousal + 几何生理指标 -> 6 大养生情绪 & 疲劳分
        probs = np.asarray(emotion_probs_8, dtype=np.float32).reshape(-1)
        if probs.size < 8:
            probs = np.array([0.05, 0.02, 0.02, 0.02, 0.15, 0.68, 0.04, 0.02], dtype=np.float32)
        p_anger, p_contempt, p_disgust, p_fear, p_happy, p_neutral, p_sad, p_surprise = (
            float(probs[i]) for i in range(8)
        )
        val_clamped = max(-1.0, min(1.0, float(valence)))
        aro_clamped = max(-1.0, min(1.0, float(arousal)))

        # 综合生理疲劳分（0~100）：PERCLOS + 实时闭眼 + 哈欠次数 + 异常眨眼 + 低头 + 低唤醒
        cur_closed_bonus = (
            28.0
            if (self._eye_closed_since is not None and (timestamp - self._eye_closed_since) >= 0.40)
            else 0.0
        )
        yawn_bonus = min(38.0, len(self._yawn_timestamps) * 20.0)
        if self._yawn_since is not None and (timestamp - self._yawn_since) >= 0.8:
            yawn_bonus = max(yawn_bonus, 35.0)
        head_nod_bonus = (
            16.0
            if delta_pitch <= -13.0
            else (10.0 if (too_close_active or bad_posture_active) else 0.0)
        )
        blink_abnormal = (
            10.0 if (total_eye_frames > 60 and (blink_rate < 6.0 or blink_rate > 28.0)) else 0.0
        )
        low_arousal_bonus = max(0.0, -aro_clamped) * 16.0 + p_sad * 14.0

        raw_fatigue = (
            10.0
            + min(55.0, perclos * 160.0)
            + cur_closed_bonus
            + yawn_bonus
            + head_nod_bonus
            + blink_abnormal
            + low_arousal_bonus
        )
        raw_fatigue = max(5.0, min(100.0, raw_fatigue))

        # 6 大养生情绪原始得分融合
        fatigue_ratio = max(0.0, (raw_fatigue - 28.0) / 72.0)
        micro_freq_bonus = min(0.28, len(self._micro_events) * 0.035)
        neg_val = max(0.0, -val_clamped)
        pos_val = max(0.0, val_clamped)
        pos_aro = max(0.0, aro_clamped)

        raw_canonical: dict[str, float] = {
            "happy": max(0.01, p_happy * 0.95 + pos_val * 0.35 + smile_lift * 0.25),
            "calm": max(
                0.01,
                p_neutral * 0.85
                + (1.0 - abs(val_clamped)) * 0.15
                + max(0.0, 0.35 - brow_tension - lip_tension) * 0.25
                - fatigue_ratio * 0.35,
            ),
            "tense": max(
                0.01,
                (p_anger * 0.8 + p_contempt * 0.65) + brow_tension * 0.65 + neg_val * 0.20,
            ),
            "anxious": max(
                0.01,
                (p_fear * 0.85 + p_disgust * 0.65 + p_sad * 0.45)
                + lip_tension * 0.45
                + neg_val * pos_aro * 0.45
                + micro_freq_bonus,
            ),
            "surprised": max(
                0.01,
                p_surprise * 0.95 + brow_raise * 0.40 + pos_aro * 0.12,
            ),
            "fatigued": max(
                0.01,
                fatigue_ratio * 1.15 + p_sad * 0.20 + max(0.0, -aro_clamped) * 0.18,
            ),
        }

        total_score = sum(raw_canonical.values()) or 1.0
        norm_scores = {k: v / total_score for k, v in raw_canonical.items()}

        # 快流 EMA 平滑（防单帧抖动，同时保持 1~2 秒敏捷响应）
        if self._ema_scores is None:
            self._ema_scores = dict(norm_scores)
            self._ema_fatigue = raw_fatigue
        else:
            a = self._ema_alpha
            self._ema_scores = {
                k: a * norm_scores[k] + (1.0 - a) * self._ema_scores[k] for k in CANONICAL_EMOTIONS
            }
            s_sum = sum(self._ema_scores.values()) or 1.0
            self._ema_scores = {k: v / s_sum for k, v in self._ema_scores.items()}
            self._ema_fatigue = a * raw_fatigue + (1.0 - a) * (self._ema_fatigue or raw_fatigue)

        smoothed_scores = {k: round(self._ema_scores[k], 4) for k in CANONICAL_EMOTIONS}
        dominant = max(smoothed_scores, key=lambda k: smoothed_scores[k])
        smoothed_fatigue = round(float(self._ema_fatigue), 1)

        # 生成自然可解释的微表情中文标签
        micro_tag = self._build_micro_tag(
            dominant=dominant,
            emitted_event=emitted_event,
            brow_tension=brow_tension,
            lip_tension=lip_tension,
            perclos=perclos,
            yawn_active=self._yawn_since is not None and (timestamp - self._yawn_since) >= 0.8,
            too_close_active=too_close_active,
            bad_posture_active=bad_posture_active,
            smile_lift=smile_lift,
        )

        physio = PhysioMetrics(
            ear=round(geom.ear, 3),
            mar=round(geom.mar, 3),
            perclos=round(perclos, 3),
            blink_rate=round(blink_rate, 1),
            yawn_count=len(self._yawn_timestamps),
            brow_tension=round(brow_tension, 3),
            lip_tension=round(lip_tension, 3),
            head_pitch=geom.head_pitch,
            head_yaw=geom.head_yaw,
            head_roll=geom.head_roll,
            valence=round(val_clamped, 3),
            arousal=round(aro_clamped, 3),
            micro_events_per_min=len(self._micro_events),
            calibrated=self._calibrated,
            calibration_progress=self.calibration_progress,
            distance_ratio=round(distance_ratio, 2),
            posture_status=posture_status,
        )

        return smoothed_scores, dominant, smoothed_fatigue, micro_tag, physio, emitted_event

    @staticmethod
    def _build_micro_tag(
        *,
        dominant: str,
        emitted_event: MicroExpressionEvent | None,
        brow_tension: float,
        lip_tension: float,
        perclos: float,
        yawn_active: bool,
        too_close_active: bool,
        bad_posture_active: bool,
        smile_lift: float,
    ) -> str:
        if emitted_event is not None:
            return f"{emitted_event.label_cn} ({emitted_event.duration_ms}ms)"
        if yawn_active:
            return "张口打哈欠"
        if too_close_active:
            return "距离屏幕过近 · 请后仰护眼"
        if bad_posture_active:
            return "持续低头歪头 · 注意颈椎放松"
        if perclos >= 0.22 or dominant == "fatigued":
            return "眼睑轻垂 · 眨眼放缓"
        if brow_tension >= 0.35 or dominant == "tense":
            return "眉心微蹙 · 轻度皱眉"
        if lip_tension >= 0.35 or dominant == "anxious":
            return "微抿嘴唇 · 情绪紧绷"
        if dominant == "surprised":
            return "瞬时挑眉 · 微幅惊愕"
        if smile_lift >= 0.25 or dominant == "happy":
            return "嘴角上扬 · 眼角舒展"
        return "眉眼舒展 · 气色平和"
