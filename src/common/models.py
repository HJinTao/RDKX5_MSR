"""跨模块共享数据结构定义。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

EMOTION_LABELS_CN: dict[str, str] = {
    "calm": "平和放松",
    "happy": "愉悦舒展",
    "tense": "紧张皱眉",
    "fatigued": "疲惫困倦",
    "anxious": "焦虑烦躁",
    "surprised": "微幅惊愕",
}

CANONICAL_EMOTIONS: tuple[str, ...] = tuple(EMOTION_LABELS_CN.keys())


@dataclass
class FaceBox:
    """人脸检测边界框（像素坐标）。"""

    x: int
    y: int
    w: int
    h: int
    confidence: float = 1.0


@dataclass
class MicroExpressionEvent:
    """短时间窗口内捕获的瞬态微表情或生理事件。"""

    timestamp: float
    time_label: str
    event_type: str
    label_cn: str
    duration_ms: int
    intensity: float = 0.5


@dataclass
class PhysioMetrics:
    """基于 106 关键点与情绪效价提取的可解释生理微动作指标。"""

    ear: float = 0.0
    mar: float = 0.0
    perclos: float = 0.0
    blink_rate: float = 0.0
    yawn_count: int = 0
    brow_tension: float = 0.0
    lip_tension: float = 0.0
    head_pitch: float = 0.0
    head_yaw: float = 0.0
    head_roll: float = 0.0
    valence: float = 0.0
    arousal: float = 0.0
    micro_events_per_min: int = 0
    calibrated: bool = False
    calibration_progress: float = 0.0
    distance_ratio: float = 1.0
    posture_status: str = "端正自然"


@dataclass
class ExpressionResult:
    """单帧微表情与疲劳分析结果。"""

    timestamp: float
    face_detected: bool
    face_box: FaceBox | None
    dominant_emotion: str
    emotion_scores: dict[str, float]
    micro_expression_tag: str
    fatigue_score: float
    inference_ms: float
    backend_name: str
    landmarks: list[tuple[float, float]] | None = None
    physio: PhysioMetrics | None = None
    micro_event: MicroExpressionEvent | None = None


@dataclass
class TimelinePoint:
    """健康趋势折线图上的单个采样点。"""

    timestamp: float
    time_label: str
    wellness_score: int
    stress_score: int
    fatigue_score: int
    emotion: str


@dataclass
class AdviceCard:
    """离线养生规则库输出的健康解读与建议卡片。"""

    level: str  # "good" | "notice" | "warning"
    title: str
    badge: str
    summary: str
    micro_decode: str
    actions: list[str]
    tcm_tip: str
    voice_text: str
    voice_key: str = "calm_good"


@dataclass
class WellnessSnapshot:
    """面向网页看板与 API 的完整实时状态快照。"""

    timestamp: float
    wellness_score: int
    stress_score: int
    fatigue_score: int
    fatigue_level: str
    mood_state: str
    dominant_emotion: str
    dominant_emotion_cn: str
    micro_expression_tag: str
    face_detected: bool
    emotion_distribution: dict[str, float]
    timeline: list[TimelinePoint]
    advice: AdviceCard
    sample_count: int
    fps: float
    inference_ms: float
    source_name: str
    backend_name: str
    scenario: str
    privacy_mode: str = "100% 本地离线推理"
    physio: PhysioMetrics = field(default_factory=PhysioMetrics)
    recent_micro_events: list[MicroExpressionEvent] = field(default_factory=list)
    calibrated: bool = False
    calibration_progress: float = 0.0
    input_mode: str = "camera"
    available_videos: list[str] = field(default_factory=list)
    active_video: str = ""
    tts_enabled: bool = False
    tts_backend: str = "browser"
    voice_event_id: int = 0
    voice_event_text: str = ""
    voice_key: str = ""
    voice_local_played: bool = False

    def to_dict(self) -> dict[str, Any]:
        """转换为可直接 JSON 序列化的字典。"""
        data = asdict(self)
        data["emotion_labels_cn"] = EMOTION_LABELS_CN
        return data


@dataclass
class HealthReport:
    """阶段性微表情健康小结报告。"""

    generated_at: str
    duration_seconds: int
    sample_count: int
    mode: str
    overall_score: int
    headline: str
    summary: str
    key_findings: list[str] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)
    mode_label: str = "本地离线规则库"

    def to_dict(self) -> dict[str, Any]:
        """转换为字典。"""
        return asdict(self)
