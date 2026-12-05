"""模拟推理后端：用于在阶段 1 完整验证健康评分、离线养生规则与网页看板闭环。"""

from __future__ import annotations

import math
import random
import time

import numpy as np

from src.common.models import CANONICAL_EMOTIONS, ExpressionResult, FaceBox
from src.runtime.base import InferenceBackend

SCENARIO_PROFILES: dict[str, dict[str, object]] = {
    "calm": {
        "dominant": "calm",
        "weights": {
            "calm": 0.62,
            "happy": 0.22,
            "tense": 0.06,
            "fatigued": 0.05,
            "anxious": 0.03,
            "surprised": 0.02,
        },
        "fatigue": 18.0,
        "micro_tags": ["眉眼舒展", "自然放松", "呼吸平稳"],
    },
    "happy": {
        "dominant": "happy",
        "weights": {
            "calm": 0.22,
            "happy": 0.66,
            "tense": 0.03,
            "fatigued": 0.03,
            "anxious": 0.02,
            "surprised": 0.04,
        },
        "fatigue": 14.0,
        "micro_tags": ["嘴角上扬", "眼角微弯", "愉悦舒展"],
    },
    "tense": {
        "dominant": "tense",
        "weights": {
            "calm": 0.14,
            "happy": 0.04,
            "tense": 0.56,
            "fatigued": 0.12,
            "anxious": 0.12,
            "surprised": 0.02,
        },
        "fatigue": 46.0,
        "micro_tags": ["眉心微蹙", "咬肌轻紧", "高频轻皱眉"],
    },
    "fatigued": {
        "dominant": "fatigued",
        "weights": {
            "calm": 0.15,
            "happy": 0.03,
            "tense": 0.10,
            "fatigued": 0.62,
            "anxious": 0.08,
            "surprised": 0.02,
        },
        "fatigue": 78.0,
        "micro_tags": ["眼睑轻垂", "眨眼变慢", "神态困倦"],
    },
    "anxious": {
        "dominant": "anxious",
        "weights": {
            "calm": 0.10,
            "happy": 0.03,
            "tense": 0.26,
            "fatigued": 0.14,
            "anxious": 0.43,
            "surprised": 0.04,
        },
        "fatigue": 58.0,
        "micro_tags": ["眼神游移", "微抿嘴唇", "情绪紧绷"],
    },
}

AUTO_CYCLE_ORDER: tuple[str, ...] = ("calm", "happy", "tense", "fatigued", "anxious")


class MockInferenceBackend(InferenceBackend):
    """输出平滑自然微表情波动的模拟推理后端，支持手动/自动切换演示状态。"""

    def __init__(self, initial_scenario: str = "auto") -> None:
        self._scenario = initial_scenario if self._is_valid(initial_scenario) else "auto"
        self._start_ts = time.monotonic()
        self._rng = random.Random(42)

    @staticmethod
    def _is_valid(name: str) -> bool:
        return name == "auto" or name in SCENARIO_PROFILES

    @property
    def backend_name(self) -> str:
        return "Mock 模拟推理引擎 (V1)"

    def load(self) -> None:
        self._start_ts = time.monotonic()

    def set_scenario(self, scenario: str) -> None:
        key = scenario.lower().strip()
        if not self._is_valid(key):
            raise ValueError(f"不支持的演示场景: {scenario}")
        self._scenario = key

    def get_scenario(self) -> str:
        return self._scenario

    def active_emotion_key(self) -> str:
        """返回当前生效的基础情绪键（供模拟视频源同步动画）。"""
        if self._scenario != "auto":
            return self._scenario
        elapsed = time.monotonic() - self._start_ts
        idx = int(elapsed // 14) % len(AUTO_CYCLE_ORDER)
        return AUTO_CYCLE_ORDER[idx]

    def infer(self, frame: np.ndarray) -> ExpressionResult:
        t0 = time.perf_counter()
        h, w = frame.shape[:2]
        active_key = self.active_emotion_key()
        profile = SCENARIO_PROFILES[active_key]

        base_weights: dict[str, float] = profile["weights"]  # type: ignore[assignment]
        wave = 0.04 * math.sin(time.monotonic() * 1.4)
        raw_scores: dict[str, float] = {}
        total = 0.0
        for emo in CANONICAL_EMOTIONS:
            jitter = self._rng.uniform(-0.025, 0.025)
            val = max(0.01, base_weights[emo] + (wave if emo == active_key else -wave / 5) + jitter)
            raw_scores[emo] = val
            total += val

        scores = {emo: round(val / total, 4) for emo, val in raw_scores.items()}
        dominant = max(scores, key=lambda k: scores[k])

        micro_tags: list[str] = profile["micro_tags"]  # type: ignore[assignment]
        tag_idx = int(time.monotonic() // 4) % len(micro_tags)
        base_fatigue: float = profile["fatigue"]  # type: ignore[assignment]
        fatigue = max(0.0, min(100.0, base_fatigue + 4.0 * math.sin(time.monotonic() * 0.7)))

        box = FaceBox(
            x=int(w * 0.34),
            y=int(h * 0.24),
            w=int(w * 0.32),
            h=int(h * 0.50),
            confidence=0.98,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 + self._rng.uniform(2.5, 4.2)

        return ExpressionResult(
            timestamp=time.time(),
            face_detected=True,
            face_box=box,
            dominant_emotion=dominant,
            emotion_scores=scores,
            micro_expression_tag=micro_tags[tag_idx],
            fatigue_score=round(fatigue, 1),
            inference_ms=round(elapsed_ms, 2),
            backend_name=self.backend_name,
        )

    def close(self) -> None:
        return None
