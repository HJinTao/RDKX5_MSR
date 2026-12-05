"""阶段 2（V2）微表情算法、生理疲劳、个人基线校准与 ONNX/BPU 管线验收测试。"""

from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from src.common.config import RuntimeConfig, load_config
from src.common.models import FaceBox
from src.pipeline.engine import AnalysisPipeline
from src.pipeline.face_geometry import DetectedFace, GeometricFeatures, select_primary_face
from src.pipeline.temporal_micro import TemporalMicroAnalyzer
from src.runtime.bpu_backend import bgr_to_nv12
from src.runtime.factory import create_inference_backend
from src.runtime.onnx_backend import OnnxInferenceBackend
from src.web.server import create_app


def _neutral_probs() -> np.ndarray:
    return np.array([0.02, 0.01, 0.01, 0.01, 0.12, 0.78, 0.03, 0.02], dtype=np.float32)


def _baseline_geom(**overrides: float) -> GeometricFeatures:
    data = {
        "ear": 0.28,
        "mar": 0.08,
        "brow_inner_dist": 0.40,
        "brow_eye_height": 0.24,
        "lip_thickness": 0.30,
        "mouth_corner_lift": 0.0,
        "head_pitch": 0.0,
        "head_yaw": 0.0,
        "head_roll": 0.0,
    }
    data.update(overrides)
    return GeometricFeatures(**data)


def test_select_primary_face_locks_main_user_in_crowd() -> None:
    main = DetectedFace(220, 120, 420, 360, confidence=0.95)
    bystander = DetectedFace(20, 140, 100, 240, confidence=0.92)
    prev = FaceBox(215, 118, 200, 240, confidence=0.95)

    chosen = select_primary_face([bystander, main], prev, frame_w=640, frame_h=480)
    assert chosen is not None
    assert chosen.x1 == main.x1


def test_bgr_to_nv12_shape_for_bpu() -> None:
    img = np.zeros((224, 224, 3), dtype=np.uint8)
    nv12 = bgr_to_nv12(img)
    assert nv12.dtype == np.uint8
    assert nv12.shape == (224 * 3 // 2, 224)


def test_personal_baseline_calibration_and_reset() -> None:
    analyzer = TemporalMicroAnalyzer(calibration_frames=12, ema_alpha=0.4)
    t = 1000.0
    for i in range(12):
        _s, _d, _f, _tag, physio, _ev = analyzer.update(
            timestamp=t + i * 0.05,
            geom=_baseline_geom(ear=0.22),  # 模拟天生小眼睛用户
            emotion_probs_8=_neutral_probs(),
            valence=0.05,
            arousal=0.0,
        )
    assert analyzer.is_calibrated is True
    assert physio.calibrated is True
    assert physio.perclos == 0.0  # 校准后小眼睛不被误判为闭眼疲劳

    analyzer.reset_calibration()
    assert analyzer.is_calibrated is False
    assert analyzer.calibration_progress == 0.0


def test_anti_speaking_yawn_and_micro_sleep_detection() -> None:
    analyzer = TemporalMicroAnalyzer(calibration_frames=10, ema_alpha=0.5)
    t = 2000.0
    for _ in range(12):
        analyzer.update(
            timestamp=t,
            geom=_baseline_geom(),
            emotion_probs_8=_neutral_probs(),
            valence=0.0,
            arousal=0.0,
        )
        t += 0.05

    # 1. 模拟连续说话：MAR 短暂张合（每次仅 0.25s），绝不能误报打哈欠
    for _ in range(6):
        for k in range(10):
            mar = 0.56 if k < 5 else 0.10
            _, _, _, _, physio, _ = analyzer.update(
                timestamp=t,
                geom=_baseline_geom(mar=mar),
                emotion_probs_8=_neutral_probs(),
                valence=0.0,
                arousal=0.1,
            )
            t += 0.05
    assert physio.yawn_count == 0

    # 2. 模拟真实打哈欠：MAR >= 0.50 持续 1.5 秒 -> 准确检出 1 次哈欠
    yawn_event = None
    for _ in range(30):
        _, _, fatigue, _, physio, ev = analyzer.update(
            timestamp=t,
            geom=_baseline_geom(mar=0.62),
            emotion_probs_8=_neutral_probs(),
            valence=-0.1,
            arousal=-0.3,
        )
        if ev is not None and ev.event_type == "yawn":
            yawn_event = ev
        t += 0.05
    assert yawn_event is not None
    assert physio.yawn_count == 1
    assert fatigue >= 45.0

    # 3. 模拟微睡眠：闭眼持续 0.65 秒 -> 检出眼睑微闭事件
    sleep_event = None
    for _ in range(14):
        _, _, _, _, _, ev = analyzer.update(
            timestamp=t,
            geom=_baseline_geom(ear=0.10),
            emotion_probs_8=_neutral_probs(),
            valence=-0.1,
            arousal=-0.4,
        )
        if ev is not None and ev.event_type == "micro_sleep":
            sleep_event = ev
        t += 0.05
    assert sleep_event is not None


def test_transient_micro_expression_spotting_pulse() -> None:
    analyzer = TemporalMicroAnalyzer(calibration_frames=10, ema_alpha=0.5)
    t = 3000.0
    for _ in range(12):
        analyzer.update(
            timestamp=t,
            geom=_baseline_geom(),
            emotion_probs_8=_neutral_probs(),
            valence=0.0,
            arousal=0.0,
        )
        t += 0.05

    # 构造一次持续 0.35 秒（7 帧）的短促微皱眉脉冲随后回落
    spotted = None
    for step in range(12):
        is_furrow = step < 7
        geom = _baseline_geom(
            brow_inner_dist=0.33 if is_furrow else 0.40,
            brow_eye_height=0.20 if is_furrow else 0.24,
        )
        _, _, _, _, physio, ev = analyzer.update(
            timestamp=t,
            geom=geom,
            emotion_probs_8=_neutral_probs(),
            valence=-0.15 if is_furrow else 0.0,
            arousal=0.1,
        )
        if ev is not None and ev.event_type == "brow_furrow":
            spotted = ev
        t += 0.05

    assert spotted is not None
    assert 120 <= spotted.duration_ms <= 700
    assert physio.micro_events_per_min >= 1


def test_onnx_backend_empty_frame_zero_false_positive() -> None:
    cfg = RuntimeConfig(backend="onnx", model_dir="models", det_input_size=640, det_interval=1)
    backend = create_inference_backend(cfg)
    assert isinstance(backend, OnnxInferenceBackend)
    try:
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        res = backend.infer(blank)
        assert res.face_detected is False
        assert res.face_box is None
        assert res.micro_expression_tag == "等待人脸入镜"
    finally:
        backend.close()


def test_recalibrate_api_endpoint() -> None:
    cfg = load_config()
    cfg.capture.source_type = "mock"
    cfg.runtime.backend = "mock"
    pipeline = AnalysisPipeline(cfg)
    app = create_app(cfg, pipeline=pipeline)

    pipeline.start()
    try:
        with TestClient(app) as client:
            resp = client.post("/api/recalibrate")
            assert resp.status_code == 200
            assert resp.json()["status"] == "calibrating"

            state = client.get("/api/state").json()
            assert "physio" in state
            assert "recent_micro_events" in state
            assert "calibrated" in state
    finally:
        pipeline.stop()
