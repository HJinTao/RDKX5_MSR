"""V3.5 答辩现场精修专项测试：PnP 姿态修复、相对基线视距坐姿、秒级动作响应、换人重校准与自然离线语音路由。"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from src.capture.mipi_source import MipiFrameSource
from src.common.config import RuntimeConfig, load_config
from src.common.models import ExpressionResult, FaceBox
from src.pipeline.engine import AnalysisPipeline
from src.pipeline.face_geometry import (
    DetectedFace,
    GeometricFeatures,
    estimate_head_pose,
)
from src.pipeline.temporal_micro import TemporalMicroAnalyzer
from src.runtime.cascade_backend import CascadeExpressionBackend
from src.web.server import create_app
from src.wellness.engine import WellnessEngine
from src.wellness.rules import OFFLINE_VOICE_PRESETS, evaluate_offline_advice
from src.wellness.tts import VoiceCompanion


def _neutral_probs() -> np.ndarray:
    return np.array([0.02, 0.01, 0.01, 0.01, 0.12, 0.78, 0.03, 0.02], dtype=np.float32)


def _geom(**overrides: float) -> GeometricFeatures:
    data = {
        "ear": 0.27,
        "mar": 0.08,
        "brow_inner_dist": 0.39,
        "brow_eye_height": 0.23,
        "lip_thickness": 0.29,
        "mouth_corner_lift": 0.0,
        "head_pitch": 0.0,
        "head_yaw": 0.0,
        "head_roll": 0.0,
        "iod": 60.0,
    }
    data.update(overrides)
    return GeometricFeatures(**data)


def test_pnp_head_pose_sign_and_level_roll_stability() -> None:
    pts_neutral = np.zeros((106, 2), dtype=np.float32)
    # [鼻尖=86, 下巴=0, 左眼外角=35, 右眼外角=93, 左嘴角=52, 右嘴角=61]
    for idx, xy in {
        86: (320.0, 240.0),
        0: (320.0, 330.0),
        35: (265.0, 195.0),
        93: (375.0, 195.0),
        52: (285.0, 285.0),
        61: (355.0, 285.0),
    }.items():
        pts_neutral[idx] = xy

    pitch_0, yaw_0, roll_0 = estimate_head_pose(pts_neutral, 640, 480)
    assert abs(yaw_0) < 3.0
    assert abs(roll_0) < 2.0

    # 模拟明显低头（鼻尖与嘴部相对眼睛下移，下巴透视缩短）：pitch 显著变负且 roll 不翻转
    pts_down = pts_neutral.copy()
    for idx, xy in {
        86: (320.0, 265.0),
        0: (320.0, 332.0),
        35: (265.0, 202.0),
        93: (375.0, 202.0),
        52: (285.0, 298.0),
        61: (355.0, 298.0),
    }.items():
        pts_down[idx] = xy

    pitch_down, _yaw_d, roll_down = estimate_head_pose(pts_down, 640, 480)
    assert pitch_down < pitch_0 - 10.0
    assert abs(roll_down) < 3.0


def test_relative_posture_too_close_and_sustained_head_nod() -> None:
    analyzer = TemporalMicroAnalyzer(calibration_frames=10, ema_alpha=0.45)
    t = 5000.0

    # 模拟桌面上仰摄像头（自然平视时静态 pitch 已偏 -8°），验证相对基线不会误报低头
    for _ in range(12):
        _, _, _, _, physio, _ = analyzer.update(
            timestamp=t,
            geom=_geom(iod=60.0, head_pitch=-8.0, head_roll=2.0),
            emotion_probs_8=_neutral_probs(),
            valence=0.0,
            arousal=0.0,
        )
        t += 0.1
    assert physio.calibrated is True
    assert physio.posture_status == "端正自然"

    # 1. 身体前倾凑近屏幕（眼距从 60 放大到 86，持续 1.3s）-> 检出凑屏过近
    close_ev = None
    for _ in range(14):
        _, _, _, tag, physio, ev = analyzer.update(
            timestamp=t,
            geom=_geom(iod=86.0, head_pitch=-8.0, head_roll=2.0),
            emotion_probs_8=_neutral_probs(),
            valence=0.0,
            arousal=0.0,
        )
        if ev is not None and ev.event_type == "too_close":
            close_ev = ev
        t += 0.1
    assert close_ev is not None
    assert physio.posture_status == "凑屏过近"
    assert "过近" in tag

    card = evaluate_offline_advice(
        wellness_score=78,
        stress_score=28,
        fatigue_score=26,
        dominant_emotion="calm",
        micro_expression_tag=tag,
        posture_status=physio.posture_status,
    )
    assert card.badge == "护眼坐姿"
    assert card.voice_key == "posture_notice"

    # 2. 退回正常距离但持续低头（从基线 -8° 低到 -23°，相对变化 -15° 持续 1.6s）-> 检出持续低头
    nod_ev = None
    for _ in range(17):
        _, _, _, _, physio, ev = analyzer.update(
            timestamp=t,
            geom=_geom(iod=60.0, head_pitch=-23.0, head_roll=2.0),
            emotion_probs_8=_neutral_probs(),
            valence=0.0,
            arousal=-0.1,
        )
        if ev is not None and ev.event_type == "bad_posture":
            nod_ev = ev
        t += 0.1
    assert nod_ev is not None
    assert physio.posture_status == "持续低头"


def test_fast_action_response_and_standby_cleanup_on_walk_away() -> None:
    engine = WellnessEngine(window_seconds=20)
    base_ts = time.time() - 35.0

    # 先输入 30 秒平和放松样本（模拟答辩开场静坐讲解）
    for i in range(60):
        engine.update(
            ExpressionResult(
                timestamp=base_ts + i * 0.5,
                face_detected=True,
                face_box=FaceBox(200, 120, 180, 220, 0.98),
                dominant_emotion="calm",
                emotion_scores={
                    "calm": 0.78,
                    "happy": 0.10,
                    "tense": 0.04,
                    "fatigued": 0.04,
                    "anxious": 0.02,
                    "surprised": 0.02,
                },
                micro_expression_tag="眉眼舒展",
                fatigue_score=16.0,
                inference_ms=15.0,
                backend_name="bpu",
            )
        )

    # 随后现场演示 3 秒打哈欠疲惫动作：右侧健康卡应立即跟上，绝不卡在平和放松
    action_start = time.time() - 3.0
    for j in range(15):
        engine.update(
            ExpressionResult(
                timestamp=action_start + j * 0.2,
                face_detected=True,
                face_box=FaceBox(200, 120, 180, 220, 0.98),
                dominant_emotion="fatigued",
                emotion_scores={
                    "calm": 0.08,
                    "happy": 0.02,
                    "tense": 0.06,
                    "fatigued": 0.76,
                    "anxious": 0.06,
                    "surprised": 0.02,
                },
                micro_expression_tag="张口打哈欠",
                fatigue_score=82.0,
                inference_ms=15.2,
                backend_name="bpu",
            )
        )

    snap_active = engine.build_snapshot(
        fps=25.0,
        source_name="mipi",
        backend_name="bpu",
        scenario="auto",
    )
    assert snap_active.dominant_emotion == "fatigued"
    assert snap_active.advice.level == "warning"
    assert snap_active.advice.badge == "疲劳预警"

    # 模拟人员起身离开画面满 3.5 秒 -> 右侧卡片立即回到清爽待机态，不再挂着红色预警
    future_now = time.time() + 4.0
    engine.update(
        ExpressionResult(
            timestamp=future_now,
            face_detected=False,
            face_box=None,
            dominant_emotion="calm",
            emotion_scores={
                "calm": 1.0,
                "happy": 0.0,
                "tense": 0.0,
                "fatigued": 0.0,
                "anxious": 0.0,
                "surprised": 0.0,
            },
            micro_expression_tag="等待人脸入镜",
            fatigue_score=15.0,
            inference_ms=6.5,
            backend_name="bpu",
        )
    )
    with patch("src.wellness.engine.time.time", return_value=future_now):
        snap_standby = engine.build_snapshot(
            fps=25.0,
            source_name="mipi",
            backend_name="bpu",
            scenario="auto",
        )
    assert snap_standby.face_detected is False
    assert snap_standby.advice.badge == "等待入镜"

    # 超过整个窗口时长后，样本彻底清零（修复旧版保留最后 1 帧永不过期 Bug）
    far_future = time.time() + 30.0
    with patch("src.wellness.engine.time.time", return_value=far_future):
        snap_expired = engine.build_snapshot(
            fps=25.0,
            source_name="mipi",
            backend_name="bpu",
            scenario="auto",
        )
    assert snap_expired.sample_count == 0


class _StubCascadeBackend(CascadeExpressionBackend):
    """用于验证级联基类换人自动重校准的轻量桩实现。"""

    def __init__(self, cfg: RuntimeConfig) -> None:
        super().__init__(cfg)
        self.face_present = True

    @property
    def backend_name(self) -> str:
        return "stub-cascade"

    def load(self) -> None:
        return None

    def close(self) -> None:
        return None

    def _detect_primary_face(self, frame: np.ndarray) -> DetectedFace | None:
        if not self.face_present:
            return None
        kps = np.array(
            [[280.0, 200.0], [360.0, 200.0], [320.0, 240.0], [290.0, 285.0], [350.0, 285.0]],
            dtype=np.float32,
        )
        return DetectedFace(230.0, 130.0, 410.0, 350.0, confidence=0.98, kps=kps)

    def _run_detector(self, letterbox_bgr: np.ndarray) -> list[np.ndarray]:
        return []

    def _run_landmark(self, crop_bgr_192: np.ndarray) -> np.ndarray:
        pts = np.zeros((106, 2), dtype=np.float32)
        pts[:, 0] = np.linspace(-0.4, 0.4, 106)
        pts[:, 1] = np.linspace(-0.4, 0.4, 106)
        # 构造合理的 6 个 PnP 锚点与睁眼坐标，使校准条件通过
        pts[86] = (0.0, 0.0)
        pts[0] = (0.0, 0.55)
        pts[35] = (-0.35, -0.25)
        pts[93] = (0.35, -0.25)
        pts[52] = (-0.22, 0.28)
        pts[61] = (0.22, 0.28)
        # 左右眼上下睑拉开，保证 EAR >= 0.14
        pts[39] = (-0.15, -0.25)
        pts[41] = (-0.28, -0.32)
        pts[42] = (-0.21, -0.32)
        pts[36] = (-0.28, -0.18)
        pts[37] = (-0.21, -0.18)
        pts[40] = (-0.25, -0.32)
        pts[33] = (-0.25, -0.18)
        pts[89] = (0.15, -0.25)
        pts[95] = (0.21, -0.32)
        pts[96] = (0.28, -0.32)
        pts[90] = (0.21, -0.18)
        pts[91] = (0.28, -0.18)
        pts[94] = (0.25, -0.32)
        pts[87] = (0.25, -0.18)
        return pts.reshape(-1)

    def _run_emotion(self, aligned_bgr_224: np.ndarray) -> np.ndarray:
        return np.array([0.0, 0.0, 0.0, 0.0, 0.5, 2.5, 0.0, 0.0, 0.1, 0.0], dtype=np.float32)


def test_auto_recalibration_when_user_leaves_and_next_person_enters() -> None:
    stub = _StubCascadeBackend(RuntimeConfig(calibration_frames=10, det_interval=2))
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    ts = 1000.0

    for i in range(12):
        with patch("src.runtime.cascade_backend.time.time", return_value=ts + i * 0.1):
            res = stub.infer(frame)
    assert res.physio is not None and res.physio.calibrated is True

    # 模拟演示者离开座位超过 3.5 秒 -> 自动重置个人基线
    stub.face_present = False
    with patch("src.runtime.cascade_backend.time.time", return_value=ts + 5.0):
        empty_res = stub.infer(frame)
    assert empty_res.face_detected is False
    assert empty_res.physio is not None and empty_res.physio.calibrated is False


def test_offline_tts_audio_route_and_anti_echo_metadata(tmp_path: Path) -> None:
    clips_dir = tmp_path / "tts_clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    dummy_wav = b"RIFF$\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x80>\x00\x00\x00}\x00\x00\x02\x00\x10\x00data\x00\x00\x00\x00"
    (clips_dir / "fatigue_warn.wav").write_bytes(dummy_wav)

    cfg = load_config()
    cfg.capture.source_type = "mock"
    cfg.runtime.backend = "mock"

    spoken: list[str] = []
    voice = VoiceCompanion(
        enabled=True,
        cooldown_seconds=60,
        speaker_fn=lambda txt: spoken.append(txt),
        clips_dir=clips_dir,
    )
    pipeline = AnalysisPipeline(cfg, voice_companion=voice)
    app = create_app(cfg, pipeline=pipeline)

    pipeline.start()
    try:
        with TestClient(app) as client:
            ok_audio = client.get("/api/tts/audio/fatigue_warn")
            assert ok_audio.status_code == 200
            assert ok_audio.headers["content-type"].startswith("audio/wav")
            assert ok_audio.content == dummy_wav

            bad_audio = client.get("/api/tts/audio/not_a_valid_key")
            assert bad_audio.status_code == 404

            res = client.post(
                "/api/tts/speak",
                json={"text": OFFLINE_VOICE_PRESETS["fatigue_warn"]},
            )
            assert res.status_code == 200
            body = res.json()
            assert body["voice_key"] == "fatigue_warn"
            assert body["voice_local_played"] is True
    finally:
        pipeline.stop()


def test_mipi_native_mode_and_auto_self_healing_recovery() -> None:
    """模拟 RDK X5 hobot_vio 一旦超时即永久返回 None、必须 close_cam+open_cam 才能恢复的真实特性。"""
    w, h = 640, 480
    nv12_bytes = bytes([128] * (w * h * 3 // 2))
    open_calls: list[tuple[int, ...]] = []
    close_count = 0
    inject_stall = threading.Event()

    class _FakeHobotCamera:
        def __init__(self, instance_id: int) -> None:
            self._id = instance_id
            self._broken = False

        def open_cam(self, *args: int) -> int:
            open_calls.append(args)
            return 0

        def get_img(self, _chn: int, _w: int, _h: int) -> bytes | None:
            # 仅让第 1 个实例在收到故障注入后永久卡死，验证必须 close + 新建实例才能恢复
            if self._id == 1 and inject_stall.is_set():
                self._broken = True
            if self._broken:
                return None
            return nv12_bytes

        def close_cam(self) -> None:
            nonlocal close_count
            close_count += 1

    class _FakeSrcampyModule:
        def __init__(self) -> None:
            self._seq = 0

        def Camera(self) -> _FakeHobotCamera:  # noqa: N802
            self._seq += 1
            return _FakeHobotCamera(self._seq)

    fake_mod = _FakeSrcampyModule()
    with patch("src.capture.mipi_source._import_srcampy", return_value=fake_mod):
        src = MipiFrameSource(
            video_index=-1,
            width=w,
            height=h,
            fps=30,
            reset_settle_seconds=0.01,
        )
        src.open()
        try:
            ok1, frame1 = src.read()
            assert ok1 is True
            assert frame1 is not None and frame1.shape == (h, w, 3)
            # 验证默认优先请求 1632x1232 黄金超采档（raw_height=1232, raw_width=1632）+ -1 原生扫描
            assert open_calls[0] == (0, -1, 30, 640, 480, 1232, 1632)

            # 注入排线闪断死锁：第 1 次失败返回 False，第 2 次连续失败立即在 read() 内自愈重连并出帧！
            inject_stall.set()
            ok_miss, _ = src.read()
            assert ok_miss is False

            ok_healed, frame_healed = src.read()
            assert ok_healed is True
            assert frame_healed is not None and frame_healed.shape == (h, w, 3)
            assert src.recover_count == 1
            assert close_count >= 1
        finally:
            src.close()
