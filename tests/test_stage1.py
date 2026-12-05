"""阶段 1（V1）核心模块单元测试与接口冒烟测试（Mac 无板卡可离线运行）。"""

from __future__ import annotations

import logging
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path

from fastapi.testclient import TestClient

from src.capture.factory import create_frame_source
from src.common.config import CaptureConfig, LoggingConfig, load_config
from src.common.logger import MAX_ALLOWED_BACKUPS, MAX_ALLOWED_LOG_BYTES, setup_logging
from src.common.models import ExpressionResult, FaceBox
from src.pipeline.engine import AnalysisPipeline
from src.web.server import create_app
from src.wellness.engine import WellnessEngine
from src.wellness.rules import evaluate_offline_advice


def test_load_config_and_local_override(tmp_path: Path) -> None:
    base_yaml = tmp_path / "default.yaml"
    local_yaml = tmp_path / "local.yaml"
    base_yaml.write_text("web:\n  port: 8000\ncapture:\n  fps: 30\n", encoding="utf-8")
    local_yaml.write_text("web:\n  port: 9001\n", encoding="utf-8")

    cfg = load_config(config_path=base_yaml, local_override_path=local_yaml)
    assert cfg.web.port == 9001
    assert cfg.capture.fps == 30


def test_logger_enforces_sd_card_rotation_limits(tmp_path: Path) -> None:
    cfg = LoggingConfig(
        level="INFO",
        dir=str(tmp_path),
        max_bytes=50 * 1024 * 1024,  # 故意超限
        backup_count=20,
    )
    setup_logging(cfg)
    root = logging.getLogger()
    rot_handlers = [h for h in root.handlers if isinstance(h, RotatingFileHandler)]
    assert len(rot_handlers) == 1
    assert rot_handlers[0].maxBytes <= MAX_ALLOWED_LOG_BYTES
    assert rot_handlers[0].backupCount <= MAX_ALLOWED_BACKUPS


def test_offline_wellness_rules_cover_key_states() -> None:
    fatigue_card = evaluate_offline_advice(
        wellness_score=48,
        stress_score=30,
        fatigue_score=76,
        dominant_emotion="fatigued",
        micro_expression_tag="眼睑轻垂",
    )
    assert fatigue_card.level == "warning"
    assert "护眼" in fatigue_card.title

    stress_card = evaluate_offline_advice(
        wellness_score=55,
        stress_score=72,
        fatigue_score=35,
        dominant_emotion="anxious",
        micro_expression_tag="微抿嘴唇",
    )
    assert stress_card.level == "warning"
    assert len(stress_card.actions) >= 3

    calm_card = evaluate_offline_advice(
        wellness_score=88,
        stress_score=14,
        fatigue_score=16,
        dominant_emotion="calm",
        micro_expression_tag="眉眼舒展",
    )
    assert calm_card.level == "good"


def test_wellness_engine_scoring_and_report() -> None:
    engine = WellnessEngine(window_seconds=30)
    now = time.time()
    for i in range(5):
        engine.update(
            ExpressionResult(
                timestamp=now + i * 0.5,
                face_detected=True,
                face_box=FaceBox(100, 100, 120, 150, 0.98),
                dominant_emotion="tense",
                emotion_scores={
                    "calm": 0.1,
                    "happy": 0.05,
                    "tense": 0.65,
                    "fatigued": 0.1,
                    "anxious": 0.08,
                    "surprised": 0.02,
                },
                micro_expression_tag="高频轻皱眉",
                fatigue_score=42.0,
                inference_ms=3.5,
                backend_name="mock",
            )
        )

    snap = engine.build_snapshot(
        fps=18.0,
        source_name="mock",
        backend_name="mock",
        scenario="tense",
    )
    assert snap.dominant_emotion == "tense"
    assert snap.stress_score >= 50
    assert snap.sample_count == 5

    report = engine.generate_report()
    assert report.mode == "offline_rules"
    assert report.sample_count == 5
    assert len(report.recommendations) >= 3


def test_pipeline_and_web_api_end_to_end() -> None:
    cfg = load_config()
    cfg.capture.source_type = "mock"
    cfg.runtime.backend = "mock"
    pipeline = AnalysisPipeline(cfg)
    app = create_app(cfg, pipeline=pipeline)

    pipeline.start()
    try:
        # 等待至少产出 1 帧 JPEG 与样本
        deadline = time.time() + 3.0
        while time.time() < deadline and pipeline.get_latest_jpeg() is None:
            time.sleep(0.05)
        assert pipeline.get_latest_jpeg() is not None

        with TestClient(app) as client:
            home = client.get("/")
            assert home.status_code == 200
            assert "微表情里的健康密码" in home.text

            health = client.get("/api/health")
            assert health.status_code == 200
            assert health.json()["status"] == "ok"

            state = client.get("/api/state")
            assert state.status_code == 200
            body = state.json()
            assert 0 <= body["wellness_score"] <= 100
            assert body["advice"]["actions"]

            switch_ok = client.post("/api/demo/scenario", json={"scenario": "fatigued"})
            assert switch_ok.status_code == 200
            assert switch_ok.json()["scenario"] == "fatigued"

            switch_bad = client.post("/api/demo/scenario", json={"scenario": "unknown_mode"})
            assert switch_bad.status_code == 400

            rep = client.post("/api/report")
            assert rep.status_code == 200
            assert rep.json()["mode"] == "offline_rules"
    finally:
        pipeline.stop()
        assert not pipeline.is_running


def test_mipi_source_gracefully_falls_back_on_mac() -> None:
    # Mac 环境没有 hobot_vio，请求 mipi 源时应优雅回退到模拟演示源而不崩溃
    src = create_frame_source(CaptureConfig(source_type="mipi", device_id=-1))
    try:
        ok, frame = src.read()
        assert ok is True
        assert frame is not None
        assert "Mock" in src.source_name
    finally:
        src.close()
