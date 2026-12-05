"""阶段 3（V3）离线语音防打扰、脱敏大模型润色回退与输入源热切换单元测试。"""

from __future__ import annotations

import json
import time
import urllib.error
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi.testclient import TestClient

from src.common.config import WellnessConfig, load_config
from src.common.models import ExpressionResult, FaceBox, PhysioMetrics
from src.pipeline.engine import AnalysisPipeline
from src.web.server import create_app
from src.wellness.engine import WellnessEngine
from src.wellness.llm_client import build_chat_completions_url
from src.wellness.rules import evaluate_offline_advice
from src.wellness.tts import VoiceCompanion


def _write_dummy_mp4(path: Path, frames: int = 12) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 15.0, (320, 240))
    assert writer.isOpened()
    try:
        for i in range(frames):
            img = np.full((240, 320, 3), fill_value=(40 + i * 5) % 255, dtype=np.uint8)
            writer.write(img)
    finally:
        writer.release()


def test_tts_debounce_cooldown_escalation_and_worker() -> None:
    spoken: list[str] = []
    companion = VoiceCompanion(
        enabled=True,
        cooldown_seconds=60,
        speaker_fn=lambda txt: spoken.append(txt),
    )
    companion.start()
    try:
        calm_card = evaluate_offline_advice(
            wellness_score=88,
            stress_score=15,
            fatigue_score=15,
            dominant_emotion="calm",
            micro_expression_tag="眉眼舒展",
        )
        notice_card = evaluate_offline_advice(
            wellness_score=68,
            stress_score=50,
            fatigue_score=25,
            dominant_emotion="tense",
            micro_expression_tag="高频轻皱眉",
        )
        warn_card = evaluate_offline_advice(
            wellness_score=45,
            stress_score=35,
            fatigue_score=78,
            dominant_emotion="fatigued",
            micro_expression_tag="眼睑轻垂",
        )

        # 1. 平和状态绝不主动播报打扰
        assert (
            companion.observe(face_detected=True, sample_count=20, advice=calm_card, now_ts=100.0)
            is False
        )

        # 2. 刚进入轻度紧张未满 3 秒防抖，不触发
        assert (
            companion.observe(face_detected=True, sample_count=20, advice=notice_card, now_ts=110.0)
            is False
        )
        assert (
            companion.observe(face_detected=True, sample_count=20, advice=notice_card, now_ts=112.0)
            is False
        )

        def _wait_spoken_count(expected: int) -> None:
            deadline = time.time() + 1.5
            while time.time() < deadline and len(spoken) < expected:
                time.sleep(0.01)
            assert len(spoken) == expected

        # 3. 持续满 3.5 秒，首次触发自动语音提醒
        assert (
            companion.observe(face_detected=True, sample_count=20, advice=notice_card, now_ts=113.5)
            is True
        )
        _wait_spoken_count(1)
        assert "皱眉" in spoken[0]

        # 4. 冷却期内（仅过 10 秒）重复状态不刷屏播报
        assert (
            companion.observe(face_detected=True, sample_count=20, advice=notice_card, now_ts=123.5)
            is False
        )

        # 5. 状态升级为重度疲劳预警，且已过半程冷却（>=30s）+ 3s 防抖，允许升级提醒
        assert (
            companion.observe(face_detected=True, sample_count=20, advice=warn_card, now_ts=145.0)
            is False
        )
        assert (
            companion.observe(face_detected=True, sample_count=20, advice=warn_card, now_ts=148.5)
            is True
        )
        _wait_spoken_count(2)
        assert "疲惫" in spoken[1]

        # 6. 手动播报不受冷却限制
        ev_id = companion.speak_now("手动测试播报", now_ts=150.0)
        assert ev_id == 3
        _wait_spoken_count(3)
        assert spoken[-1] == "手动测试播报"
    finally:
        companion.stop()


def test_llm_url_normalization_and_secret_redaction() -> None:
    assert (
        build_chat_completions_url("https://api.deepseek.com")
        == "https://api.deepseek.com/v1/chat/completions"
    )
    assert (
        build_chat_completions_url("https://dashscope.aliyuncs.com/compatible-mode/v1/")
        == "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
    )
    assert (
        build_chat_completions_url("https://ark.cn-beijing.volces.com/api/v3")
        == "https://ark.cn-beijing.volces.com/api/v3/chat/completions"
    )

    cfg = WellnessConfig(llm_enabled=True, llm_api_key="sk-top-secret-value")
    assert "sk-top-secret-value" not in repr(cfg)


def test_llm_report_polishing_strictly_sanitized_and_offline_fallback() -> None:
    engine = WellnessEngine(window_seconds=60)
    now = time.time()
    for i in range(6):
        engine.update(
            ExpressionResult(
                timestamp=now + i * 0.4,
                face_detected=True,
                face_box=FaceBox(120, 80, 180, 220, 0.99),
                dominant_emotion="fatigued",
                emotion_scores={
                    "calm": 0.1,
                    "happy": 0.05,
                    "tense": 0.1,
                    "fatigued": 0.65,
                    "anxious": 0.05,
                    "surprised": 0.05,
                },
                micro_expression_tag="眼睑轻垂 · 眨眼放缓",
                fatigue_score=74.0,
                inference_ms=15.2,
                backend_name="bpu",
                landmarks=[(float(k), float(k)) for k in range(106)],
                physio=PhysioMetrics(
                    ear=0.19,
                    perclos=0.32,
                    blink_rate=9.0,
                    yawn_count=1,
                    brow_tension=0.25,
                    micro_events_per_min=3,
                    calibrated=True,
                    calibration_progress=1.0,
                ),
            )
        )

    captured: dict[str, Any] = {}

    def fake_ok_transport(
        url: str,
        headers: dict[str, str],
        body: dict[str, Any],
        timeout_sec: float,
    ) -> dict[str, Any]:
        captured["url"] = url
        captured["headers"] = headers
        captured["body"] = body
        captured["timeout"] = timeout_sec
        return {
            "choices": [
                {
                    "message": {
                        "content": (
                            "```json\n"
                            + json.dumps(
                                {
                                    "headline": "用眼偏久，请闭目养神片刻",
                                    "summary": "统计显示闭眼占比升高且伴有哈欠信号，建议暂离屏幕温水润燥、养肝明目。",
                                    "recommendations": [
                                        "闭目静息 2 分钟，放松眼轮匝肌。",
                                        "远眺窗外绿植 20 秒。",
                                        "轻揉风池穴与太阳穴舒缓颈部。",
                                    ],
                                },
                                ensure_ascii=False,
                            )
                            + "\n```"
                        )
                    }
                }
            ]
        }

    llm_cfg = WellnessConfig(
        llm_enabled=True,
        llm_timeout_seconds=8,
        llm_api_base="https://api.deepseek.com/v1",
        llm_api_key="sk-test-dummy",
        llm_model="deepseek-chat",
    )
    polished = engine.generate_report(wellness_cfg=llm_cfg, llm_transport=fake_ok_transport)
    assert polished.mode == "llm_enhanced"
    assert "大模型润色" in polished.mode_label
    assert polished.headline == "用眼偏久，请闭目养神片刻"
    assert len(polished.recommendations) == 3

    # 隐私红线断言：发送给云端的 JSON 绝不含图像、关键点坐标或人脸框像素
    serialized_payload = json.dumps(captured["body"], ensure_ascii=False)
    assert captured["timeout"] <= 8.0
    for forbidden_key in ("landmarks", "face_box", "jpeg", "base64", "image"):
        assert forbidden_key not in serialized_payload

    # 断网/超时回退断言：抛错时立即无感回退本地离线规则库，绝不崩溃
    def fake_timeout_transport(
        _url: str,
        _headers: dict[str, str],
        _body: dict[str, Any],
        _timeout_sec: float,
    ) -> dict[str, Any]:
        raise urllib.error.URLError("network unreachable")

    fallback = engine.generate_report(wellness_cfg=llm_cfg, llm_transport=fake_timeout_transport)
    assert fallback.mode == "offline_fallback"
    assert "自动回退" in fallback.mode_label
    assert len(fallback.recommendations) >= 3


def test_hot_switch_input_source_and_stage3_endpoints(tmp_path: Path) -> None:
    cfg = load_config()
    cfg.capture.source_type = "mock"
    cfg.runtime.backend = "mock"
    demo_dir = tmp_path / "demo_videos"
    cfg.capture.demo_video_dir = str(demo_dir)

    voice = VoiceCompanion(enabled=False, cooldown_seconds=60, speaker_fn=lambda _t: None)
    pipeline = AnalysisPipeline(cfg, voice_companion=voice)
    app = create_app(cfg, pipeline=pipeline)

    pipeline.start()
    try:
        with TestClient(app) as client:
            # 1. 目录为空时切演示视频返回友好 400 提示，且不中断现有模拟流
            empty_res = client.post("/api/source", json={"mode": "video"})
            assert empty_res.status_code == 400
            assert "demo_video" in empty_res.json()["detail"]

            # 2. 放入本地测试 MP4 后可热切换到演示视频并正常出帧
            _write_dummy_mp4(demo_dir / "01_test_clip.mp4")
            vid_res = client.post(
                "/api/source",
                json={"mode": "video", "video_name": "01_test_clip.mp4"},
            )
            assert vid_res.status_code == 200
            body = vid_res.json()
            assert body["input_mode"] == "video"
            assert body["active_video"] == "01_test_clip.mp4"
            assert "01_test_clip.mp4" in body["available_videos"]

            # 拦截非法路径穿越
            bad_path = client.post(
                "/api/source",
                json={"mode": "video", "video_name": "../outside.mp4"},
            )
            assert bad_path.status_code == 400

            # 3. 切回模拟场景模式
            mock_res = client.post("/api/source", json={"mode": "mock"})
            assert mock_res.status_code == 200
            assert mock_res.json()["input_mode"] == "mock"

            # 4. 语音陪伴开关与手动播报接口验证
            tts_on = client.post("/api/tts", json={"enabled": True})
            assert tts_on.status_code == 200
            assert tts_on.json()["tts_enabled"] is True

            speak_res = client.post("/api/tts/speak", json={"text": "请放松肩颈深呼吸"})
            assert speak_res.status_code == 200
            assert speak_res.json()["voice_event_id"] >= 1

            state = client.get("/api/state").json()
            assert state["tts_enabled"] is True
            assert state["voice_event_id"] >= 1
            assert state["input_mode"] == "mock"
    finally:
        pipeline.stop()
