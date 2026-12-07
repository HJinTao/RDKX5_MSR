"""板端本地 Web 服务：提供实时视频流、健康状态接口、输入源切换、语音控制与离线可视化看板。"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.common.config import AppConfig
from src.pipeline.engine import AnalysisPipeline
from src.wellness.rules import OFFLINE_VOICE_PRESETS
from src.wellness.tts import DEFAULT_TTS_CLIPS_DIR

logger = logging.getLogger(__name__)
STATIC_DIR = Path(__file__).resolve().parent / "static"
DIST_DIR = STATIC_DIR / "dist"


class ScenarioRequest(BaseModel):
    """演示场景切换请求体。"""

    scenario: str


class SourceSwitchRequest(BaseModel):
    """视频输入源切换请求体（camera | video | mock）。"""

    mode: str
    video_name: str | None = None


class TtsToggleRequest(BaseModel):
    """语音陪伴开关请求体。"""

    enabled: bool


class TtsSpeakRequest(BaseModel):
    """手动立即语音播报请求体。"""

    text: str | None = None


def create_app(cfg: AppConfig, pipeline: AnalysisPipeline | None = None) -> FastAPI:
    """创建并装配 FastAPI 看板应用。"""
    owned_pipeline = pipeline is None
    active_pipeline = pipeline or AnalysisPipeline(cfg)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncGenerator[None, None]:
        if owned_pipeline and not active_pipeline.is_running:
            active_pipeline.start()
        try:
            yield
        finally:
            if owned_pipeline:
                active_pipeline.stop()

    app = FastAPI(title=cfg.name, version="0.3.0", lifespan=lifespan)
    if (DIST_DIR / "assets").is_dir():
        app.mount("/assets", StaticFiles(directory=str(DIST_DIR / "assets")), name="assets")
    if (DIST_DIR / "fonts").is_dir():
        app.mount("/fonts", StaticFiles(directory=str(DIST_DIR / "fonts")), name="fonts")
    app.state.pipeline = active_pipeline
    app.state.config = cfg

    @app.get("/", include_in_schema=False)
    async def index() -> Response:
        modern_index = DIST_DIR / "index.html"
        if modern_index.is_file():
            return FileResponse(modern_index)
        return HTMLResponse(
            "<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'/>"
            "<title>微表情里的健康密码</title></head><body style='font-family:sans-serif;padding:40px;'>"
            "<h1>微表情里的健康密码</h1>"
            "<p>前端静态资源尚未打包，请在 Mac 仓库根目录执行 <code>cd frontend &amp;&amp; npm run build</code> 后刷新页面。</p>"
            "</body></html>"
        )

    @app.get("/api/health")
    async def api_health() -> dict[str, Any]:
        snap = active_pipeline.get_snapshot()
        return {
            "status": "ok",
            "app_name": cfg.name,
            "version": "0.3.0",
            "running": active_pipeline.is_running,
            "input_mode": snap.input_mode,
            "source": snap.source_name,
            "backend": snap.backend_name,
            "tts_enabled": snap.tts_enabled,
            "llm_enabled": cfg.wellness.llm_enabled,
            "privacy_mode": snap.privacy_mode,
        }

    @app.get("/api/state")
    async def api_state() -> dict[str, Any]:
        return active_pipeline.get_snapshot().to_dict()

    @app.post("/api/report")
    async def api_report() -> dict[str, Any]:
        report = await asyncio.to_thread(active_pipeline.generate_report)
        return report.to_dict()

    @app.post("/api/source")
    async def api_switch_source(payload: SourceSwitchRequest) -> dict[str, Any]:
        try:
            return await asyncio.to_thread(
                active_pipeline.switch_input_mode,
                payload.mode,
                payload.video_name,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"切换输入源失败: {exc}") from exc

    @app.post("/api/demo/scenario")
    async def api_demo_scenario(payload: ScenarioRequest) -> dict[str, str]:
        try:
            current = active_pipeline.set_demo_scenario(payload.scenario)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"scenario": current}

    @app.post("/api/tts")
    async def api_tts_toggle(payload: TtsToggleRequest) -> dict[str, Any]:
        return active_pipeline.set_tts_enabled(payload.enabled)

    @app.post("/api/tts/speak")
    async def api_tts_speak(payload: TtsSpeakRequest | None = None) -> dict[str, Any]:
        custom_text = payload.text if payload is not None else None
        return active_pipeline.speak_advice_now(custom_text)

    @app.get("/api/tts/audio/{voice_key}")
    async def api_tts_audio(voice_key: str) -> Response:
        clean_key = voice_key.strip().removesuffix(".wav")
        if clean_key not in OFFLINE_VOICE_PRESETS:
            raise HTTPException(status_code=404, detail="未找到对应的离线语音片段")
        clips_dir = getattr(active_pipeline, "tts_clips_dir", DEFAULT_TTS_CLIPS_DIR)
        wav_path = Path(clips_dir) / f"{clean_key}.wav"
        if not wav_path.is_file():
            raise HTTPException(status_code=404, detail="本地尚未生成该语音音频文件")
        return FileResponse(
            wav_path,
            media_type="audio/wav",
            headers={"Cache-Control": "public, max-age=3600"},
        )

    @app.post("/api/recalibrate")
    async def api_recalibrate() -> dict[str, str]:
        active_pipeline.recalibrate_baseline()
        return {
            "status": "calibrating",
            "message": "已重置个人静息基线，请自然放松直视镜头约 3 秒。",
        }

    @app.get("/api/video")
    async def api_video() -> StreamingResponse:
        async def frame_stream() -> AsyncGenerator[bytes, None]:
            last_seq = -1
            try:
                while True:
                    seq, jpeg = active_pipeline.get_latest_jpeg_with_seq()
                    if jpeg is not None and seq != last_seq:
                        last_seq = seq
                        yield (
                            b"--frame\r\n"
                            b"Content-Type: image/jpeg\r\n"
                            b"Cache-Control: no-cache\r\n\r\n" + jpeg + b"\r\n"
                        )
                    await asyncio.sleep(0.035)
            except asyncio.CancelledError:
                return

        return StreamingResponse(
            frame_stream(),
            media_type="multipart/x-mixed-replace; boundary=frame",
        )

    @app.websocket("/ws/state")
    async def ws_state(websocket: WebSocket) -> None:
        await websocket.accept()
        try:
            while True:
                await websocket.send_json(active_pipeline.get_snapshot().to_dict())
                await asyncio.sleep(0.5)
        except WebSocketDisconnect:
            return
        except Exception as exc:
            logger.debug("WebSocket 连接关闭: %s", exc)

    return app
