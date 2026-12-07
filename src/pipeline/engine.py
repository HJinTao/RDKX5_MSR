"""实时分析编排管线：连接视频采集、推理后端、语音陪伴、画面叠加与健康密码引擎。"""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.capture.base import FrameSource
from src.capture.camera_source import OpenCVFrameSource
from src.capture.factory import create_frame_source
from src.capture.mock_source import MockFrameSource
from src.common.config import PROJECT_ROOT, AppConfig
from src.common.models import ExpressionResult, HealthReport, WellnessSnapshot
from src.pipeline.face_geometry import LEFT_BROW_5, LEFT_EYE_6, RIGHT_BROW_5, RIGHT_EYE_6
from src.runtime.base import InferenceBackend
from src.runtime.factory import create_inference_backend
from src.runtime.mock_backend import MockInferenceBackend
from src.wellness.engine import WellnessEngine
from src.wellness.tts import VoiceCompanion

logger = logging.getLogger(__name__)

SUPPORTED_VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv"}


class AnalysisPipeline:
    """后台采集与推理主循环，支持输入源安全热切换、离线语音陪伴与健康状态快照。"""

    def __init__(
        self,
        cfg: AppConfig,
        source: FrameSource | None = None,
        backend: InferenceBackend | None = None,
        voice_companion: VoiceCompanion | None = None,
    ) -> None:
        self._cfg = cfg
        self._primary_backend: InferenceBackend = backend or create_inference_backend(cfg.runtime)
        self._mock_backend: MockInferenceBackend = (
            self._primary_backend
            if isinstance(self._primary_backend, MockInferenceBackend)
            else MockInferenceBackend()
        )

        self._source: FrameSource = source or create_frame_source(
            cfg.capture,
            emotion_provider=self._mock_backend.active_emotion_key,
        )

        if isinstance(self._source, MockFrameSource):
            self._input_mode = "mock"
            self._active_backend: InferenceBackend = self._mock_backend
        elif cfg.capture.source_type.lower().strip() == "video":
            self._input_mode = "video"
            self._active_backend = self._primary_backend
        else:
            self._input_mode = "camera"
            self._active_backend = self._primary_backend

        self._active_video: str = (
            Path(cfg.capture.video_path).name
            if self._input_mode == "video" and cfg.capture.video_path
            else ""
        )

        self._wellness = WellnessEngine(window_seconds=cfg.wellness.window_seconds)
        self._tts = voice_companion or VoiceCompanion(
            enabled=cfg.wellness.tts_enabled,
            cooldown_seconds=cfg.wellness.tts_cooldown_seconds,
        )

        self._io_lock = threading.Lock()
        self._frame_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._latest_annotated: np.ndarray | None = None
        self._frame_seq: int = 0
        self._encoded_seq: int = -1
        self._latest_jpeg: bytes | None = None
        self._cached_videos: list[str] | None = None
        self._cached_videos_ts: float = 0.0
        self._fps: float = 0.0
        self._running = False

    @property
    def tts_clips_dir(self) -> Path:
        return self._tts._clips_dir

    def _resolve_demo_dir(self) -> Path:
        raw = Path(self._cfg.capture.demo_video_dir)
        return raw if raw.is_absolute() else (PROJECT_ROOT / raw)

    def list_demo_videos(self, *, force_refresh: bool = False) -> list[str]:
        """列出本地演示视频包目录下所有可用的视频文件名（带轻量缓存减少 SD 卡扫描）。"""
        now_mono = time.monotonic()
        if (
            not force_refresh
            and self._cached_videos is not None
            and (now_mono - self._cached_videos_ts) < 5.0
        ):
            return list(self._cached_videos)

        demo_dir = self._resolve_demo_dir()
        names: list[str] = []
        if demo_dir.is_dir():
            for item in sorted(demo_dir.iterdir()):
                if item.is_file() and item.suffix.lower() in SUPPORTED_VIDEO_EXTS:
                    names.append(item.name)

        if self._cfg.capture.video_path:
            configured = Path(self._cfg.capture.video_path)
            if configured.is_file() and configured.name not in names:
                names.insert(0, configured.name)

        self._cached_videos = names
        self._cached_videos_ts = now_mono
        return list(names)

    def _resolve_video_path(self, video_name: str | None) -> tuple[str, Path]:
        available = self.list_demo_videos(force_refresh=True)
        if not available:
            raise ValueError(
                "未发现演示视频文件，请先运行 ./scripts/demo_video.sh 录制或放入 data/demo_videos/ 目录。"
            )

        chosen = (video_name or "").strip() or (
            self._active_video if self._active_video in available else available[0]
        )
        if chosen not in available or "/" in chosen or "\\" in chosen or ".." in chosen:
            raise ValueError(f"指定的演示视频不存在: {chosen}")

        demo_candidate = self._resolve_demo_dir() / chosen
        if demo_candidate.is_file():
            return chosen, demo_candidate

        configured = Path(self._cfg.capture.video_path)
        if configured.is_file() and configured.name == chosen:
            return chosen, configured

        raise ValueError(f"无法读取演示视频文件: {chosen}")

    def start(self) -> None:
        """启动后台采集、推理与语音陪伴线程。"""
        if self._running:
            return
        with self._io_lock:
            self._source.open()
        self._tts.start()
        self._stop_event.clear()
        self._running = True
        self._thread = threading.Thread(
            target=self._run_loop,
            name="wellness-pipeline",
            daemon=True,
        )
        self._thread.start()
        logger.info(
            "分析管线已启动 | 模式=%s | 视频源=%s | 推理后端=%s",
            self._input_mode,
            self._source.source_name,
            self._active_backend.backend_name,
        )

    def stop(self) -> None:
        """优雅停止管线并释放摄像头、音频与推理后端句柄。"""
        if not self._running:
            self._tts.stop()
            return
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        self._running = False

        self._tts.stop()
        with self._io_lock:
            try:
                self._source.close()
            except Exception as exc:
                logger.warning("释放视频源时出现异常: %s", exc)
            try:
                self._primary_backend.close()
            except Exception as exc:
                logger.warning("释放主推理后端时出现异常: %s", exc)
            if self._mock_backend is not self._primary_backend:
                try:
                    self._mock_backend.close()
                except Exception as exc:
                    logger.warning("释放模拟推理后端时出现异常: %s", exc)
        logger.info("分析管线已安全关闭并释放硬件资源。")

    def switch_input_mode(self, mode: str, video_name: str | None = None) -> dict[str, Any]:
        """运行时安全切换输入源（camera: 实景镜头 | video: 演示视频 | mock: 模拟场景）。"""
        normalized = mode.strip().lower()
        if normalized not in {"camera", "video", "mock"}:
            raise ValueError(f"不支持的输入模式: {mode}")

        new_source: FrameSource
        new_backend: InferenceBackend
        chosen_video = ""

        if normalized == "mock":
            new_source = MockFrameSource(
                width=self._cfg.capture.width,
                height=self._cfg.capture.height,
                fps=self._cfg.capture.fps,
                emotion_provider=self._mock_backend.active_emotion_key,
            )
            new_backend = self._mock_backend
        elif normalized == "video":
            chosen_video, video_path = self._resolve_video_path(video_name)
            new_source = OpenCVFrameSource(
                source_type="video",
                video_path=str(video_path),
                width=self._cfg.capture.width,
                height=self._cfg.capture.height,
                fps=self._cfg.capture.fps,
            )
            new_backend = self._primary_backend
        else:
            cam_cfg = self._cfg.capture
            probe_type = (
                cam_cfg.source_type if cam_cfg.source_type in {"auto", "mipi", "usb"} else "auto"
            )
            from dataclasses import replace

            new_source = create_frame_source(
                replace(cam_cfg, source_type=probe_type),
                emotion_provider=self._mock_backend.active_emotion_key,
            )
            if isinstance(new_source, MockFrameSource):
                normalized = "mock"
                new_backend = self._mock_backend
            else:
                new_backend = self._primary_backend

        with self._io_lock:
            old_source = self._source
            if old_source is not new_source:
                try:
                    old_source.close()
                except Exception as exc:
                    logger.warning("关闭旧视频源异常: %s", exc)
            try:
                new_source.open()
            except Exception:
                # 若新源打开失败，尽力恢复模拟源保证管线不断流
                fallback = MockFrameSource(
                    width=self._cfg.capture.width,
                    height=self._cfg.capture.height,
                    fps=self._cfg.capture.fps,
                    emotion_provider=self._mock_backend.active_emotion_key,
                )
                fallback.open()
                self._source = fallback
                self._active_backend = self._mock_backend
                self._input_mode = "mock"
                self._active_video = ""
                raise

            self._source = new_source
            self._active_backend = new_backend
            self._input_mode = normalized
            self._active_video = chosen_video
            self._active_backend.reset_calibration()
            self._wellness.reset_window()

        logger.info(
            "已切换输入源 | 模式=%s | 视频源=%s | 推理后端=%s",
            self._input_mode,
            self._source.source_name,
            self._active_backend.backend_name,
        )
        return {
            "input_mode": self._input_mode,
            "source_name": self._source.source_name,
            "backend_name": self._active_backend.backend_name,
            "active_video": self._active_video,
            "available_videos": self.list_demo_videos(force_refresh=True),
        }

    def _run_loop(self) -> None:
        target_fps = max(5, min(self._cfg.capture.fps, 30))
        frame_interval = 1.0 / target_fps
        ema_fps = float(target_fps)
        last_tick = time.perf_counter()
        last_tts_check = 0.0

        while not self._stop_event.is_set():
            loop_start = time.perf_counter()
            with self._io_lock:
                ok, frame = self._source.read()
                looped = (
                    self._source.consume_looped()
                    if isinstance(self._source, OpenCVFrameSource)
                    else False
                )
                active_backend = self._active_backend
                input_mode = self._input_mode

            if not ok or frame is None:
                logger.warning("读取视频帧失败，正在快速重试...")
                self._stop_event.wait(0.05)
                continue

            if looped:
                active_backend.reset_calibration()
                self._wellness.reset_window()
                logger.debug("演示视频已循环回片头，自动重置基线与滑窗统计。")

            if input_mode == "camera" and self._cfg.capture.mirror_camera:
                frame = cv2.flip(frame, 1)

            result = active_backend.infer(frame)
            self._wellness.update(result)

            now = time.perf_counter()
            dt = max(now - last_tick, 1e-4)
            last_tick = now
            ema_fps = ema_fps * 0.85 + (1.0 / dt) * 0.15
            self._fps = ema_fps

            if now - last_tts_check >= 0.5:
                last_tts_check = now
                snap = self.get_snapshot()
                self._tts.observe(
                    face_detected=snap.face_detected,
                    sample_count=snap.sample_count,
                    advice=snap.advice,
                )

            annotated = self._draw_overlay(frame, result, ema_fps)
            with self._frame_lock:
                self._latest_annotated = annotated
                self._frame_seq += 1

            elapsed = time.perf_counter() - loop_start
            sleep_time = frame_interval - elapsed
            if sleep_time > 0:
                self._stop_event.wait(sleep_time)

    @staticmethod
    def _draw_overlay(frame: np.ndarray, result: ExpressionResult, fps: float) -> np.ndarray:
        """在预览画面上绘制克制精细的人脸角标框（高清遥测交由网页矢量层渲染）。"""
        canvas = frame.copy()
        if result.face_detected and result.face_box is not None:
            box = result.face_box
            x1, y1 = max(0, box.x), max(0, box.y)
            x2 = min(canvas.shape[1] - 1, box.x + box.w)
            y2 = min(canvas.shape[0] - 1, box.y + box.h)

            if result.dominant_emotion in {"fatigued", "anxious"}:
                color = (94, 114, 228)  # 暖朱砂 BGR
            elif result.dominant_emotion == "tense":
                color = (83, 168, 228)  # 暖琥珀 BGR
            else:
                color = (154, 199, 82)  # 青瓷翠 BGR

            corner = max(16, min(box.w, box.h) // 6)
            thickness = 2
            cv2.line(canvas, (x1, y1), (x1 + corner, y1), color, thickness, cv2.LINE_AA)
            cv2.line(canvas, (x1, y1), (x1, y1 + corner), color, thickness, cv2.LINE_AA)
            cv2.line(canvas, (x2, y1), (x2 - corner, y1), color, thickness, cv2.LINE_AA)
            cv2.line(canvas, (x2, y1), (x2, y1 + corner), color, thickness, cv2.LINE_AA)
            cv2.line(canvas, (x1, y2), (x1 + corner, y2), color, thickness, cv2.LINE_AA)
            cv2.line(canvas, (x1, y2), (x1, y2 - corner), color, thickness, cv2.LINE_AA)
            cv2.line(canvas, (x2, y2), (x2 - corner, y2), color, thickness, cv2.LINE_AA)
            cv2.line(canvas, (x2, y2), (x2, y2 - corner), color, thickness, cv2.LINE_AA)

            tag = f"LOCK {result.face_box.confidence:.2f} | {fps:4.1f} FPS"
            cv2.putText(
                canvas,
                tag,
                (x1, max(20, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.44,
                color,
                1,
                cv2.LINE_AA,
            )

            # 叠加克制的眉眼唇 106 关键点轮廓（真实推理模式）
            if result.landmarks and len(result.landmarks) >= 106:
                overlay = canvas.copy()
                lmk = result.landmarks

                def _poly(indices: tuple[int, ...], closed: bool = False) -> None:
                    pts = np.array(
                        [[int(round(lmk[i][0])), int(round(lmk[i][1]))] for i in indices],
                        dtype=np.int32,
                    )
                    cv2.polylines(overlay, [pts], closed, color, 1, cv2.LINE_AA)

                _poly(LEFT_BROW_5, closed=False)
                _poly(RIGHT_BROW_5, closed=False)
                _poly(LEFT_EYE_6, closed=True)
                _poly(RIGHT_EYE_6, closed=True)
                _poly((52, 64, 63, 71, 67, 68, 61, 58, 59, 53, 56, 55), closed=True)
                cv2.addWeighted(overlay, 0.55, canvas, 0.45, 0.0, dst=canvas)

        return canvas

    def get_latest_jpeg_with_seq(self) -> tuple[int, bytes | None]:
        """按需编码并获取最新帧序号与 JPEG 字节流（无客户端拉流时不消耗 JPEG 编码 CPU）。"""
        with self._frame_lock:
            if self._latest_annotated is None:
                return self._frame_seq, self._latest_jpeg
            if self._encoded_seq != self._frame_seq or self._latest_jpeg is None:
                encode_ok, buf = cv2.imencode(
                    ".jpg",
                    self._latest_annotated,
                    [int(cv2.IMWRITE_JPEG_QUALITY), 82],
                )
                if encode_ok:
                    self._latest_jpeg = buf.tobytes()
                    self._encoded_seq = self._frame_seq
            return self._frame_seq, self._latest_jpeg

    def get_latest_jpeg(self) -> bytes | None:
        """获取最新一帧编码后的 JPEG 字节流。"""
        return self.get_latest_jpeg_with_seq()[1]

    def get_snapshot(self) -> WellnessSnapshot:
        """获取最新实时健康状态快照。"""
        (
            tts_enabled,
            tts_backend,
            voice_event_id,
            voice_event_text,
            voice_key,
            voice_local_played,
        ) = self._tts.get_voice_state()
        return self._wellness.build_snapshot(
            fps=self._fps,
            source_name=self._source.source_name,
            backend_name=self._active_backend.backend_name,
            scenario=self._active_backend.get_scenario(),
            input_mode=self._input_mode,
            available_videos=self.list_demo_videos(),
            active_video=self._active_video,
            tts_enabled=tts_enabled,
            tts_backend=tts_backend,
            voice_event_id=voice_event_id,
            voice_event_text=voice_event_text,
            voice_key=voice_key,
            voice_local_played=voice_local_played,
        )

    def generate_report(self) -> HealthReport:
        """生成本次检测的健康小结报告（按配置使用本地离线规则或脱敏大模型润色）。"""
        return self._wellness.generate_report(wellness_cfg=self._cfg.wellness)

    def set_demo_scenario(self, scenario: str) -> str:
        """切换模拟演示场景（仅模拟后端有效，手动切具体场景时立即刷新状态卡）。"""
        self._active_backend.set_scenario(scenario)
        if scenario.strip().lower() != "auto":
            self._wellness.reset_short_term()
        logger.info("切换演示场景为: %s", scenario)
        return self._active_backend.get_scenario()

    def set_tts_enabled(self, enabled: bool) -> dict[str, Any]:
        """切换自动语音陪伴开关。"""
        state = self._tts.set_enabled(enabled)
        return {
            "tts_enabled": state,
            "tts_backend": self._tts.backend_name,
        }

    def speak_advice_now(self, custom_text: str | None = None) -> dict[str, Any]:
        """手动立即播报当前养生语音提醒。"""
        snap = self.get_snapshot()
        raw_custom = (custom_text or "").strip()
        text = raw_custom or snap.advice.voice_text
        vkey = (
            "" if (raw_custom and raw_custom != snap.advice.voice_text) else snap.advice.voice_key
        )
        event_id = self._tts.speak_now(text, voice_key=vkey)
        _, _, _, _, resolved_key, local_played = self._tts.get_voice_state()
        return {
            "voice_event_id": event_id,
            "voice_text": text,
            "voice_key": resolved_key,
            "voice_local_played": local_played,
            "tts_backend": self._tts.backend_name,
        }

    def recalibrate_baseline(self) -> None:
        """重新触发个人自然静息基线校准（真实推理模式下生效）。"""
        self._active_backend.reset_calibration()
        self._wellness.clear_micro_events()
        logger.info("已触发个人静息基线重新校准。")

    @property
    def is_running(self) -> bool:
        return self._running
