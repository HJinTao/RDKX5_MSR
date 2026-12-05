"""实时分析编排管线：连接视频采集、推理后端、画面叠加与健康密码引擎。"""

from __future__ import annotations

import logging
import threading
import time

import cv2
import numpy as np

from src.capture.base import FrameSource
from src.capture.factory import create_frame_source
from src.common.config import AppConfig
from src.common.models import ExpressionResult, HealthReport, WellnessSnapshot
from src.pipeline.face_geometry import LEFT_BROW_5, LEFT_EYE_6, RIGHT_BROW_5, RIGHT_EYE_6
from src.runtime.base import InferenceBackend
from src.runtime.factory import create_inference_backend
from src.runtime.mock_backend import MockInferenceBackend
from src.wellness.engine import WellnessEngine

logger = logging.getLogger(__name__)


class AnalysisPipeline:
    """后台采集与推理主循环，向外提供线程安全的视频流帧与健康状态快照。"""

    def __init__(
        self,
        cfg: AppConfig,
        source: FrameSource | None = None,
        backend: InferenceBackend | None = None,
    ) -> None:
        self._cfg = cfg
        self._backend: InferenceBackend = backend or create_inference_backend(cfg.runtime)

        emotion_provider = (
            self._backend.active_emotion_key
            if isinstance(self._backend, MockInferenceBackend)
            else None
        )
        self._source: FrameSource = source or create_frame_source(
            cfg.capture,
            emotion_provider=emotion_provider,
        )
        self._wellness = WellnessEngine(window_seconds=cfg.wellness.window_seconds)

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._frame_lock = threading.Lock()
        self._latest_jpeg: bytes | None = None
        self._fps: float = 0.0
        self._running = False

    def start(self) -> None:
        """启动后台采集与分析线程。"""
        if self._running:
            return
        self._source.open()
        self._stop_event.clear()
        self._running = True
        self._thread = threading.Thread(
            target=self._run_loop,
            name="wellness-pipeline",
            daemon=True,
        )
        self._thread.start()
        logger.info(
            "分析管线已启动 | 视频源=%s | 推理后端=%s",
            self._source.source_name,
            self._backend.backend_name,
        )

    def stop(self) -> None:
        """优雅停止管线并释放摄像头与推理后端句柄。"""
        if not self._running:
            return
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        self._running = False

        try:
            self._source.close()
        except Exception as exc:
            logger.warning("释放视频源时出现异常: %s", exc)
        try:
            self._backend.close()
        except Exception as exc:
            logger.warning("释放推理后端时出现异常: %s", exc)
        logger.info("分析管线已安全关闭并释放硬件资源。")

    def _run_loop(self) -> None:
        target_fps = max(5, min(self._cfg.capture.fps, 25))
        frame_interval = 1.0 / target_fps
        ema_fps = float(target_fps)
        last_tick = time.perf_counter()

        while not self._stop_event.is_set():
            loop_start = time.perf_counter()
            ok, frame = self._source.read()
            if not ok or frame is None:
                logger.warning("读取视频帧失败，等待 0.3 秒后重试...")
                self._stop_event.wait(0.3)
                continue

            result = self._backend.infer(frame)
            self._wellness.update(result)

            now = time.perf_counter()
            dt = max(now - last_tick, 1e-4)
            last_tick = now
            ema_fps = ema_fps * 0.85 + (1.0 / dt) * 0.15
            self._fps = ema_fps

            annotated = self._draw_overlay(frame, result, ema_fps)
            encode_ok, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
            if encode_ok:
                with self._frame_lock:
                    self._latest_jpeg = buf.tobytes()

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

    def get_latest_jpeg(self) -> bytes | None:
        """获取最新一帧编码后的 JPEG 字节流。"""
        with self._frame_lock:
            return self._latest_jpeg

    def get_snapshot(self) -> WellnessSnapshot:
        """获取最新实时健康状态快照。"""
        return self._wellness.build_snapshot(
            fps=self._fps,
            source_name=self._source.source_name,
            backend_name=self._backend.backend_name,
            scenario=self._backend.get_scenario(),
        )

    def generate_report(self) -> HealthReport:
        """生成本次检测的离线健康小结报告。"""
        return self._wellness.generate_report()

    def set_demo_scenario(self, scenario: str) -> str:
        """切换模拟演示场景（仅 Mock 后端有效）。"""
        self._backend.set_scenario(scenario)
        logger.info("切换演示场景为: %s", scenario)
        return self._backend.get_scenario()

    def recalibrate_baseline(self) -> None:
        """重新触发个人自然静息基线校准（真实推理模式下生效）。"""
        self._backend.reset_calibration()
        self._wellness.clear_micro_events()
        logger.info("已触发个人静息基线重新校准。")

    @property
    def is_running(self) -> bool:
        return self._running
