"""视频采集源工厂函数：支持 auto 自动探测（MIPI -> USB -> Mock）与指定输入源。"""

from __future__ import annotations

import logging
from collections.abc import Callable

from src.capture.base import FrameSource
from src.capture.camera_source import OpenCVFrameSource
from src.capture.mipi_source import MipiFrameSource
from src.capture.mock_source import MockFrameSource
from src.common.config import CaptureConfig

logger = logging.getLogger(__name__)


def _create_mock_fallback(
    cfg: CaptureConfig,
    emotion_provider: Callable[[], str] | None = None,
) -> MockFrameSource:
    fallback = MockFrameSource(
        width=cfg.width,
        height=cfg.height,
        fps=cfg.fps,
        emotion_provider=emotion_provider,
    )
    fallback.open()
    return fallback


def create_frame_source(
    cfg: CaptureConfig,
    emotion_provider: Callable[[], str] | None = None,
) -> FrameSource:
    """根据配置创建视频源；真实硬件不可用时自动优雅回退到模拟演示源。"""
    source_type = cfg.source_type.lower().strip()

    if source_type == "mock":
        return MockFrameSource(
            width=cfg.width,
            height=cfg.height,
            fps=cfg.fps,
            emotion_provider=emotion_provider,
        )

    if source_type in {"mipi", "auto"}:
        # video_index=-1 表示自动探测 CAM0 与 CAM2 两个 MIPI 槽位
        video_idx = -1 if source_type == "auto" else cfg.device_id
        mipi = MipiFrameSource(
            video_index=video_idx,
            width=cfg.width,
            height=cfg.height,
            fps=cfg.fps,
            sensor_width=cfg.sensor_width,
            sensor_height=cfg.sensor_height,
        )
        try:
            mipi.open()
            return mipi
        except Exception as exc:
            logger.warning("MIPI 摄像头未就绪（%s），继续尝试其他视频源。", exc)
            if source_type == "mipi":
                return _create_mock_fallback(cfg, emotion_provider)

    if source_type in {"usb", "video", "auto"}:
        effective_type = "usb" if source_type == "auto" else source_type
        usb_device_id = max(0, cfg.device_id) if effective_type == "usb" else cfg.device_id
        source = OpenCVFrameSource(
            source_type=effective_type,
            device_id=usb_device_id,
            video_path=cfg.video_path,
            width=cfg.width,
            height=cfg.height,
            fps=cfg.fps,
        )
        try:
            source.open()
            return source
        except Exception as exc:
            logger.warning("打开 %s 失败（%s），自动回退到模拟演示源。", effective_type, exc)
            return _create_mock_fallback(cfg, emotion_provider)

    raise ValueError(f"不支持的 capture.source_type 配置: {cfg.source_type}")
