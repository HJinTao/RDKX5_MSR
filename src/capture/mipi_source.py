"""RDK X5 原生 MIPI 摄像头采集源：基于地瓜官方 hobot_vio.libsrcampy 硬件通道。"""

from __future__ import annotations

import logging
from typing import Any

import cv2
import numpy as np

from src.capture.base import FrameSource

logger = logging.getLogger(__name__)


def _import_srcampy() -> Any:
    """按官方兼容顺序导入 RDK X5 MIPI 硬件采集库。"""
    try:
        from hobot_vio import libsrcampy

        return libsrcampy
    except ImportError:
        from hobot_vio_rdkx5 import libsrcampy  # type: ignore[import-not-found]

        return libsrcampy


class MipiFrameSource(FrameSource):
    """通过 RDK X5 硬件 ISP/VPS 直接读取 MIPI 摄像头 NV12 帧并转为 BGR。"""

    def __init__(
        self,
        video_index: int = -1,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
    ) -> None:
        # video_index=-1 表示自动轮询探测 CAM0 (0) 与 CAM2 (1) 两个 MIPI 接口
        self._requested_index = video_index
        self._active_index: int | None = None
        self._width = width
        self._height = height
        self._fps = fps
        self._cam: Any = None
        self._opened = False

    @property
    def source_name(self) -> str:
        slot = f"CAM{self._active_index}" if self._active_index is not None else "自动探测"
        return f"MIPI 硬件摄像头 ({slot})"

    def open(self) -> None:
        if self._opened and self._cam is not None:
            return

        srcampy = _import_srcampy()
        candidates = [0, 1] if self._requested_index < 0 else [self._requested_index]

        last_ret = -1
        for vid in candidates:
            cam = srcampy.Camera()
            ret = cam.open_cam(0, vid, self._fps, self._width, self._height)
            if ret == 0:
                self._cam = cam
                self._active_index = vid
                self._opened = True
                logger.info(
                    "已打开 RDK X5 MIPI 摄像头 | slot=%d | %dx%d@%dfps",
                    vid,
                    self._width,
                    self._height,
                    self._fps,
                )
                return
            last_ret = ret
            try:
                cam.close_cam()
            except Exception:
                pass

        raise RuntimeError(
            f"未在 MIPI 接口（尝试槽位 {candidates}，返回码 {last_ret}）检测到摄像头传感器，"
            "请确认已断电插紧 MIPI 排线且金手指方向正确。"
        )

    def read(self) -> tuple[bool, np.ndarray | None]:
        if not self._opened or self._cam is None:
            return False, None

        raw = self._cam.get_img(2, self._width, self._height)
        if not raw:
            return False, None

        nv12 = np.frombuffer(raw, dtype=np.uint8)
        expected_size = self._width * self._height * 3 // 2
        if nv12.size < expected_size:
            return False, None

        nv12_2d = nv12[:expected_size].reshape((self._height * 3 // 2, self._width))
        bgr = cv2.cvtColor(nv12_2d, cv2.COLOR_YUV2BGR_NV12)
        return True, bgr

    def close(self) -> None:
        if self._cam is not None:
            try:
                self._cam.close_cam()
            except Exception as exc:
                logger.warning("关闭 MIPI 摄像头时出现异常: %s", exc)
            finally:
                self._cam = None
                self._opened = False
                logger.info("已释放 MIPI 摄像头资源。")
