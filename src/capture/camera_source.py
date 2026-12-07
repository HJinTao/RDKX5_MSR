"""OpenCV 视频采集源：支持 USB 摄像头、本地演示视频循环播放与 MIPI 兼容回退。"""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

from src.capture.base import FrameSource

logger = logging.getLogger(__name__)


class OpenCVFrameSource(FrameSource):
    """基于 OpenCV VideoCapture 的视频采集实现。"""

    def __init__(
        self,
        source_type: str,
        device_id: int = 0,
        video_path: str = "",
        width: int = 640,
        height: int = 480,
        fps: int = 30,
    ) -> None:
        self._source_type = source_type
        self._device_id = device_id
        self._video_path = video_path
        self._width = width
        self._height = height
        self._fps = fps
        self._cap: cv2.VideoCapture | None = None
        self._looped = False

    @property
    def source_name(self) -> str:
        if self._source_type == "video":
            return f"本地视频 ({Path(self._video_path).name})"
        if self._source_type == "mipi":
            return f"MIPI 摄像头 (/dev/video{self._device_id})"
        return f"USB 摄像头 (ID={self._device_id})"

    def open(self) -> None:
        if self._cap is not None and self._cap.isOpened():
            return
        if self._source_type == "video":
            if not self._video_path or not Path(self._video_path).exists():
                raise FileNotFoundError(f"找不到配置的测试视频文件: {self._video_path}")
            self._cap = cv2.VideoCapture(self._video_path)
        else:
            self._cap = cv2.VideoCapture(self._device_id)
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._width)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._height)
            self._cap.set(cv2.CAP_PROP_FPS, self._fps)

        if not self._cap or not self._cap.isOpened():
            self.close()
            raise RuntimeError(f"无法打开视频源: {self.source_name}")
        logger.info("已打开视频源: %s", self.source_name)

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self._cap is None:
            return False, None
        ok, frame = self._cap.read()
        if not ok and self._source_type == "video":
            # 演示视频播放到末尾自动循环，并标记回绕事件供管线重置基线与滑窗
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self._cap.read()
            if ok and frame is not None:
                self._looped = True
        if not ok or frame is None:
            return False, None
        if (
            self._source_type == "video"
            and self._width > 0
            and self._height > 0
            and (frame.shape[1] != self._width or frame.shape[0] != self._height)
        ):
            frame = cv2.resize(frame, (self._width, self._height), interpolation=cv2.INTER_AREA)
        return True, frame

    def consume_looped(self) -> bool:
        """读取并清除演示视频循环回到开头的标记。"""
        if self._looped:
            self._looped = False
            return True
        return False

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
            logger.info("已释放视频源: %s", self.source_name)
