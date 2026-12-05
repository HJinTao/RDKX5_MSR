"""视频采集源抽象接口。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from types import TracebackType

import numpy as np


class FrameSource(ABC):
    """统一视频帧采集接口，屏蔽摄像头、视频文件与模拟源差异。"""

    @property
    @abstractmethod
    def source_name(self) -> str:
        """返回视频源名称，用于看板展示与日志记录。"""

    @abstractmethod
    def open(self) -> None:
        """打开视频源并准备读取帧。"""

    @abstractmethod
    def read(self) -> tuple[bool, np.ndarray | None]:
        """读取一帧 BGR 图像，返回 (是否成功, 图像数组)。"""

    @abstractmethod
    def close(self) -> None:
        """安全释放采集设备资源。"""

    def __enter__(self) -> FrameSource:
        self.open()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()
