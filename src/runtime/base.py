"""推理后端抽象接口。"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from src.common.models import ExpressionResult


class InferenceBackend(ABC):
    """推理引擎统一基类：阶段 1 使用 Mock 后端，阶段 2 无缝切入 RDK X5 BPU。"""

    @property
    @abstractmethod
    def backend_name(self) -> str:
        """返回推理后端名称。"""

    @abstractmethod
    def load(self) -> None:
        """加载模型或初始化推理上下文。"""

    @abstractmethod
    def infer(self, frame: np.ndarray) -> ExpressionResult:
        """对单帧 BGR 图像执行人脸与微表情推理。"""

    @abstractmethod
    def close(self) -> None:
        """释放 BPU 或 CPU 推理资源。"""

    def set_scenario(self, scenario: str) -> None:
        """可选：切换演示场景（仅模拟后端生效）。"""
        raise ValueError(
            f"当前后端（{self.backend_name}）为真实推理模式，不支持切换模拟场景: {scenario}"
        )

    def get_scenario(self) -> str:
        """返回当前演示场景标识。"""
        return "live"

    def reset_calibration(self) -> None:
        """可选：重置个人自然静息基线校准（真实推理后端生效）。"""
        return None
