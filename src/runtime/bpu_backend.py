"""RDK X5 BPU 推理后端占位适配层（将在阶段 2 接入真实 .bin 模型）。"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from src.common.models import ExpressionResult
from src.runtime.base import InferenceBackend

logger = logging.getLogger(__name__)


class BpuInferenceBackend(InferenceBackend):
    """基于地瓜 hobot_dnn 的 BPU 推理后端（阶段 2 正式启用）。"""

    def __init__(self, model_dir: str = "models") -> None:
        self._model_dir = Path(model_dir)
        self._models: list[object] = []

    @property
    def backend_name(self) -> str:
        return "RDK X5 BPU (hobot_dnn)"

    def load(self) -> None:
        try:
            from hobot_dnn import pyeasy_dnn  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "当前环境未安装 hobot_dnn（请在 RDK X5 板端使用 --system-site-packages 环境运行，或在 Mac 上将 runtime.backend 设为 mock）。"
            ) from exc

        bin_files = sorted(self._model_dir.glob("*.bin"))
        if not bin_files:
            raise FileNotFoundError(
                f"目录 {self._model_dir} 下尚未放入 .bin 模型文件，请先完成阶段 2 模型部署或改用 mock 后端。"
            )
        logger.info("检测到 %d 个 BPU 模型文件，等待阶段 2 推理逻辑接入。", len(bin_files))

    def infer(self, frame: np.ndarray) -> ExpressionResult:
        raise NotImplementedError("BPU 具体模型推理将在阶段 2 算法路线确定后实现。")

    def close(self) -> None:
        self._models.clear()
