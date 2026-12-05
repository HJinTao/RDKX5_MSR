"""推理后端工厂函数。"""

from __future__ import annotations

import logging

from src.common.config import RuntimeConfig
from src.runtime.base import InferenceBackend
from src.runtime.bpu_backend import BpuInferenceBackend
from src.runtime.mock_backend import MockInferenceBackend

logger = logging.getLogger(__name__)


def create_inference_backend(cfg: RuntimeConfig) -> InferenceBackend:
    """根据配置创建推理后端；BPU 模型尚未就绪时安全回退到 Mock 后端。"""
    backend_type = cfg.backend.lower().strip()
    if backend_type == "mock":
        backend = MockInferenceBackend(initial_scenario="auto")
        backend.load()
        return backend

    if backend_type == "bpu":
        bpu = BpuInferenceBackend(model_dir=cfg.model_dir)
        try:
            bpu.load()
            return bpu
        except Exception as exc:
            logger.warning("初始化 BPU 后端失败（%s），自动回退到 Mock 模拟推理。", exc)
            fallback = MockInferenceBackend(initial_scenario="auto")
            fallback.load()
            return fallback

    raise ValueError(f"不支持的 runtime.backend 配置: {cfg.backend}")
