"""推理后端工厂函数：支持 auto 智能择优（RDK X5 BPU -> ONNX -> Mock 优雅降级）。"""

from __future__ import annotations

import logging

from src.common.config import RuntimeConfig
from src.runtime.base import InferenceBackend
from src.runtime.bpu_backend import BpuInferenceBackend
from src.runtime.mock_backend import MockInferenceBackend
from src.runtime.onnx_backend import OnnxInferenceBackend

logger = logging.getLogger(__name__)


def _create_mock() -> MockInferenceBackend:
    fallback = MockInferenceBackend(initial_scenario="auto")
    fallback.load()
    return fallback


def create_inference_backend(cfg: RuntimeConfig) -> InferenceBackend:
    """根据配置创建推理后端；硬件或模型尚未就绪时自动安全降级，绝不崩溃。"""
    backend_type = cfg.backend.lower().strip()

    if backend_type == "mock":
        return _create_mock()

    if backend_type == "onnx":
        onnx_backend = OnnxInferenceBackend(cfg)
        try:
            onnx_backend.load()
            return onnx_backend
        except Exception as exc:
            logger.warning("初始化 ONNX 后端失败（%s），自动回退到 Mock 模拟推理。", exc)
            return _create_mock()

    if backend_type == "bpu":
        bpu = BpuInferenceBackend(cfg)
        try:
            bpu.load()
            return bpu
        except Exception as exc:
            logger.warning("初始化 BPU 后端失败（%s），尝试回退到 ONNX 推理。", exc)
            onnx_backend = OnnxInferenceBackend(cfg)
            try:
                onnx_backend.load()
                return onnx_backend
            except Exception as onnx_exc:
                logger.warning("回退 ONNX 也未就绪（%s），最终回退到 Mock 模拟推理。", onnx_exc)
                return _create_mock()

    if backend_type == "auto":
        for label, cls in (("BPU", BpuInferenceBackend), ("ONNX", OnnxInferenceBackend)):
            candidate = cls(cfg)
            try:
                candidate.load()
                logger.info("auto 模式已自动启用 %s 真实推理后端。", label)
                return candidate
            except Exception as exc:
                logger.info("auto 探测跳过 %s 后端: %s", label, exc)
        logger.info("未检测到本地真实模型，auto 模式回退到 Mock 模拟推理。")
        return _create_mock()

    raise ValueError(f"不支持的 runtime.backend 配置: {cfg.backend}")
