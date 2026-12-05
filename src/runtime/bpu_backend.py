"""RDK X5 BPU 硬件加速推理后端（基于地瓜官方 hobot_dnn / Bayes-e 10 TOPS BPU）。

支持自动识别 `.bin` 模型输入格式（NV12 硬件零拷贝路径或 RGB/Float32 张量路径），
并与 ONNX 后端共用完全一致的 SCRFD/106点/EmotiEffNet 后处理与时序微表情引擎。
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.common.config import RuntimeConfig
from src.runtime.cascade_backend import CascadeExpressionBackend

logger = logging.getLogger(__name__)

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


def bgr_to_nv12(bgr_img: np.ndarray) -> np.ndarray:
    """将 BGR 图像转换为 RDK X5 BPU 原生 NV12 (YUV420SP) 连续字节缓冲区。"""
    h, w = bgr_img.shape[:2]
    yuv_i420 = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2YUV_I420).reshape((h * 3 // 2, w))
    y = yuv_i420[:h, :]
    u = yuv_i420[h : h + h // 4, :].reshape((h // 2, w // 2))
    v = yuv_i420[h + h // 4 :, :].reshape((h // 2, w // 2))
    uv = np.empty((h // 2, w), dtype=np.uint8)
    uv[:, 0::2] = u
    uv[:, 1::2] = v
    return np.ascontiguousarray(np.vstack((y, uv)), dtype=np.uint8)


def _is_nv12_model(model_handle: Any) -> bool:
    """检查地瓜 BPU 模型的输入张量类型是否为 NV12。"""
    try:
        tensor_type = str(model_handle.inputs[0].properties.tensor_type).upper()
        return "NV12" in tensor_type or "YUV" in tensor_type
    except Exception:
        return True


def _detect_input_hw(model_handle: Any, default_size: int) -> int:
    """自动读取 BPU 模型的正方形输入边长（如 320 或 640）。"""
    try:
        shape = tuple(model_handle.inputs[0].properties.shape)
        if len(shape) == 4:
            # NCHW -> shape[2], NHWC -> shape[1]
            layout = str(model_handle.inputs[0].properties.layout).upper()
            if "NHWC" in layout:
                return int(shape[1])
            return int(shape[2])
    except Exception:
        pass
    return default_size


class BpuInferenceBackend(CascadeExpressionBackend):
    """基于地瓜 hobot_dnn.pyeasy_dnn 的 RDK X5 Bayes-e BPU 硬件推理后端。"""

    def __init__(self, cfg: RuntimeConfig) -> None:
        super().__init__(cfg)
        self._model_dir = Path(cfg.model_dir)
        self._det_model: Any = None
        self._lmk_model: Any = None
        self._emo_model: Any = None
        self._det_nv12 = True
        self._lmk_nv12 = True
        self._emo_nv12 = True

    @property
    def backend_name(self) -> str:
        return "RDK X5 BPU (Bayes-e 10 TOPS)"

    def _find_bin(self, patterns: tuple[str, ...]) -> Path | None:
        for pat in patterns:
            matches = sorted(self._model_dir.glob(pat))
            if matches:
                return matches[0]
        return None

    def load(self) -> None:
        try:
            from hobot_dnn import pyeasy_dnn
        except ImportError as exc:
            raise RuntimeError(
                "当前环境未安装 hobot_dnn（请在 RDK X5 板端使用 --system-site-packages 环境运行）。"
            ) from exc

        det_bin = self._find_bin(("det_500m*.bin", "*scrfd*.bin"))
        lmk_bin = self._find_bin(("2d106det*.bin", "*landmark*.bin"))
        emo_bin = self._find_bin(("enet_b0_8_va_mtl*.bin", "*emotion*.bin", "*ddamfn*.bin"))

        missing = []
        if det_bin is None:
            missing.append("det_500m_bayes.bin")
        if lmk_bin is None:
            missing.append("2d106det_bayes.bin")
        if emo_bin is None:
            missing.append("enet_b0_8_va_mtl_bayes.bin")

        if missing:
            raise FileNotFoundError(
                f"目录 {self._model_dir} 缺少 RDK X5 BPU 模型: {', '.join(missing)}（转换方法见 training/bpu_convert/README.md）。"
            )

        assert det_bin is not None and lmk_bin is not None and emo_bin is not None
        self._det_model = pyeasy_dnn.load(str(det_bin))[0]
        self._lmk_model = pyeasy_dnn.load(str(lmk_bin))[0]
        self._emo_model = pyeasy_dnn.load(str(emo_bin))[0]

        self._det_nv12 = _is_nv12_model(self._det_model)
        self._lmk_nv12 = _is_nv12_model(self._lmk_model)
        self._emo_nv12 = _is_nv12_model(self._emo_model)
        self._det_input_size = _detect_input_hw(self._det_model, self._det_input_size)

        logger.info(
            "RDK X5 BPU 模型加载成功 | det=%s(size=%d,nv12=%s) | lmk=%s(nv12=%s) | emo=%s(nv12=%s)",
            det_bin.name,
            self._det_input_size,
            self._det_nv12,
            lmk_bin.name,
            self._lmk_nv12,
            emo_bin.name,
            self._emo_nv12,
        )

    def _run_detector(self, letterbox_bgr: np.ndarray) -> list[np.ndarray]:
        if self._det_nv12:
            inp = bgr_to_nv12(letterbox_bgr)
        else:
            inp = cv2.dnn.blobFromImage(
                letterbox_bgr,
                scalefactor=1.0 / 128.0,
                size=(self._det_input_size, self._det_input_size),
                mean=(127.5, 127.5, 127.5),
                swapRB=True,
            )
        outputs = self._det_model.forward(inp)
        return [np.asarray(o.buffer, dtype=np.float32) for o in outputs]

    def _run_landmark(self, crop_bgr_192: np.ndarray) -> np.ndarray:
        if self._lmk_nv12:
            inp = bgr_to_nv12(crop_bgr_192)
        else:
            inp = cv2.dnn.blobFromImage(
                crop_bgr_192,
                scalefactor=1.0,
                size=(192, 192),
                mean=(0.0, 0.0, 0.0),
                swapRB=True,
            )
        outputs = self._lmk_model.forward(inp)
        return np.asarray(outputs[0].buffer, dtype=np.float32).reshape(-1)

    def _run_emotion(self, aligned_bgr_224: np.ndarray) -> np.ndarray:
        if self._emo_nv12:
            inp = bgr_to_nv12(aligned_bgr_224)
        else:
            rgb = cv2.cvtColor(aligned_bgr_224, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            nchw = np.transpose(rgb, (2, 0, 1))[None, ...]
            inp = np.ascontiguousarray((nchw - _IMAGENET_MEAN) / _IMAGENET_STD, dtype=np.float32)
        outputs = self._emo_model.forward(inp)
        return np.asarray(outputs[0].buffer, dtype=np.float32).reshape(-1)

    def close(self) -> None:
        self._det_model = None
        self._lmk_model = None
        self._emo_model = None
