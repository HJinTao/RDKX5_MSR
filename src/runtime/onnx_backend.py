"""ONNX Runtime 推理后端：支持 Mac 本地无板卡真实推理与 RDK X5 ARM CPU 性能对比基准。"""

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


class OnnxInferenceBackend(CascadeExpressionBackend):
    """基于 ONNX Runtime 的三路级联真实微表情后端（SCRFD + 2d106det + EmotiEffNet）。"""

    def __init__(self, cfg: RuntimeConfig) -> None:
        super().__init__(cfg)
        self._model_dir = Path(cfg.model_dir)
        self._det_sess: Any = None
        self._det_in: str = ""
        self._lmk_sess: Any = None
        self._lmk_in: str = ""
        self._emo_sess: Any = None
        self._emo_in: str = ""

    @property
    def backend_name(self) -> str:
        return "ONNX 真实推理引擎 (SCRFD+106pt+EmotiEffNet)"

    def load(self) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError(
                "未安装 onnxruntime（Mac 开发环境请执行 pip install -r requirements-dev.txt）。"
            ) from exc

        det_path = self._model_dir / "det_500m.onnx"
        lmk_path = self._model_dir / "2d106det.onnx"
        emo_path = self._model_dir / "enet_b0_8_va_mtl.onnx"

        missing = [p.name for p in (det_path, lmk_path, emo_path) if not p.exists()]
        if missing:
            raise FileNotFoundError(
                f"模型目录 {self._model_dir} 缺少以下 ONNX 文件: {', '.join(missing)}（下载方法见 models/README.md）。"
            )

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 4
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        providers = ["CPUExecutionProvider"]

        self._det_sess = ort.InferenceSession(
            str(det_path), sess_options=sess_opts, providers=providers
        )
        self._det_in = self._det_sess.get_inputs()[0].name

        self._lmk_sess = ort.InferenceSession(
            str(lmk_path), sess_options=sess_opts, providers=providers
        )
        self._lmk_in = self._lmk_sess.get_inputs()[0].name

        self._emo_sess = ort.InferenceSession(
            str(emo_path), sess_options=sess_opts, providers=providers
        )
        self._emo_in = self._emo_sess.get_inputs()[0].name

        logger.info(
            "ONNX 三路真实模型加载成功 | det=%s | lmk=%s | emo=%s",
            det_path.name,
            lmk_path.name,
            emo_path.name,
        )

    def _run_detector(self, letterbox_bgr: np.ndarray) -> list[np.ndarray]:
        blob = cv2.dnn.blobFromImage(
            letterbox_bgr,
            scalefactor=1.0 / 128.0,
            size=(self._det_input_size, self._det_input_size),
            mean=(127.5, 127.5, 127.5),
            swapRB=True,
        )
        outputs = self._det_sess.run(None, {self._det_in: blob})
        return [np.asarray(o, dtype=np.float32) for o in outputs]

    def _run_landmark(self, crop_bgr_192: np.ndarray) -> np.ndarray:
        # 2d106det.onnx 计算图首层内置减均值除方差，直接传入 RGB [0..255] float32
        blob = cv2.dnn.blobFromImage(
            crop_bgr_192,
            scalefactor=1.0,
            size=(192, 192),
            mean=(0.0, 0.0, 0.0),
            swapRB=True,
        )
        out = self._lmk_sess.run(None, {self._lmk_in: blob})[0]
        return np.asarray(out, dtype=np.float32).reshape(-1)

    def _run_emotion(self, aligned_bgr_224: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(aligned_bgr_224, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        nchw = np.transpose(rgb, (2, 0, 1))[None, ...]
        normed = (nchw - _IMAGENET_MEAN) / _IMAGENET_STD
        out = self._emo_sess.run(None, {self._emo_in: normed.astype(np.float32)})[0]
        return np.asarray(out, dtype=np.float32).reshape(-1)

    def close(self) -> None:
        self._det_sess = None
        self._lmk_sess = None
        self._emo_sess = None
