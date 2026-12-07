"""三路级联微表情推理基类：统一 SCRFD 检测、2d106det 关键点、EmotiEffNet 情绪效价与时序微表情融合。

ONNX（Mac / CPU）与 RDK X5 BPU（hobot_dnn）子类共用全部编解码与融合逻辑，保证双端算法 100% 同源一致。
"""

from __future__ import annotations

import logging
import time
from abc import abstractmethod

import cv2
import numpy as np

from src.common.config import RuntimeConfig
from src.common.models import CANONICAL_EMOTIONS, ExpressionResult, FaceBox, PhysioMetrics
from src.pipeline.face_geometry import (
    LEFT_EYE_6,
    RIGHT_EYE_6,
    DetectedFace,
    align_and_crop_face,
    extract_geometric_features,
    map_landmarks_back,
    prepare_landmark_crop,
    select_primary_face,
)
from src.pipeline.temporal_micro import TemporalMicroAnalyzer
from src.runtime.base import InferenceBackend

logger = logging.getLogger(__name__)

# SCRFD-500M-KPS 三个特征金字塔步长与每格锚框数
_SCRFD_STRIDES = (8, 16, 32)
_SCRFD_NUM_ANCHORS = 2


def _softmax(logits: np.ndarray) -> np.ndarray:
    arr = np.asarray(logits, dtype=np.float32).reshape(-1)
    shifted = arr - float(np.max(arr))
    exp = np.exp(shifted)
    return exp / (float(np.sum(exp)) + 1e-9)


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float = 0.4) -> list[int]:
    """轻量纯 NumPy 非极大值抑制（NMS）。"""
    if len(scores) == 0:
        return []
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1 + 1.0) * np.maximum(0.0, y2 - y1 + 1.0)
    order = scores.argsort()[::-1]

    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        w = np.maximum(0.0, xx2 - xx1 + 1.0)
        h = np.maximum(0.0, yy2 - yy1 + 1.0)
        inter = w * h
        ovr = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        inds = np.where(ovr <= iou_thresh)[0]
        order = order[inds + 1]
    return keep


def letterbox_for_scrfd(
    frame: np.ndarray,
    input_size: int = 640,
) -> tuple[np.ndarray, float]:
    """按 SCRFD 规范做等比例缩放 + 右下零填充（保持纵横比不变形）。"""
    h, w = frame.shape[:2]
    scale = min(float(input_size) / max(1, w), float(input_size) / max(1, h))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.zeros((input_size, input_size, 3), dtype=np.uint8)
    canvas[:new_h, :new_w] = resized
    return canvas, scale


def decode_scrfd_outputs(
    outputs: list[np.ndarray],
    *,
    input_size: int,
    det_scale: float,
    frame_w: int,
    frame_h: int,
    score_thresh: float = 0.45,
    nms_thresh: float = 0.40,
    anchor_cache: dict[tuple[int, int, int], np.ndarray] | None = None,
) -> list[DetectedFace]:
    """解码 SCRFD-500M-KPS 的 9 路特征图输出（scores×3, bboxes×3, kps×3）。"""
    if len(outputs) < 6:
        return []

    has_kps = len(outputs) >= 9
    fmc = 3

    scores_list: list[np.ndarray] = []
    bboxes_list: list[np.ndarray] = []
    kps_list: list[np.ndarray] = []

    for idx, stride in enumerate(_SCRFD_STRIDES):
        scores = np.asarray(outputs[idx], dtype=np.float32).reshape(-1)
        bbox_preds = np.asarray(outputs[idx + fmc], dtype=np.float32).reshape(-1, 4) * stride
        kps_preds = (
            np.asarray(outputs[idx + fmc * 2], dtype=np.float32).reshape(-1, 10) * stride
            if has_kps
            else None
        )

        feat_h = input_size // stride
        feat_w = input_size // stride
        cache_key = (feat_h, feat_w, stride)
        if anchor_cache is not None and cache_key in anchor_cache:
            centers = anchor_cache[cache_key]
        else:
            grid_y, grid_x = np.mgrid[:feat_h, :feat_w]
            centers = np.stack([grid_x, grid_y], axis=-1).reshape(-1, 2).astype(np.float32)
            centers = centers * stride
            centers = np.repeat(centers, _SCRFD_NUM_ANCHORS, axis=0)
            if anchor_cache is not None:
                anchor_cache[cache_key] = centers

        if centers.shape[0] != scores.shape[0]:
            continue

        pos_inds = np.where(scores >= score_thresh)[0]
        if pos_inds.size == 0:
            continue

        pos_scores = scores[pos_inds]
        pos_centers = centers[pos_inds]
        pos_bbox = bbox_preds[pos_inds]

        x1 = pos_centers[:, 0] - pos_bbox[:, 0]
        y1 = pos_centers[:, 1] - pos_bbox[:, 1]
        x2 = pos_centers[:, 0] + pos_bbox[:, 2]
        y2 = pos_centers[:, 1] + pos_bbox[:, 3]
        decoded_boxes = np.stack([x1, y1, x2, y2], axis=-1) / det_scale

        scores_list.append(pos_scores)
        bboxes_list.append(decoded_boxes)

        if kps_preds is not None:
            pos_kps = kps_preds[pos_inds].reshape(-1, 5, 2)
            decoded_kps = (pos_kps + pos_centers[:, None, :]) / det_scale
            kps_list.append(decoded_kps)

    if not scores_list:
        return []

    all_scores = np.concatenate(scores_list, axis=0)
    all_boxes = np.concatenate(bboxes_list, axis=0)
    all_kps = np.concatenate(kps_list, axis=0) if kps_list else None

    keep = _nms(all_boxes, all_scores, iou_thresh=nms_thresh)
    faces: list[DetectedFace] = []
    for k in keep:
        bx1 = float(max(0.0, min(frame_w - 1.0, all_boxes[k, 0])))
        by1 = float(max(0.0, min(frame_h - 1.0, all_boxes[k, 1])))
        bx2 = float(max(bx1 + 1.0, min(float(frame_w), all_boxes[k, 2])))
        by2 = float(max(by1 + 1.0, min(float(frame_h), all_boxes[k, 3])))
        # 过滤过小背景噪点（小于 28×28 像素）
        if (bx2 - bx1) < 28.0 or (by2 - by1) < 28.0:
            continue
        faces.append(
            DetectedFace(
                x1=bx1,
                y1=by1,
                x2=bx2,
                y2=by2,
                confidence=float(all_scores[k]),
                kps=all_kps[k].copy() if all_kps is not None else None,
            )
        )
    return faces


class CascadeExpressionBackend(InferenceBackend):
    """三路级联推理公共基类：人脸检测 -> 106 关键点 -> EmotiEffNet -> 时序微表情解码。"""

    def __init__(self, cfg: RuntimeConfig) -> None:
        self._cfg = cfg
        self._det_input_size = int(cfg.det_input_size)
        self._det_score_thresh = float(cfg.det_score_thresh)
        self._det_interval = max(1, int(cfg.det_interval))
        self._anchor_cache: dict[tuple[int, int, int], np.ndarray] = {}

        self._analyzer = TemporalMicroAnalyzer(
            calibration_frames=cfg.calibration_frames,
            ema_alpha=cfg.ema_alpha,
        )
        self._frame_counter = 0
        self._last_face: DetectedFace | None = None
        self._last_box: FaceBox | None = None
        self._miss_count = 0
        self._last_seen_ts: float | None = None

    def reset_calibration(self) -> None:
        self._analyzer.reset_calibration()
        self._last_seen_ts = None
        logger.info("已重置个人静息基线，将重新采集自然基线。")

    @abstractmethod
    def _run_detector(self, letterbox_bgr: np.ndarray) -> list[np.ndarray]:
        """执行 SCRFD 人脸检测并返回 9 路（或 6 路）原始特征图输出。"""

    @abstractmethod
    def _run_landmark(self, crop_bgr_192: np.ndarray) -> np.ndarray:
        """执行 2d106det 关键点回归并返回长度 212 的归一化坐标向量。"""

    @abstractmethod
    def _run_emotion(self, aligned_bgr_224: np.ndarray) -> np.ndarray:
        """执行 EmotiEffNet 并返回长度 10 的向量（前 8 情绪 logits + Valence + Arousal）。"""

    def _detect_primary_face(self, frame: np.ndarray) -> DetectedFace | None:
        h, w = frame.shape[:2]
        should_detect = (
            self._last_face is None
            or self._frame_counter % self._det_interval == 0
            or self._miss_count > 0
        )
        if not should_detect and self._last_face is not None:
            return self._last_face

        det_img, scale = letterbox_for_scrfd(frame, input_size=self._det_input_size)
        raw_outs = self._run_detector(det_img)
        faces = decode_scrfd_outputs(
            raw_outs,
            input_size=self._det_input_size,
            det_scale=scale,
            frame_w=w,
            frame_h=h,
            score_thresh=self._det_score_thresh,
            anchor_cache=self._anchor_cache,
        )
        primary = select_primary_face(faces, self._last_box, w, h)
        if primary is not None:
            self._last_face = primary
            self._last_box = primary.to_face_box()
            self._miss_count = 0
            return primary

        self._miss_count += 1
        # 允许 2 帧短时遮挡缓冲，超过则立即清空，保证无人入镜 2 秒内明确提示
        if self._miss_count <= 2 and self._last_face is not None:
            return self._last_face
        self._last_face = None
        self._last_box = None
        return None

    def infer(self, frame: np.ndarray) -> ExpressionResult:
        t0 = time.perf_counter()
        now_ts = time.time()
        self._frame_counter += 1
        h, w = frame.shape[:2]

        face = self._detect_primary_face(frame)
        if face is None:
            # 无人入镜连续满 3 秒时自动重置个人基线，方便答辩现场评委换座后自动校准
            if self._last_seen_ts is not None and (now_ts - self._last_seen_ts) >= 3.0:
                self._analyzer.reset_calibration()
                self._last_seen_ts = None
                logger.info("检测到人员离开超过 3 秒，已自动重置基线等待下一位体验者入镜。")
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            empty_scores = {emo: (1.0 if emo == "calm" else 0.0) for emo in CANONICAL_EMOTIONS}
            return ExpressionResult(
                timestamp=now_ts,
                face_detected=False,
                face_box=None,
                dominant_emotion="calm",
                emotion_scores=empty_scores,
                micro_expression_tag="等待人脸入镜",
                fatigue_score=15.0,
                inference_ms=round(elapsed_ms, 2),
                backend_name=self.backend_name,
                landmarks=None,
                physio=PhysioMetrics(
                    calibrated=self._analyzer.is_calibrated,
                    calibration_progress=self._analyzer.calibration_progress,
                ),
                micro_event=None,
            )

        self._last_seen_ts = now_ts

        # 环节 2：106 关键点回归 + 几何微动作/生理疲劳特征
        lmk_crop, affine_m = prepare_landmark_crop(frame, face, output_size=192)
        raw_lmk = self._run_landmark(lmk_crop)
        landmarks_106 = map_landmarks_back(raw_lmk, affine_m, input_size=192)
        geom = extract_geometric_features(landmarks_106, frame_w=w, frame_h=h)
        left_eye_c = np.mean(landmarks_106[list(LEFT_EYE_6)], axis=0)
        right_eye_c = np.mean(landmarks_106[list(RIGHT_EYE_6)], axis=0)

        # 利用 106 关键点反推更紧致平滑的人脸框与实时眼部锚点，用于中间跳帧时防飘移
        lx_min, ly_min = np.min(landmarks_106, axis=0)
        lx_max, ly_max = np.max(landmarks_106, axis=0)
        refreshed_kps: np.ndarray | None = None
        if face.kps is not None and face.kps.shape == (5, 2):
            refreshed_kps = face.kps.copy()
            refreshed_kps[0] = left_eye_c
            refreshed_kps[1] = right_eye_c
        if (lx_max - lx_min) > 25.0 and (ly_max - ly_min) > 25.0:
            pad_x = (lx_max - lx_min) * 0.06
            pad_y_top = (ly_max - ly_min) * 0.16
            pad_y_bot = (ly_max - ly_min) * 0.05
            self._last_face = DetectedFace(
                x1=float(max(0.0, lx_min - pad_x)),
                y1=float(max(0.0, ly_min - pad_y_top)),
                x2=float(min(float(w), lx_max + pad_x)),
                y2=float(min(float(h), ly_max + pad_y_bot)),
                confidence=face.confidence,
                kps=refreshed_kps,
            )
            self._last_box = self._last_face.to_face_box()

        # 环节 3：EmotiEffNet 8 类表情 + 连续效价 Valence / Arousal（使用最新 106 点双眼中心对齐）
        target_face = self._last_face if self._last_face is not None else face
        aligned_face = align_and_crop_face(
            frame,
            target_face,
            output_size=224,
            eye_centers=(left_eye_c, right_eye_c),
        )
        emo_out = np.asarray(self._run_emotion(aligned_face), dtype=np.float32).reshape(-1)
        if emo_out.size >= 10:
            probs_8 = _softmax(emo_out[:8])
            valence = float(emo_out[8])
            arousal = float(emo_out[9])
        elif emo_out.size >= 8:
            probs_8 = _softmax(emo_out[:8])
            valence = float(probs_8[4] - (probs_8[0] + probs_8[2] + probs_8[3] + probs_8[6]))
            arousal = float((probs_8[0] + probs_8[3] + probs_8[7]) - probs_8[6] * 0.5)
        else:
            probs_8 = np.array([0.05, 0.02, 0.02, 0.02, 0.15, 0.68, 0.04, 0.02], dtype=np.float32)
            valence, arousal = 0.0, 0.0

        # 环节 4：时序微表情捕获 + 生理融合
        scores, dominant, fatigue, micro_tag, physio, micro_event = self._analyzer.update(
            timestamp=now_ts,
            geom=geom,
            emotion_probs_8=probs_8,
            valence=valence,
            arousal=arousal,
        )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        lmk_list = (
            [(float(pt[0]), float(pt[1])) for pt in landmarks_106]
            if self._cfg.draw_landmarks
            else None
        )

        return ExpressionResult(
            timestamp=now_ts,
            face_detected=True,
            face_box=face.to_face_box(),
            dominant_emotion=dominant,
            emotion_scores=scores,
            micro_expression_tag=micro_tag,
            fatigue_score=fatigue,
            inference_ms=round(elapsed_ms, 2),
            backend_name=self.backend_name,
            landmarks=lmk_list,
            physio=physio,
            micro_event=micro_event,
        )
