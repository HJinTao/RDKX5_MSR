"""人脸对齐、主脸锁定与 106 关键点几何生理特征提取模块。

纯 NumPy + OpenCV 实现（不依赖 scikit-image / dlib），确保 Mac 与 RDK X5 零额外依赖且耗时 < 0.5ms。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from src.common.models import FaceBox

# InsightFace 2d106det 权威关键点索引映射（已用实拍图逐点校验）
# 左眼 6 点：[外眼角, 上睑1, 上睑2, 内眼角, 下睑2, 下睑1]，中心上下睑=(40, 33)
LEFT_EYE_6 = (35, 41, 42, 39, 37, 36)
LEFT_EYE_CENTER_VERT = (40, 33)
# 右眼 6 点：[内眼角, 上睑1, 上睑2, 外眼角, 下睑2, 下睑1]，中心上下睑=(94, 87)
RIGHT_EYE_6 = (89, 95, 96, 93, 91, 90)
RIGHT_EYE_CENTER_VERT = (94, 87)

# 左右眉毛 5 点（左眉外->内: 43..50；右眉内->外: 102..101）
LEFT_BROW_5 = (43, 48, 49, 51, 50)
RIGHT_BROW_5 = (102, 103, 104, 105, 101)

# 嘴部外轮廓关键点（52=左嘴角, 61=右嘴角）
MOUTH_LEFT_CORNER = 52
MOUTH_RIGHT_CORNER = 61
MOUTH_UPPER_OUTER = (64, 71, 67)
MOUTH_LOWER_OUTER = (56, 53, 59)
# 嘴部内轮廓上下配对点（x 轴逐对严格对齐，用于精准计算张嘴度 MAR）
MOUTH_UPPER_INNER = (66, 62, 70)
MOUTH_LOWER_INNER = (54, 60, 57)

# PnP 头部姿态 6 点索引：[鼻尖=86, 下巴=0, 左眼外角=35, 右眼外角=93, 左嘴角=52, 右嘴角=61]
PNP_LANDMARK_IDS = (86, 0, 35, 93, 52, 61)

# 标准 3D 通用人脸参考模型点（毫米级相对坐标，对齐 OpenCV 相机右手坐标系：X 右、Y 下、Z 朝画面深处）
MODEL_POINTS_3D = np.array(
    [
        (0.0, 0.0, 0.0),  # 鼻尖
        (0.0, 330.0, 65.0),  # 下巴
        (-225.0, -170.0, 135.0),  # 图像左眼外角
        (225.0, -170.0, 135.0),  # 图像右眼外角
        (-150.0, 150.0, 125.0),  # 图像左嘴角
        (150.0, 150.0, 125.0),  # 图像右嘴角
    ],
    dtype=np.float64,
)


@dataclass
class DetectedFace:
    """人脸检测器的单张人脸输出。"""

    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    kps: np.ndarray | None = None  # shape (5, 2)

    @property
    def width(self) -> float:
        return max(1.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(1.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    def to_face_box(self) -> FaceBox:
        return FaceBox(
            x=int(round(self.x1)),
            y=int(round(self.y1)),
            w=int(round(self.width)),
            h=int(round(self.height)),
            confidence=round(float(self.confidence), 3),
        )


@dataclass
class GeometricFeatures:
    """从 106 关键点解算出的单帧几何微动作与姿态指标。"""

    ear: float
    mar: float
    brow_inner_dist: float
    brow_eye_height: float
    lip_thickness: float
    mouth_corner_lift: float
    head_pitch: float
    head_yaw: float
    head_roll: float
    iod: float = 60.0


def _box_iou(a: FaceBox, b: DetectedFace) -> float:
    ax1, ay1, ax2, ay2 = float(a.x), float(a.y), float(a.x + a.w), float(a.y + a.h)
    ix1 = max(ax1, b.x1)
    iy1 = max(ay1, b.y1)
    ix2 = min(ax2, b.x2)
    iy2 = min(ay2, b.y2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    union = max(1.0, (ax2 - ax1) * (ay2 - ay1) + b.area - inter)
    return inter / union


def select_primary_face(
    faces: list[DetectedFace],
    prev_box: FaceBox | None,
    frame_w: int,
    frame_h: int,
) -> DetectedFace | None:
    """多人同框时稳定锁定画面最大且居中的主脸，结合上一帧 IoU 防止跳框。"""
    if not faces:
        return None
    if len(faces) == 1:
        return faces[0]

    frame_area = float(max(1, frame_w * frame_h))
    cx_ref = frame_w * 0.5
    cy_ref = frame_h * 0.45
    diag = math.hypot(frame_w, frame_h) or 1.0

    best_face = faces[0]
    best_score = -1.0
    for face in faces:
        area_score = min(1.0, math.sqrt(face.area / frame_area) * 2.2)
        fcx = 0.5 * (face.x1 + face.x2)
        fcy = 0.5 * (face.y1 + face.y2)
        center_dist = math.hypot(fcx - cx_ref, fcy - cy_ref) / diag
        center_score = max(0.0, 1.0 - center_dist * 1.6)
        iou_score = _box_iou(prev_box, face) if prev_box is not None else 0.0

        score = area_score * 0.45 + center_score * 0.25 + iou_score * 0.30
        if score > best_score:
            best_score = score
            best_face = face

    return best_face


def prepare_landmark_crop(
    frame: np.ndarray,
    face: DetectedFace,
    output_size: int = 192,
) -> tuple[np.ndarray, np.ndarray]:
    """按 InsightFace 2d106det 标准 1.5 倍松弛框构建仿射裁剪图与变换矩阵。"""
    w = face.width
    h = face.height
    cx = 0.5 * (face.x1 + face.x2)
    cy = 0.5 * (face.y1 + face.y2)
    scale = output_size / (max(w, h) * 1.5)

    # 等价于 SimilarityTransform(scale) -> translate(-cx*s, -cy*s) -> translate(out/2, out/2)
    tx = output_size * 0.5 - cx * scale
    ty = output_size * 0.5 - cy * scale
    matrix = np.array(
        [
            [scale, 0.0, tx],
            [0.0, scale, ty],
        ],
        dtype=np.float32,
    )
    cropped = cv2.warpAffine(
        frame,
        matrix,
        (output_size, output_size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    return cropped, matrix


def map_landmarks_back(
    raw_output: np.ndarray,
    affine_matrix: np.ndarray,
    input_size: int = 192,
) -> np.ndarray:
    """将 2d106det 输出的 [-1, 1] 归一化坐标反映射回原图像素坐标 (106, 2)。"""
    pts = np.asarray(raw_output, dtype=np.float32).reshape(-1, 2)
    if pts.shape[0] > 106:
        pts = pts[-106:]
    pts = (pts + 1.0) * (input_size * 0.5)
    inv_m = cv2.invertAffineTransform(affine_matrix)
    ones = np.ones((pts.shape[0], 1), dtype=np.float32)
    pts_h = np.hstack([pts, ones])
    mapped = pts_h @ inv_m.T
    return mapped.astype(np.float32)


def align_and_crop_face(
    frame: np.ndarray,
    face: DetectedFace,
    output_size: int = 224,
    expand_ratio: float = 1.15,
    eye_centers: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """根据双眼关键点温和纠偏歪头角度，并裁剪适合 EmotiEffNet 的标准人脸图。"""
    cx = 0.5 * (face.x1 + face.x2)
    cy = 0.5 * (face.y1 + face.y2)
    side = max(face.width, face.height) * expand_ratio
    scale = output_size / max(1.0, side)

    angle_deg = 0.0
    left_eye: np.ndarray | None = None
    right_eye: np.ndarray | None = None
    if eye_centers is not None:
        left_eye, right_eye = eye_centers
    elif face.kps is not None and face.kps.shape == (5, 2):
        left_eye = face.kps[0]
        right_eye = face.kps[1]

    if left_eye is not None and right_eye is not None:
        dx = float(right_eye[0] - left_eye[0])
        dy = float(right_eye[1] - left_eye[1])
        if abs(dx) > 4.0:
            raw_deg = math.degrees(math.atan2(dy, dx))
            # 限制纠偏范围，防止关键点偶发抖动导致画面倒转
            angle_deg = max(-35.0, min(35.0, raw_deg))

    rot_m = cv2.getRotationMatrix2D((cx, cy), angle_deg, scale)
    rot_m[0, 2] += output_size * 0.5 - cx
    rot_m[1, 2] += output_size * 0.5 - cy

    aligned = cv2.warpAffine(
        frame,
        rot_m,
        (output_size, output_size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return aligned


def _dist(p1: np.ndarray, p2: np.ndarray) -> float:
    return float(np.linalg.norm(p1 - p2))


def compute_ear(
    landmarks: np.ndarray,
    eye_indices: tuple[int, ...],
    center_vert: tuple[int, int] | None = None,
) -> float:
    """计算单眼纵横比 EAR（引入眼睑正中上下点，提升微眯眼与疲劳检测灵敏度）。"""
    p1, p2, p3, p4, p5, p6 = (landmarks[i] for i in eye_indices)
    horiz = _dist(p1, p4)
    if horiz < 1e-3:
        return 0.0
    if center_vert is not None:
        v_mid = _dist(landmarks[center_vert[0]], landmarks[center_vert[1]])
        vert = (_dist(p2, p6) + v_mid + _dist(p3, p5)) / 3.0
        return float(vert / horiz)
    vert = _dist(p2, p6) + _dist(p3, p5)
    return float(vert / (2.0 * horiz))


def compute_mar(landmarks: np.ndarray) -> float:
    """计算嘴巴开合纵横比 MAR，结合内唇高度与嘴宽精准区分张嘴与打哈欠。"""
    left_c = landmarks[MOUTH_LEFT_CORNER]
    right_c = landmarks[MOUTH_RIGHT_CORNER]
    width = _dist(left_c, right_c)
    if width < 1e-3:
        return 0.0

    # 3 组内唇上下垂距求均值，抗单点抖动
    v1 = _dist(landmarks[MOUTH_UPPER_INNER[0]], landmarks[MOUTH_LOWER_INNER[0]])
    v2 = _dist(landmarks[MOUTH_UPPER_INNER[1]], landmarks[MOUTH_LOWER_INNER[1]])
    v3 = _dist(landmarks[MOUTH_UPPER_INNER[2]], landmarks[MOUTH_LOWER_INNER[2]])
    return float((v1 + v2 + v3) / (3.0 * width))


def estimate_head_pose(
    landmarks: np.ndarray,
    frame_w: int,
    frame_h: int,
) -> tuple[float, float, float]:
    """利用 6 个面部刚性锚点 + PnP 解算头部姿态角 (pitch, yaw, roll)，单位：度（低头 pitch < 0，抬头 pitch > 0）。"""
    image_pts = np.array([landmarks[i] for i in PNP_LANDMARK_IDS], dtype=np.float64)
    focal = float(max(frame_w, frame_h))
    camera_matrix = np.array(
        [
            [focal, 0.0, frame_w * 0.5],
            [0.0, focal, frame_h * 0.5],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)

    ok, rvec, tvec = cv2.solvePnP(
        MODEL_POINTS_3D,
        image_pts,
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_EPNP,
    )
    if ok:
        ok, rvec, _tvec = cv2.solvePnP(
            MODEL_POINTS_3D,
            image_pts,
            camera_matrix,
            dist_coeffs,
            rvec=rvec,
            tvec=tvec,
            useExtrinsicGuess=True,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
    else:
        ok, rvec, _tvec = cv2.solvePnP(
            MODEL_POINTS_3D,
            image_pts,
            camera_matrix,
            dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
    if not ok:
        return 0.0, 0.0, 0.0

    rmat, _ = cv2.Rodrigues(rvec)
    sy = math.hypot(rmat[2, 1], rmat[2, 2])
    if sy > 1e-6:
        # OpenCV 相机系下低头绕 X 正向旋转，取负号统一约定：低头 pitch < 0，抬头 pitch > 0
        pitch = -math.degrees(math.atan2(rmat[2, 1], rmat[2, 2]))
        yaw = math.degrees(math.atan2(-rmat[2, 0], sy))
        roll = math.degrees(math.atan2(rmat[1, 0], rmat[0, 0]))
    else:
        pitch = -math.degrees(math.atan2(-rmat[1, 2], rmat[1, 1]))
        yaw = math.degrees(math.atan2(-rmat[2, 0], sy))
        roll = 0.0

    return (
        round(max(-60.0, min(60.0, pitch)), 1),
        round(max(-60.0, min(60.0, yaw)), 1),
        round(max(-45.0, min(45.0, roll)), 1),
    )


def extract_geometric_features(
    landmarks: np.ndarray,
    frame_w: int,
    frame_h: int,
) -> GeometricFeatures:
    """从 106 关键点提取完整几何微动作与疲劳特征（尺度+歪头不变，抗远近与侧倾变化）。"""
    left_ear = compute_ear(landmarks, LEFT_EYE_6, LEFT_EYE_CENTER_VERT)
    right_ear = compute_ear(landmarks, RIGHT_EYE_6, RIGHT_EYE_CENTER_VERT)
    ear = 0.5 * (left_ear + right_ear)
    mar = compute_mar(landmarks)

    # 两眼中心向量构成人脸局部坐标系（消除远近缩放与歪头 Roll 偏差）
    left_eye_center = np.mean([landmarks[i] for i in LEFT_EYE_6], axis=0)
    right_eye_center = np.mean([landmarks[i] for i in RIGHT_EYE_6], axis=0)
    eye_vec = right_eye_center - left_eye_center
    iod = max(8.0, float(np.linalg.norm(eye_vec)))
    # 局部向下单位向量 u_down（图像坐标系 x 右 y 下）
    u_right = eye_vec / iod
    u_down = np.array([-u_right[1], u_right[0]], dtype=np.float32)

    # AU4 皱眉特征 1：左右眉头距离 / 眼距（皱眉时显著变小）
    brow_inner_dist = _dist(landmarks[LEFT_BROW_5[-1]], landmarks[RIGHT_BROW_5[0]]) / iod

    # AU4 / AU1-2 特征 2：眉毛中段到眼睛中心的局部法向高度 / 眼距（歪头不变）
    left_brow_center = np.mean([landmarks[i] for i in LEFT_BROW_5], axis=0)
    right_brow_center = np.mean([landmarks[i] for i in RIGHT_BROW_5], axis=0)
    left_h = abs(float(np.dot(left_eye_center - left_brow_center, u_down)))
    right_h = abs(float(np.dot(right_eye_center - right_brow_center, u_down)))
    brow_eye_height = 0.5 * (left_h + right_h) / iod

    # AU23/24 抿唇特征：上下外唇厚度 / 嘴宽（紧张抿唇时显著变薄）
    mouth_width = max(4.0, _dist(landmarks[MOUTH_LEFT_CORNER], landmarks[MOUTH_RIGHT_CORNER]))
    lip_h = (
        _dist(landmarks[MOUTH_UPPER_OUTER[0]], landmarks[MOUTH_LOWER_OUTER[0]])
        + _dist(landmarks[MOUTH_UPPER_OUTER[1]], landmarks[MOUTH_LOWER_OUTER[1]])
        + _dist(landmarks[MOUTH_UPPER_OUTER[2]], landmarks[MOUTH_LOWER_OUTER[2]])
    ) / 3.0
    lip_thickness = lip_h / mouth_width

    # AU12 微笑特征：嘴角相对嘴唇中心沿人脸局部上方的抬升度（歪头不变）
    mouth_center = 0.5 * (landmarks[MOUTH_UPPER_OUTER[1]] + landmarks[MOUTH_LOWER_OUTER[1]])
    corners_mid = 0.5 * (landmarks[MOUTH_LEFT_CORNER] + landmarks[MOUTH_RIGHT_CORNER])
    mouth_corner_lift = float(np.dot(mouth_center - corners_mid, u_down)) / iod

    pitch, yaw, roll = estimate_head_pose(landmarks, frame_w, frame_h)

    return GeometricFeatures(
        ear=round(ear, 4),
        mar=round(mar, 4),
        brow_inner_dist=round(brow_inner_dist, 4),
        brow_eye_height=round(brow_eye_height, 4),
        lip_thickness=round(lip_thickness, 4),
        mouth_corner_lift=round(mouth_corner_lift, 4),
        head_pitch=pitch,
        head_yaw=yaw,
        head_roll=roll,
        iod=round(iod, 2),
    )
