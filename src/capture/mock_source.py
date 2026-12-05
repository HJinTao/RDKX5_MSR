"""模拟视频采集源：无摄像头或板子未开机时生成柔和动态的人脸演示画面。"""

from __future__ import annotations

import math
import time
from collections.abc import Callable

import cv2
import numpy as np

from src.capture.base import FrameSource


class MockFrameSource(FrameSource):
    """生成带动态微表情特征线条的演示视频流，便于 Mac 本地与无摄像头演示。"""

    def __init__(
        self,
        width: int = 640,
        height: int = 480,
        fps: int = 20,
        emotion_provider: Callable[[], str] | None = None,
    ) -> None:
        self._width = width
        self._height = height
        self._fps = max(1, fps)
        self._emotion_provider = emotion_provider
        self._opened = False
        self._frame_idx = 0
        self._start_ts = time.monotonic()

    @property
    def source_name(self) -> str:
        return "模拟演示画面 (Mock)"

    def open(self) -> None:
        self._opened = True
        self._start_ts = time.monotonic()

    def read(self) -> tuple[bool, np.ndarray | None]:
        if not self._opened:
            return False, None

        t = time.monotonic() - self._start_ts
        self._frame_idx += 1
        emotion = self._emotion_provider() if self._emotion_provider else "calm"

        frame = self._render_synthetic_frame(t, emotion)
        return True, frame

    def close(self) -> None:
        self._opened = False

    def _render_synthetic_frame(self, t: float, emotion: str) -> np.ndarray:
        h, w = self._height, self._width
        # 深青墨绿渐变的养生检测底图（BGR）
        y_grad = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
        bg_b = (36 + 18 * (1.0 - y_grad)).astype(np.uint8)
        bg_g = (44 + 26 * (1.0 - y_grad)).astype(np.uint8)
        bg_r = (28 + 14 * (1.0 - y_grad)).astype(np.uint8)
        frame = np.dstack(
            [
                np.repeat(bg_b, w, axis=1),
                np.repeat(bg_g, w, axis=1),
                np.repeat(bg_r, w, axis=1),
            ]
        )

        cx, cy = w // 2, int(h * 0.50)

        # 细微参考网格
        grid_color = (52, 66, 52)
        for gx in range(40, w, 40):
            cv2.line(frame, (gx, 0), (gx, h), grid_color, 1)
        for gy in range(40, h, 40):
            cv2.line(frame, (0, gy), (w, gy), grid_color, 1)

        # 呼吸律动扫描圆环
        pulse = int(6 * math.sin(t * 2.0))
        cv2.circle(frame, (cx, cy), 148 + pulse, (78, 128, 102), 1, cv2.LINE_AA)
        cv2.circle(frame, (cx, cy), 178 - pulse // 2, (58, 96, 78), 1, cv2.LINE_AA)

        # 模拟人物轻微呼吸晃动
        dx = int(4 * math.sin(t * 1.1))
        dy = int(3 * math.cos(t * 1.6))
        fcx, fcy = cx + dx, cy + dy

        # 肩颈轮廓
        cv2.ellipse(
            frame,
            (fcx, fcy + 165),
            (132, 72),
            0,
            180,
            360,
            (92, 124, 108),
            2,
            cv2.LINE_AA,
        )

        # 面部椭圆轮廓与柔和填充
        cv2.ellipse(frame, (fcx, fcy), (82, 106), 0, 0, 360, (66, 86, 74), -1, cv2.LINE_AA)
        cv2.ellipse(frame, (fcx, fcy), (82, 106), 0, 0, 360, (152, 206, 174), 2, cv2.LINE_AA)

        # 根据当前情绪微调眉眼与嘴型
        blink = 1.0
        if emotion == "fatigued":
            blink = 0.35 + 0.2 * abs(math.sin(t * 1.2))
        elif int(t * 10) % 45 in (0, 1):
            blink = 0.12

        brow_tilt = 0
        brow_offset_y = 0
        mouth_curve = 6
        if emotion == "happy":
            brow_offset_y = -4
            mouth_curve = 18
        elif emotion == "tense":
            brow_tilt = 8
            brow_offset_y = 5
            mouth_curve = -4
        elif emotion == "anxious":
            brow_tilt = -6
            brow_offset_y = -2
            mouth_curve = -10
        elif emotion == "fatigued":
            brow_offset_y = 4
            mouth_curve = -2
        elif emotion == "surprised":
            brow_offset_y = -10
            mouth_curve = 0

        # 眉毛（微表情重点观察区）
        eye_dx = 30
        brow_y = fcy - 34 + brow_offset_y
        cv2.line(
            frame,
            (fcx - eye_dx - 16, brow_y - brow_tilt // 2),
            (fcx - eye_dx + 14, brow_y + brow_tilt),
            (196, 234, 212),
            3,
            cv2.LINE_AA,
        )
        cv2.line(
            frame,
            (fcx + eye_dx - 14, brow_y + brow_tilt),
            (fcx + eye_dx + 16, brow_y - brow_tilt // 2),
            (196, 234, 212),
            3,
            cv2.LINE_AA,
        )

        # 眼睛（含眨眼与疲劳眼睑变化）
        eye_y = fcy - 14
        eye_ry = max(2, int(9 * blink))
        for side in (-1, 1):
            ex = fcx + side * eye_dx
            cv2.ellipse(
                frame, (ex, eye_y), (14, eye_ry), 0, 0, 360, (214, 242, 224), 2, cv2.LINE_AA
            )
            if eye_ry >= 4:
                cv2.circle(frame, (ex, eye_y), 4, (130, 214, 178), -1, cv2.LINE_AA)

        # 鼻梁中心参考点
        cv2.line(frame, (fcx, fcy - 6), (fcx, fcy + 16), (126, 172, 148), 1, cv2.LINE_AA)

        # 嘴部曲线
        mouth_y = fcy + 44
        if emotion == "surprised":
            cv2.ellipse(frame, (fcx, mouth_y), (12, 14), 0, 0, 360, (196, 234, 212), 2, cv2.LINE_AA)
        else:
            pts = np.array(
                [
                    [fcx - 26, mouth_y],
                    [fcx - 10, mouth_y + mouth_curve // 2],
                    [fcx, mouth_y + mouth_curve],
                    [fcx + 10, mouth_y + mouth_curve // 2],
                    [fcx + 26, mouth_y],
                ],
                dtype=np.int32,
            )
            cv2.polylines(frame, [pts], False, (196, 234, 212), 2, cv2.LINE_AA)

        # 关键点微动作高亮小点（体现微表情关键区域追踪）
        landmarks = [
            (fcx - eye_dx, brow_y),
            (fcx + eye_dx, brow_y),
            (fcx, brow_y + 4),
            (fcx - eye_dx, eye_y),
            (fcx + eye_dx, eye_y),
            (fcx - 26, mouth_y),
            (fcx + 26, mouth_y),
        ]
        for lx, ly in landmarks:
            cv2.circle(frame, (lx, ly), 2, (118, 232, 190), -1, cv2.LINE_AA)

        return frame
