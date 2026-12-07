"""RDK X5 原生 MIPI 摄像头采集源：基于地瓜官方 hobot_vio.libsrcampy 硬件通道。

针对 RDK X5 实机稳定性的三项加固：
1. 优先启用传感器原生同分辨率模式（如 imx219 640x480@30fps），大幅降低 MIPI CSI-2 排线高频误码并保持 4:3 原生比例，不支持该模式的传感器自动回退 VSE 硬件缩放；
2. 优先使用 libsrcampy 原生 video_index=-1 全槽位扫描，避免先开空槽位触发 hbn_vflow_stop(-11) 污染硬件通道，且与 30 FPS 主循环同频直取避免 libsrcampy C++ 阻塞抢占 GIL；
3. 内置断流看门狗自愈：若排线轻微触碰或瞬时干扰导致 get_img 超时返回空，自动执行 close_cam + open_cam 复位硬件通道，秒级恢复出流，绝不永久卡死。
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any

import cv2
import numpy as np

from src.capture.base import FrameSource

logger = logging.getLogger(__name__)

CONSECUTIVE_FAILS_BEFORE_RESET = 2


def _import_srcampy() -> Any:
    """按官方兼容顺序导入 RDK X5 MIPI 硬件采集库。"""
    try:
        from hobot_vio import libsrcampy

        return libsrcampy
    except ImportError:
        from hobot_vio_rdkx5 import libsrcampy  # type: ignore[import-not-found]

        return libsrcampy


class MipiFrameSource(FrameSource):
    """通过 RDK X5 硬件 ISP/VSE 直接读取 MIPI 摄像头 NV12 帧并内置断流自愈重连。"""

    def __init__(
        self,
        video_index: int = -1,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        sensor_width: int = 1632,
        sensor_height: int = 1232,
        reset_settle_seconds: float = 0.30,
    ) -> None:
        self._requested_index = video_index
        self._active_index: int | None = None
        self._sensor_mode = "超采模式"
        self._width = width
        self._height = height
        self._fps = fps
        self._sensor_width = sensor_width
        self._sensor_height = sensor_height
        self._reset_settle_seconds = max(0.0, reset_settle_seconds)

        self._srcampy: Any = None
        self._cam: Any = None
        self._lock = threading.Lock()
        self._opened = False
        self._consecutive_fails = 0
        self._recover_count = 0

    @property
    def source_name(self) -> str:
        if self._active_index is None or self._active_index < 0:
            slot = "自动锁定"
        else:
            slot = f"CAM{self._active_index}"
        return f"MIPI 硬件摄像头 ({slot})"

    @property
    def recover_count(self) -> int:
        """累计触发自动硬件重连恢复的次数（用于测试与运行诊断）。"""
        return self._recover_count

    def _candidate_indices(self) -> list[int]:
        if self._requested_index >= 0:
            return [self._requested_index]
        order: list[int] = []
        if self._active_index is not None:
            order.append(self._active_index)
        for idx in (-1, 1, 0):
            if idx not in order:
                order.append(idx)
        return order

    def _try_open_single_slot(self, srcampy: Any, vid: int) -> tuple[Any | None, int, str]:
        """按优先级尝试传感器采集档位：指定超采档(1632x1232) -> 输出同尺寸原生档 -> VSE自适应缩放。"""
        raw_candidates: list[tuple[int, int, str]] = []
        if self._sensor_width > 0 and self._sensor_height > 0:
            tag = (
                "超采稳态模式"
                if (self._sensor_width, self._sensor_height) != (self._width, self._height)
                else "原生模式"
            )
            raw_candidates.append(
                (
                    self._sensor_height,
                    self._sensor_width,
                    f"{self._sensor_width}x{self._sensor_height}{tag}",
                )
            )
        if (self._height, self._width) not in {(h, w) for h, w, _ in raw_candidates}:
            raw_candidates.append(
                (self._height, self._width, f"{self._width}x{self._height}原生模式")
            )

        for raw_h, raw_w, mode_label in raw_candidates:
            cam_raw = srcampy.Camera()
            try:
                ret = cam_raw.open_cam(
                    0,
                    vid,
                    self._fps,
                    self._width,
                    self._height,
                    raw_h,
                    raw_w,
                )
                if ret == 0:
                    return cam_raw, 0, mode_label
            except TypeError:
                try:
                    cam_raw.close_cam()
                except Exception:
                    pass
                break

            try:
                cam_raw.close_cam()
            except Exception:
                pass

        cam_auto = srcampy.Camera()
        ret = cam_auto.open_cam(0, vid, self._fps, self._width, self._height)
        if ret == 0:
            return cam_auto, 0, "VSE硬件缩放模式"

        try:
            cam_auto.close_cam()
        except Exception:
            pass
        return None, ret, ""

    def _open_hw_locked(self) -> None:
        srcampy = self._srcampy or _import_srcampy()
        self._srcampy = srcampy
        candidates = self._candidate_indices()

        last_ret = -1
        for vid in candidates:
            cam, ret, mode_desc = self._try_open_single_slot(srcampy, vid)
            if cam is not None and ret == 0:
                self._cam = cam
                self._active_index = vid
                self._sensor_mode = mode_desc
                self._consecutive_fails = 0
                logger.info(
                    "已打开 RDK X5 MIPI 摄像头 | slot=%s | %dx%d@%dfps (%s)",
                    "auto" if vid < 0 else str(vid),
                    self._width,
                    self._height,
                    self._fps,
                    mode_desc,
                )
                return
            last_ret = ret

        raise RuntimeError(
            f"未在 MIPI 接口（尝试槽位 {candidates}，返回码 {last_ret}）检测到摄像头传感器，"
            "请确认已断电插紧 MIPI 排线且金手指方向正确。"
        )

    def _close_hw_locked(self) -> None:
        if self._cam is not None:
            try:
                self._cam.close_cam()
            except Exception as exc:
                logger.warning("关闭 MIPI 摄像头底层句柄时出现异常: %s", exc)
            finally:
                self._cam = None

    def open(self) -> None:
        with self._lock:
            if self._opened and self._cam is not None:
                return
            self._open_hw_locked()
            self._opened = True

    def _recover_locked(self) -> bool:
        """关闭卡死的 VIO 流并在短暂硬件释放间隔后重新打开。"""
        self._close_hw_locked()
        if self._reset_settle_seconds > 0:
            time.sleep(self._reset_settle_seconds)
        try:
            self._open_hw_locked()
            self._recover_count += 1
            logger.info("MIPI 摄像头硬件通道自愈重连成功（累计恢复 %d 次）。", self._recover_count)
            return True
        except Exception as exc:
            logger.warning("MIPI 自动重连暂未成功，将在下次读帧继续重试: %s", exc)
            return False

    def _decode_nv12(self, raw: bytes) -> np.ndarray | None:
        expected_size = self._width * self._height * 3 // 2
        if len(raw) < expected_size:
            return None
        nv12_2d = np.frombuffer(raw, dtype=np.uint8, count=expected_size).reshape(
            (self._height * 3 // 2, self._width)
        )
        return cv2.cvtColor(nv12_2d, cv2.COLOR_YUV2BGR_NV12)

    def read(self) -> tuple[bool, np.ndarray | None]:
        with self._lock:
            if not self._opened:
                return False, None

            raw = self._cam.get_img(2, self._width, self._height) if self._cam is not None else None
            if raw:
                bgr = self._decode_nv12(raw)
                if bgr is not None:
                    self._consecutive_fails = 0
                    return True, bgr

            self._consecutive_fails += 1
            if self._consecutive_fails >= CONSECUTIVE_FAILS_BEFORE_RESET:
                logger.warning(
                    "MIPI 连续 %d 次取帧超时，正在自动重置硬件通道自愈重连...",
                    self._consecutive_fails,
                )
                self._consecutive_fails = 0
                if self._recover_locked() and self._cam is not None:
                    retry_raw = self._cam.get_img(2, self._width, self._height)
                    if retry_raw:
                        bgr = self._decode_nv12(retry_raw)
                        if bgr is not None:
                            return True, bgr

            return False, None

    def close(self) -> None:
        with self._lock:
            was_open = self._cam is not None or self._opened
            self._close_hw_locked()
            self._opened = False
            self._consecutive_fails = 0
        if was_open:
            logger.info("已释放 MIPI 摄像头资源。")
