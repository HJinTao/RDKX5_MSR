"""从任意人像视频或照片目录自动生成 RDK X5 PTQ 量化所需的 3 份校准图片集。"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def _save_calib_triplet(frame: np.ndarray, idx: int, out_dir: Path, det_size: int) -> None:
    h, w = frame.shape[:2]
    # 1. SCRFD 640x640 letterbox 校准图
    scale = min(float(det_size) / max(1, w), float(det_size) / max(1, h))
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    canvas = np.zeros((det_size, det_size, 3), dtype=np.uint8)
    canvas[:nh, :nw] = cv2.resize(frame, (nw, nh))
    cv2.imwrite(str(out_dir / "det_640" / f"{idx:04d}.png"), canvas)

    # 2. 中心人脸区域裁剪供 192x192 与 224x224 量化校准（若已传入人脸图则直接缩放）
    side = min(h, w)
    y0 = max(0, (h - side) // 2)
    x0 = max(0, (w - side) // 2)
    crop = frame[y0 : y0 + side, x0 : x0 + side]
    cv2.imwrite(str(out_dir / "lmk_192" / f"{idx:04d}.png"), cv2.resize(crop, (192, 192)))
    cv2.imwrite(str(out_dir / "emo_224" / f"{idx:04d}.png"), cv2.resize(crop, (224, 224)))


def main() -> None:
    parser = argparse.ArgumentParser(description="生成 RDK X5 PTQ 校准集（建议 80~150 张人脸画面）")
    parser.add_argument("--input", type=Path, required=True, help="输入人像视频文件或图片目录")
    parser.add_argument("--out-dir", type=Path, default=Path("./calib"))
    parser.add_argument("--max-samples", type=int, default=100)
    parser.add_argument("--det-size", type=int, default=640)
    args = parser.parse_args()

    for sub in ("det_640", "lmk_192", "emo_224"):
        (args.out_dir / sub).mkdir(parents=True, exist_ok=True)

    count = 0
    if args.input.is_file():
        cap = cv2.VideoCapture(str(args.input))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 300
        step = max(1, total // args.max_samples)
        frame_idx = 0
        while cap.isOpened() and count < args.max_samples:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % step == 0:
                _save_calib_triplet(frame, count, args.out_dir, args.det_size)
                count += 1
            frame_idx += 1
        cap.release()
    elif args.input.is_dir():
        exts = {".jpg", ".jpeg", ".png", ".bmp"}
        files = sorted(p for p in args.input.iterdir() if p.suffix.lower() in exts)
        for p in files[: args.max_samples]:
            img = cv2.imread(str(p))
            if img is not None:
                _save_calib_triplet(img, count, args.out_dir, args.det_size)
                count += 1
    else:
        raise FileNotFoundError(f"输入路径不存在: {args.input}")

    print(f"[OK] 已生成 {count} 组量化校准图至 {args.out_dir}")


if __name__ == "__main__":
    main()
