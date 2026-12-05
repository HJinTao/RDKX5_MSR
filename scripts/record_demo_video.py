"""多表情测试视频演示包录制与校验工具（产物存于 data/demo_videos/，不入 Git 仓库）。"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.capture.factory import create_frame_source  # noqa: E402
from src.common.config import CaptureConfig, load_config  # noqa: E402
from src.runtime.factory import create_inference_backend  # noqa: E402

# 24 秒标准答辩演示动作引导脚本：(起始秒, 结束秒, 动作提示)
DEMO_TIMELINE: tuple[tuple[int, int, str], ...] = (
    (0, 4, "阶段 1/5：请自然放松直视镜头（完成 3 秒个人静息基线校准）"),
    (4, 9, "阶段 2/5：请自然微笑（展示「愉悦舒展」与高活力指数）"),
    (9, 14, "阶段 3/5：请轻轻皱眉思考（展示「AU4 眉心紧锁」与微表情捕获）"),
    (14, 20, "阶段 4/5：请缓慢张嘴打个哈欠并闭眼半秒（展示「疲劳预警」）"),
    (20, 24, "阶段 5/5：请深呼吸恢复自然平和（展示「身心平衡恢复」）"),
)


def _prompt_for_second(elapsed: float) -> str:
    for start_s, end_s, tip in DEMO_TIMELINE:
        if start_s <= elapsed < end_s:
            return tip
    return DEMO_TIMELINE[-1][2]


def cmd_list(demo_dir: Path) -> int:
    """列出并检查已有演示视频。"""
    demo_dir.mkdir(parents=True, exist_ok=True)
    videos = sorted(
        p
        for p in demo_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".mp4", ".mov", ".avi"}
    )
    if not videos:
        print(f"[提示] {demo_dir} 目录当前为空。")
        print("可执行 './scripts/demo_video.sh record' 录制一段 24 秒多表情演示视频。")
        return 0

    print(f"已发现 {len(videos)} 个本地演示视频（目录：{demo_dir}）：")
    for vid in videos:
        cap = cv2.VideoCapture(str(vid))
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        dur = frames / max(fps, 1.0)
        size_mb = vid.stat().st_size / (1024 * 1024)
        print(f"  - {vid.name} | {w}x{h} @ {fps:.1f}fps | 约 {dur:.1f}s | {size_mb:.2f} MB")
    return 0


def cmd_record(demo_dir: Path, filename: str, duration: int, camera_id: int, headless: bool) -> int:
    """引导式录制一段多表情演示视频。"""
    demo_dir.mkdir(parents=True, exist_ok=True)
    if not filename.lower().endswith(".mp4"):
        filename = f"{filename}.mp4"
    out_path = demo_dir / filename

    cap_cfg = CaptureConfig(
        source_type="auto",
        device_id=camera_id,
        width=640,
        height=480,
        fps=25,
    )
    source = create_frame_source(cap_cfg)
    if "Mock" in source.source_name:
        source.close()
        print("[错误] 未检测到可用摄像头（MIPI/USB），无法录制真实人脸演示视频。", file=sys.stderr)
        return 1

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, 25.0, (640, 480))
    if not writer.isOpened():
        source.close()
        print(f"[错误] 无法创建视频文件: {out_path}", file=sys.stderr)
        return 1

    show_gui = not headless and (sys.platform == "darwin" or bool(os.getenv("DISPLAY")))
    print(f"准备使用 [{source.source_name}] 录制 {duration} 秒多表情演示视频 -> {out_path}")
    for sec in (3, 2, 1):
        print(f"  倒计时 {sec} 秒，请正对摄像头...")
        time.sleep(1.0)

    start_ts = time.perf_counter()
    last_stage = ""
    frame_count = 0
    frame_interval = 1.0 / 25.0

    try:
        while True:
            tick = time.perf_counter()
            elapsed = tick - start_ts
            if elapsed >= duration:
                break

            ok, frame = source.read()
            if not ok or frame is None:
                time.sleep(0.02)
                continue

            if frame.shape[1] != 640 or frame.shape[0] != 480:
                frame = cv2.resize(frame, (640, 480), interpolation=cv2.INTER_AREA)

            # 写入干净无遮挡的原始画面，供演示时由真实 BPU/ONNX 实时推理叠加
            writer.write(frame)
            frame_count += 1

            stage_tip = _prompt_for_second(elapsed)
            if stage_tip != last_stage:
                last_stage = stage_tip
                print(f"\n[{elapsed:4.1f}s / {duration}s] {stage_tip}")

            if show_gui:
                preview = frame.copy()
                remain = max(0.0, duration - elapsed)
                cv2.rectangle(preview, (0, 0), (640, 38), (18, 20, 22), -1)
                cv2.putText(
                    preview,
                    f"REC {elapsed:4.1f}s / {duration}s (remain {remain:4.1f}s) - Press Q to finish",
                    (14, 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.52,
                    (120, 230, 170),
                    1,
                    cv2.LINE_AA,
                )
                cv2.imshow("RDK Wellness Demo Recorder", preview)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    print("\n已提前结束录制。")
                    break

            spent = time.perf_counter() - tick
            if frame_interval - spent > 0:
                time.sleep(frame_interval - spent)
    finally:
        writer.release()
        source.close()
        if show_gui:
            cv2.destroyAllWindows()

    print(f"\n[录制完成] 共写入 {frame_count} 帧 -> {out_path}")
    print(
        "现在可在网页顶部点击「演示视频」一键回放；若需推到板端请执行：./scripts/sync.sh --with-demos"
    )
    return 0


def cmd_check(demo_dir: Path) -> int:
    """使用当前推理后端（BPU / ONNX）对演示视频包做快速离线验证。"""
    cfg = load_config()
    videos = (
        sorted(
            p
            for p in demo_dir.iterdir()
            if p.is_file() and p.suffix.lower() in {".mp4", ".mov", ".avi"}
        )
        if demo_dir.is_dir()
        else []
    )
    if not videos:
        print(f"[提示] {demo_dir} 下暂无演示视频可校验。")
        return 0

    backend = create_inference_backend(cfg.runtime)
    print(f"使用推理后端 [{backend.backend_name}] 校验 {len(videos)} 个视频...")
    try:
        for vid in videos:
            backend.reset_calibration()
            cap = cv2.VideoCapture(str(vid))
            total = 0
            detected = 0
            emotions: set[str] = set()
            while total < 150:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                total += 1
                if total % 3 != 0:
                    continue
                res = backend.infer(cv2.resize(frame, (640, 480)))
                if res.face_detected:
                    detected += 1
                    emotions.add(res.dominant_emotion)
            cap.release()
            sampled = max(1, total // 3)
            rate = (detected / sampled) * 100.0
            emo_str = ", ".join(sorted(emotions)) if emotions else "无"
            print(f"  - {vid.name}: 抽检人脸检出率 {rate:.1f}% | 触发状态: [{emo_str}]")
    finally:
        backend.close()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="多表情测试视频演示包录制与校验工具")
    sub = parser.add_subparsers(dest="action")

    sub.add_parser("list", help="列出 data/demo_videos/ 下的演示视频")
    sub.add_parser("check", help="使用本地推理后端抽检演示视频可识别性")

    rec = sub.add_parser("record", help="按 5 阶段表情引导录制 24 秒演示视频")
    rec.add_argument("--name", default="01_multi_expression_demo.mp4", help="保存文件名")
    rec.add_argument("--duration", type=int, default=24, help="录制时长（秒）")
    rec.add_argument("--camera-id", type=int, default=0, help="摄像头编号（默认 0）")
    rec.add_argument("--headless", action="store_true", help="无窗口终端模式录制")

    args = parser.parse_args()
    cfg = load_config()
    raw_dir = Path(cfg.capture.demo_video_dir)
    demo_dir = raw_dir if raw_dir.is_absolute() else (PROJECT_ROOT / raw_dir)

    action = args.action or "list"
    if action == "record":
        return cmd_record(demo_dir, args.name, args.duration, args.camera_id, args.headless)
    if action == "check":
        return cmd_check(demo_dir)
    return cmd_list(demo_dir)


if __name__ == "__main__":
    raise SystemExit(main())
