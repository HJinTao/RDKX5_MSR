"""ONNX (CPU) vs RDK X5 BPU (INT8) 精度保真度与推理提速对比验收脚本。

用法示例（在 RDK X5 或 Mac 上运行）：
  python -m training.bpu_convert.benchmark_compare --video demo_face.mp4 --frames 120
"""

from __future__ import annotations

import argparse
import statistics
from pathlib import Path

import cv2
import numpy as np

from src.common.config import RuntimeConfig
from src.common.models import CANONICAL_EMOTIONS
from src.runtime.bpu_backend import BpuInferenceBackend
from src.runtime.onnx_backend import OnnxInferenceBackend


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denom) if denom > 1e-9 else 1.0


def _run_pass(backend_name: str, frames: list[np.ndarray], model_dir: str) -> dict[str, object]:
    cfg = RuntimeConfig(
        backend=backend_name,
        model_dir=model_dir,
        det_interval=1,
        draw_landmarks=False,
    )
    backend = BpuInferenceBackend(cfg) if backend_name == "bpu" else OnnxInferenceBackend(cfg)
    backend.load()
    latencies: list[float] = []
    dominants: list[str] = []
    score_vecs: list[np.ndarray] = []
    detected = 0
    try:
        # 预热 3 帧
        for frame in frames[:3]:
            backend.infer(frame)
        for frame in frames:
            res = backend.infer(frame)
            latencies.append(res.inference_ms)
            if res.face_detected:
                detected += 1
            dominants.append(res.dominant_emotion)
            score_vecs.append(
                np.array(
                    [res.emotion_scores.get(k, 0.0) for k in CANONICAL_EMOTIONS], dtype=np.float32
                )
            )
    finally:
        backend.close()

    mean_ms = statistics.mean(latencies) if latencies else 0.0
    p95_ms = sorted(latencies)[int(len(latencies) * 0.95)] if latencies else 0.0
    return {
        "backend": backend_name,
        "frames": len(frames),
        "detected": detected,
        "mean_ms": mean_ms,
        "p95_ms": p95_ms,
        "fps": 1000.0 / max(0.1, mean_ms),
        "dominants": dominants,
        "score_vecs": score_vecs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="对比 ONNX 与 BPU 推理耗时与量化一致性")
    parser.add_argument("--video", type=Path, required=True, help="测试人像视频路径")
    parser.add_argument("--model-dir", type=str, default="models")
    parser.add_argument("--frames", type=int, default=100)
    args = parser.parse_args()

    cap = cv2.VideoCapture(str(args.video))
    frames: list[np.ndarray] = []
    while cap.isOpened() and len(frames) < args.frames:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(cv2.resize(frame, (640, 480)))
    cap.release()

    if not frames:
        raise RuntimeError(f"无法读取测试视频帧: {args.video}")

    onnx_res = _run_pass("onnx", frames, args.model_dir)
    print(
        f"[ONNX] frames={onnx_res['frames']} | detected={onnx_res['detected']} "
        f"| mean={onnx_res['mean_ms']:.2f}ms | p95={onnx_res['p95_ms']:.2f}ms | FPS={onnx_res['fps']:.1f}"
    )

    try:
        bpu_res = _run_pass("bpu", frames, args.model_dir)
    except Exception as exc:
        print(f"[提示] 当前环境未启用 BPU（{exc}），仅输出 ONNX 基准成绩。")
        return

    print(
        f"[BPU ] frames={bpu_res['frames']} | detected={bpu_res['detected']} "
        f"| mean={bpu_res['mean_ms']:.2f}ms | p95={bpu_res['p95_ms']:.2f}ms | FPS={bpu_res['fps']:.1f}"
    )

    speedup = float(onnx_res["mean_ms"]) / max(0.1, float(bpu_res["mean_ms"]))
    dom_o: list[str] = onnx_res["dominants"]  # type: ignore[assignment]
    dom_b: list[str] = bpu_res["dominants"]  # type: ignore[assignment]
    top1_agree = sum(1 for a, b in zip(dom_o, dom_b, strict=False) if a == b) / len(dom_o) * 100.0
    vecs_o: list[np.ndarray] = onnx_res["score_vecs"]  # type: ignore[assignment]
    vecs_b: list[np.ndarray] = bpu_res["score_vecs"]  # type: ignore[assignment]
    cos_mean = statistics.mean(_cosine_sim(a, b) for a, b in zip(vecs_o, vecs_b, strict=False))

    print("=== 验收对比结论 ===")
    print(f"BPU 加速比: {speedup:.2f}x（达标线 >= 5.0x）")
    print(f"Top-1 一致率: {top1_agree:.1f}%（量化掉点 <= 2.5%）")
    print(f"情绪向量余弦相似度: {cos_mean:.4f}（达标线 >= 0.98）")


if __name__ == "__main__":
    main()
