"""将 ONNX 模型固化为静态 Shape 并降级对齐到 RDK X5 OpenExplorer 支持的 Opset 11。"""

from __future__ import annotations

import argparse
from pathlib import Path

import onnx
from onnx import version_converter


def _ensure_opset_11(model: onnx.ModelProto, name: str) -> onnx.ModelProto:
    """确保模型满足 OpenExplorer bayes-e 工具链最高 opset 11 要求。"""
    current_opset = max(
        (imp.version for imp in model.opset_import if imp.domain in {"", "ai.onnx"}), default=11
    )
    if current_opset <= 11:
        return model

    try:
        converted = version_converter.convert_version(model, 11)
        print(f"  [opset] {name}: {current_opset} -> 11 (via version_converter)")
        return converted
    except Exception as exc:
        print(f"  [opset] {name}: version_converter 回退手动降级 ({exc})")
        for imp in model.opset_import:
            if imp.domain in {"", "ai.onnx"} and imp.version > 11:
                imp.version = 11
        if model.ir_version > 6:
            model.ir_version = 6
        return model


def freeze_input_shape(src_path: Path, dst_path: Path, shape: list[int]) -> None:
    """将 ONNX 模型固化为静态维度与 Opset 11 并保存。"""
    model = onnx.load(str(src_path))
    model = _ensure_opset_11(model, src_path.name)

    inp = model.graph.input[0]
    dims = inp.type.tensor_type.shape.dim
    for idx, target in enumerate(shape):
        if idx < len(dims):
            dims[idx].ClearField("dim_param")
            dims[idx].dim_value = int(target)

    # 清理输出端动态 batch 符号（常见于 enet_b0_8_va_mtl）
    for out in model.graph.output:
        out_dims = out.type.tensor_type.shape.dim
        if out_dims and out_dims[0].dim_param:
            out_dims[0].ClearField("dim_param")
            out_dims[0].dim_value = int(shape[0])

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(dst_path))
    print(f"[OK] {src_path.name} -> {dst_path} (static shape={shape})")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="固化三路 ONNX 模型静态 Shape 与 Opset 11 供 hb_mapper 使用"
    )
    parser.add_argument("--src-dir", type=Path, default=Path("../../models"))
    parser.add_argument("--dst-dir", type=Path, default=Path("./static_onnx"))
    parser.add_argument("--det-size", type=int, default=640, choices=(320, 640))
    args = parser.parse_args()

    specs = [
        ("det_500m.onnx", [1, 3, args.det_size, args.det_size]),
        ("2d106det.onnx", [1, 3, 192, 192]),
        ("enet_b0_8_va_mtl.onnx", [1, 3, 224, 224]),
    ]
    for name, shape in specs:
        src = args.src_dir / name
        if not src.exists():
            raise FileNotFoundError(f"找不到源模型: {src}，请先下载 ONNX 模型。")
        freeze_input_shape(src, args.dst_dir / name, shape)


if __name__ == "__main__":
    main()
