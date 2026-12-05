#!/usr/bin/env bash
# 在 Ubuntu OpenExplorer CPU Docker 容器内一键转换全部 3 个 RDK X5 BPU (.bin) 模型
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

FORCE="${1:-}"

echo "=== Step 1/3: 固化 ONNX 动态维度为静态 Shape 与 Opset 11 ==="
python3 fix_onnx_static_shapes.py --src-dir ../../models --dst-dir ./static_onnx

if [ ! -d "./calib/det_640" ] || [ -z "$(ls -A ./calib/det_640 2>/dev/null)" ]; then
  echo "[错误] 尚未生成量化校准集 ./calib/。"
  echo "请先录制一段 10 秒包含放松/微笑/皱眉/闭眼/打哈欠的人像视频，执行："
  echo "  python3 prepare_calib_data.py --input /path/to/face_video.mp4"
  exit 1
fi

mkdir -p ./output_bins

convert_one() {
  local name="$1"
  local cfg="configs/${name}.yaml"
  local onnx_file="./static_onnx/${name}.onnx"
  local target_bin="./output_bins/${name}_bayes.bin"

  if [ -f "${target_bin}" ] && [ "${FORCE}" != "--force" ]; then
    echo ""
    echo "[SKIP] 已存在 ${target_bin}（如需重编请加 --force）"
    return 0
  fi

  echo ""
  echo "=== Step 2/3: 检查算子兼容性 (${name}) ==="
  hb_mapper checker --model-type onnx --march bayes-e --model "${onnx_file}"

  echo "=== Step 3/3: 量化编译生成 RDK X5 .bin (${name}) ==="
  hb_mapper makertbin --config "${cfg}" --model-type onnx

  local out_bin="./work_${name}/${name}_bayes.bin"
  cp -f "${out_bin}" "${target_bin}"
  echo "[OK] 已产出 ${target_bin}"
}

convert_one "det_500m"
convert_one "2d106det"
convert_one "enet_b0_8_va_mtl"

echo ""
echo "============================================"
echo "全部 3 个 RDK X5 BPU 模型转换完成！SHA256 清单："
sha256sum ./output_bins/*.bin
echo "请将 output_bins/*.bin 拷贝回 Mac 的 models/ 目录，然后执行 ./scripts/sync.sh --with-models"
