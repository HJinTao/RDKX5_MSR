#!/usr/bin/env bash
# 多表情测试视频演示包快捷脚本（视频保存在 data/demo_videos/，不提交 Git）
# 用法：
#   ./scripts/demo_video.sh               # 查看当前已有的本地演示视频
#   ./scripts/demo_video.sh record [名称]  # 按 5 段语音/文字提示录制 24 秒多表情演示视频
#   ./scripts/demo_video.sh check         # 用真实推理模型抽检视频的人脸与表情识别效果

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${PROJECT_ROOT}/.venv/bin/python"

if [[ ! -x "${PYTHON_BIN}" ]]; then
  PYTHON_BIN="python3"
fi

ACTION="${1:-list}"
shift || true

case "${ACTION}" in
  record)
    NAME="${1:-01_multi_expression_demo.mp4}"
    exec "${PYTHON_BIN}" "${SCRIPT_DIR}/record_demo_video.py" record --name "${NAME}"
    ;;
  list|check)
    exec "${PYTHON_BIN}" "${SCRIPT_DIR}/record_demo_video.py" "${ACTION}" "$@"
    ;;
  -h|--help)
    sed -n '2,6p' "$0"
    ;;
  *)
    echo "未知操作: ${ACTION}" >&2
    echo "用法: $0 {list|record [文件名]|check}" >&2
    exit 1
    ;;
esac
