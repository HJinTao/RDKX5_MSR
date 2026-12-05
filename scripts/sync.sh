#!/usr/bin/env bash
# 一键单向同步 Mac 本地代码与配置到 RDK X5（sunrise@rdk）
# 用法：
#   ./scripts/sync.sh               # 常规同步（跳过大体积模型权重、日志、训练目录）
#   ./scripts/sync.sh --dry-run     # 预演模式（只打印变更，不实际写入板子）
#   ./scripts/sync.sh --with-models # 连同 models/ 下的模型权重一起同步

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

REMOTE_HOST="${RDK_HOST:-rdk}"
REMOTE_DIR="${RDK_REMOTE_DIR:-~/rdkx5_project}"

DRY_RUN=false
WITH_MODELS=false

for arg in "$@"; do
  case "$arg" in
    --dry-run|-n)
      DRY_RUN=true
      ;;
    --with-models)
      WITH_MODELS=true
      ;;
    -h|--help)
      sed -n '2,6p' "$0"
      exit 0
      ;;
    *)
      echo "未知参数: $arg" >&2
      echo "可用参数: --dry-run | --with-models | --help" >&2
      exit 1
      ;;
  esac
done

RSYNC_ARGS=(
  -avz
  --delete
  --human-readable
  --exclude=".git/"
  --exclude=".venv/"
  --exclude="venv/"
  --exclude="__pycache__/"
  --exclude="*.pyc"
  --exclude=".pytest_cache/"
  --exclude=".ruff_cache/"
  --exclude=".DS_Store"
  --exclude=".env"
  --exclude="configs/local.yaml"
  --exclude="logs/"
  --exclude="data/"
  --exclude="datasets/"
  --exclude="training/"
  --exclude="frontend/"
  --exclude=".impeccable/"
)

if [[ "$WITH_MODELS" == false ]]; then
  RSYNC_ARGS+=(
    --exclude="*.bin"
    --exclude="*.onnx"
    --exclude="*.pt"
    --exclude="*.pth"
    --exclude="*.ckpt"
  )
fi

if [[ "$DRY_RUN" == true ]]; then
  RSYNC_ARGS+=(--dry-run)
  echo "[预演模式] 以下文件将会同步到 ${REMOTE_HOST}:${REMOTE_DIR}："
else
  echo "[开始同步] ${PROJECT_ROOT}/ -> ${REMOTE_HOST}:${REMOTE_DIR}/"
  ssh -o ConnectTimeout=5 "${REMOTE_HOST}" "mkdir -p ${REMOTE_DIR}"
fi

rsync "${RSYNC_ARGS[@]}" "${PROJECT_ROOT}/" "${REMOTE_HOST}:${REMOTE_DIR}/"

if [[ "$DRY_RUN" == true ]]; then
  echo "[预演结束] 未对板端做任何实际修改。"
else
  echo "[同步完成] 可执行 'ssh ${REMOTE_HOST}' 登录板子运行程序。"
fi
