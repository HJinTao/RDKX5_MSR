#!/usr/bin/env bash
# 一键单向同步 Mac 本地代码、前端静态产物与配置到 RDK X5（sunrise@rdk）
# 用法：
#   ./scripts/sync.sh               # 常规同步（检测前端变更自动打包，跳过模型与视频）
#   ./scripts/sync.sh --dry-run     # 预演模式（只打印变更，不打包也不写入板子）
#   ./scripts/sync.sh --with-models # 连同 models/ 下的模型权重一起同步
#   ./scripts/sync.sh --with-demos  # 连同 data/demo_videos/ 下的演示视频包一起同步
#   ./scripts/sync.sh --skip-web    # 跳过前端自动检测与打包

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

REMOTE_HOST="${RDK_HOST:-rdk}"
REMOTE_DIR="${RDK_REMOTE_DIR:-~/rdkx5_project}"

DRY_RUN=false
WITH_MODELS=false
WITH_DEMOS=false
SKIP_WEB=false

for arg in "$@"; do
  case "$arg" in
    --dry-run|-n)
      DRY_RUN=true
      ;;
    --with-models)
      WITH_MODELS=true
      ;;
    --with-demos)
      WITH_DEMOS=true
      ;;
    --skip-web)
      SKIP_WEB=true
      ;;
    -h|--help)
      sed -n '2,8p' "$0"
      exit 0
      ;;
    *)
      echo "未知参数: $arg" >&2
      echo "可用参数: --dry-run | --with-models | --with-demos | --skip-web | --help" >&2
      exit 1
      ;;
  esac
done

# 智能前端打包：dist 缺失或 frontend 源码比 dist 新时自动在 Mac 打包
ensure_frontend_dist() {
  local dist_index="${PROJECT_ROOT}/src/web/static/dist/index.html"
  local fe_dir="${PROJECT_ROOT}/frontend"
  if [[ ! -d "${fe_dir}" ]]; then
    return 0
  fi

  local need_build=false
  if [[ ! -f "${dist_index}" ]]; then
    need_build=true
  elif find "${fe_dir}/src" "${fe_dir}/public" "${fe_dir}/index.html" "${fe_dir}/package.json" "${fe_dir}/vite.config.ts" \
       -type f -newer "${dist_index}" 2>/dev/null | grep -q .; then
    need_build=true
  fi

  if [[ "${need_build}" == true ]]; then
    echo "[前端打包] 检测到前端源码更新或产物缺失，正在 Mac 本地执行 npm run build..."
    (cd "${fe_dir}" && npm run build)
  else
    echo "[前端打包] 前端静态产物已是最新，跳过打包。"
  fi
}

if [[ "${DRY_RUN}" == false && "${SKIP_WEB}" == false ]]; then
  ensure_frontend_dist
fi

# 自动合成轻量离线中文语音提示包（存于 data/tts_clips/，不入 Git）
ensure_tts_clips() {
  local py_bin="${PROJECT_ROOT}/.venv/bin/python"
  if [[ ! -x "${py_bin}" ]]; then
    py_bin="python3"
  fi
  if command -v "${py_bin}" >/dev/null 2>&1; then
    "${py_bin}" "${PROJECT_ROOT}/scripts/generate_tts_assets.py" || true
  fi
}

if [[ "${DRY_RUN}" == false ]]; then
  ensure_tts_clips
fi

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

TTS_SRC="${PROJECT_ROOT}/data/tts_clips/"
if [[ -d "${TTS_SRC}" ]]; then
  TTS_RSYNC=(-avz --delete --human-readable --exclude=".DS_Store")
  if [[ "${DRY_RUN}" == true ]]; then
    TTS_RSYNC+=(--dry-run)
  else
    ssh -o ConnectTimeout=5 "${REMOTE_HOST}" "mkdir -p ${REMOTE_DIR}/data/tts_clips"
  fi
  echo "[离线语音包同步] ${TTS_SRC} -> ${REMOTE_HOST}:${REMOTE_DIR}/data/tts_clips/"
  rsync "${TTS_RSYNC[@]}" "${TTS_SRC}" "${REMOTE_HOST}:${REMOTE_DIR}/data/tts_clips/"
fi

if [[ "${WITH_DEMOS}" == true ]]; then
  DEMO_SRC="${PROJECT_ROOT}/data/demo_videos/"
  if [[ -d "${DEMO_SRC}" ]]; then
    DEMO_RSYNC=(-avz --delete --human-readable --exclude=".DS_Store")
    if [[ "${DRY_RUN}" == true ]]; then
      DEMO_RSYNC+=(--dry-run)
    else
      ssh -o ConnectTimeout=5 "${REMOTE_HOST}" "mkdir -p ${REMOTE_DIR}/data/demo_videos"
    fi
    echo "[演示视频同步] ${DEMO_SRC} -> ${REMOTE_HOST}:${REMOTE_DIR}/data/demo_videos/"
    rsync "${DEMO_RSYNC[@]}" "${DEMO_SRC}" "${REMOTE_HOST}:${REMOTE_DIR}/data/demo_videos/"
  else
    echo "[提示] 本地尚未创建 data/demo_videos/，跳过演示视频同步。"
  fi
fi

if [[ "$DRY_RUN" == true ]]; then
  echo "[预演结束] 未对板端做任何实际修改。"
else
  echo "[同步完成] 可执行 './scripts/rdk_ctl.sh restart' 重启板端服务。"
fi
