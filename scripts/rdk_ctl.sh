#!/usr/bin/env bash
# 一键远程控制 RDK X5 上的智能养生看板服务
# 用法：
#   ./scripts/rdk_ctl.sh start   # 在板端后台启动看板服务（端口 8000）
#   ./scripts/rdk_ctl.sh stop    # 安全停止板端看板服务
#   ./scripts/rdk_ctl.sh status  # 查看运行状态与访问地址

set -euo pipefail

REMOTE_HOST="${RDK_HOST:-rdk}"
REMOTE_DIR="${RDK_REMOTE_DIR:-~/rdkx5_project}"
ACTION="${1:-status}"

case "$ACTION" in
  start)
    ssh -o BatchMode=yes "${REMOTE_HOST}" "bash -lc '
      cd ${REMOTE_DIR}
      if [ -f logs/server.pid ] && kill -0 \$(cat logs/server.pid) 2>/dev/null; then
        echo \"服务已在运行中 (PID=\$(cat logs/server.pid))\"
        exit 0
      fi
      mkdir -p logs
      nohup .venv/bin/python -m src.main > logs/nohup.out 2>&1 < /dev/null &
      echo \$! > logs/server.pid
      sleep 2
      if kill -0 \$(cat logs/server.pid) 2>/dev/null; then
        echo \"板端服务已启动 (PID=\$(cat logs/server.pid))\"
      else
        echo \"启动失败，最近日志如下：\"
        tail -n 30 logs/nohup.out || true
        exit 1
      fi
    '"
    ;;
  stop)
    ssh -o BatchMode=yes "${REMOTE_HOST}" "bash -lc '
      cd ${REMOTE_DIR}
      if [ -f logs/server.pid ]; then
        PID=\$(cat logs/server.pid)
        if kill -0 \"\$PID\" 2>/dev/null; then
          kill -TERM \"\$PID\"
          sleep 1
          echo \"已发送优雅停止信号 (PID=\$PID)\"
        fi
        rm -f logs/server.pid
      else
        pkill -f \"python -m src.main\" 2>/dev/null || true
        echo \"未发现运行中的服务进程\"
      fi
    '"
    ;;
  status)
    ssh -o BatchMode=yes "${REMOTE_HOST}" "bash -lc '
      cd ${REMOTE_DIR}
      if [ -f logs/server.pid ] && kill -0 \$(cat logs/server.pid) 2>/dev/null; then
        echo \"RUNNING (PID=\$(cat logs/server.pid))\"
        curl -s http://127.0.0.1:8000/api/health || true
        echo
      else
        echo \"STOPPED\"
      fi
    '"
    ;;
  *)
    echo "用法: $0 {start|stop|status}" >&2
    exit 1
    ;;
esac
