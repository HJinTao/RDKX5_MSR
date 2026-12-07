#!/usr/bin/env bash
# 一键远程控制 RDK X5 上的智能养生看板服务（兼容后台进程与 systemd 开机自启模式）
# 用法：
#   ./scripts/rdk_ctl.sh start             # 启动板端看板服务（端口 8000）
#   ./scripts/rdk_ctl.sh stop              # 安全停止板端看板服务（优雅释放摄像头与 BPU）
#   ./scripts/rdk_ctl.sh restart           # 重启板端服务
#   ./scripts/rdk_ctl.sh status            # 查看运行状态与健康检查结果
#   ./scripts/rdk_ctl.sh enable-autostart  # 安装并开启 RDK X5 通电开机自动启动
#   ./scripts/rdk_ctl.sh disable-autostart # 取消 RDK X5 通电开机自动启动

set -euo pipefail

REMOTE_HOST="${RDK_HOST:-rdk}"
REMOTE_DIR="${RDK_REMOTE_DIR:-~/rdkx5_project}"
SERVICE_NAME="rdk-wellness.service"
ACTION="${1:-status}"

case "$ACTION" in
  start)
    ssh -o BatchMode=yes "${REMOTE_HOST}" "bash -lc '
      cd ${REMOTE_DIR}
      if systemctl list-unit-files ${SERVICE_NAME} 2>/dev/null | grep -q ${SERVICE_NAME}; then
        sudo -n systemctl start ${SERVICE_NAME}
        sleep 2
        echo \"板端服务已通过 systemd 启动 (${SERVICE_NAME})\"
        exit 0
      fi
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
      if systemctl list-unit-files ${SERVICE_NAME} 2>/dev/null | grep -q ${SERVICE_NAME}; then
        sudo -n systemctl stop ${SERVICE_NAME} || true
        echo \"已通过 systemd 优雅停止服务 (${SERVICE_NAME})\"
      fi
      if [ -f logs/server.pid ]; then
        PID=\$(cat logs/server.pid)
        if kill -0 \"\$PID\" 2>/dev/null; then
          kill -TERM \"\$PID\"
          for _ in 1 2 3 4 5 6 7 8 9 10 11 12; do
            kill -0 \"\$PID\" 2>/dev/null || break
            sleep 0.5
          done
          if kill -0 \"\$PID\" 2>/dev/null; then
            kill -KILL \"\$PID\" 2>/dev/null || true
            sleep 0.5
          fi
          echo \"已发送优雅停止信号并确认释放硬件 (PID=\$PID)\"
        fi
        rm -f logs/server.pid
      else
        pkill -TERM -f \"[p]ython -m src.main\" 2>/dev/null || true
        for _ in 1 2 3 4 5 6 7 8; do
          pgrep -f \"[p]ython -m src.main\" >/dev/null 2>&1 || break
          sleep 0.5
        done
      fi
    '"
    ;;
  restart)
    "$0" stop
    "$0" start
    ;;
  status)
    ssh -o BatchMode=yes "${REMOTE_HOST}" "bash -lc '
      cd ${REMOTE_DIR}
      if systemctl is-active --quiet ${SERVICE_NAME} 2>/dev/null; then
        AUTOSTART=\$(systemctl is-enabled ${SERVICE_NAME} 2>/dev/null || echo disabled)
        echo \"RUNNING via systemd (autostart=\${AUTOSTART})\"
        curl -s http://127.0.0.1:8000/api/health || true
        echo
      elif [ -f logs/server.pid ] && kill -0 \$(cat logs/server.pid) 2>/dev/null; then
        echo \"RUNNING via background PID (PID=\$(cat logs/server.pid), autostart=disabled)\"
        curl -s http://127.0.0.1:8000/api/health || true
        echo
      else
        echo \"STOPPED\"
      fi
    '"
    ;;
  enable-autostart)
    ssh -o BatchMode=yes "${REMOTE_HOST}" "bash -lc '
      set -e
      cd ${REMOTE_DIR}
      WORKDIR=\$(pwd)
      CUR_USER=\$(whoami)
      if [ -f logs/server.pid ]; then
        PID=\$(cat logs/server.pid)
        kill -TERM \"\$PID\" 2>/dev/null || true
        rm -f logs/server.pid
        sleep 1
      fi
      pkill -TERM -f \"[p]ython -m src.main\" 2>/dev/null || true
      sed -e \"s|__USER__|\${CUR_USER}|g\" -e \"s|__WORKDIR__|\${WORKDIR}|g\" \
        scripts/systemd/${SERVICE_NAME} | sudo -n tee /etc/systemd/system/${SERVICE_NAME} >/dev/null
      sudo -n systemctl daemon-reload
      sudo -n systemctl enable --now ${SERVICE_NAME}
      sleep 2
      systemctl is-active --quiet ${SERVICE_NAME}
      echo \"已成功开启板端通电开机自启 (${SERVICE_NAME})\"
      curl -s http://127.0.0.1:8000/api/health || true
      echo
    '"
    ;;
  disable-autostart)
    ssh -o BatchMode=yes "${REMOTE_HOST}" "bash -lc '
      sudo -n systemctl disable --now ${SERVICE_NAME} 2>/dev/null || true
      sudo -n rm -f /etc/systemd/system/${SERVICE_NAME}
      sudo -n systemctl daemon-reload
      echo \"已关闭并移除板端开机自启服务 (${SERVICE_NAME})\"
    '"
    ;;
  *)
    echo "用法: $0 {start|stop|restart|status|enable-autostart|disable-autostart}" >&2
    exit 1
    ;;
esac
