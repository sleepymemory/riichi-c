#!/usr/bin/env bash
# 启动/停止/查看只读监控台（端口 3081）。
set -u
cd "$(dirname "$0")/.."
PIDFILE=build/monitor.pid
LOG=build/monitor.log

case "${1:-start}" in
  start)
    if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
      echo "already running pid=$(cat "$PIDFILE")"
      exit 0
    fi
    (setsid nohup python3 -m train.monitor --port 3081 --bind 0.0.0.0 > "$LOG" 2>&1 < /dev/null &)
    sleep 2
    pgrep -f "train[.]monitor" | head -1 > "$PIDFILE"
    echo "started pid=$(cat "$PIDFILE")  http://0.0.0.0:3081"
    ;;
  stop)
    if [ -f "$PIDFILE" ]; then kill "$(cat "$PIDFILE")" 2>/dev/null || true; rm -f "$PIDFILE"; fi
    echo stopped
    ;;
  status)
    pgrep -af "train[.]monitor" || true
    ;;
  *)
    echo "usage: $0 start|stop|status"
    ;;
esac
