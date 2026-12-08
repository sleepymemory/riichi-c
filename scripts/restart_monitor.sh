#!/usr/bin/env bash
# 重启只读监控服务（避免 pkill -f 匹配到调用方自身命令行）。
set -euo pipefail
cd "$(dirname "$0")/.."
for pid in $(pgrep -f "python3 -m train.monitor" || true); do
  [ "$pid" = "$$" ] && continue
  kill "$pid" 2>/dev/null || true
done
sleep 1
setsid nohup python3 -m train.monitor --port "${PORT:-3081}" \
  > build/monitor.log 2>&1 < /dev/null &
disown || true
sleep 2
curl -s -o /dev/null -w "monitor=%{http_code}\n" "http://127.0.0.1:${PORT:-3081}/" || true
