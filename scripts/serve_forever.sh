#!/bin/bash
# serve_forever.sh — 让只读监控页与它的反向隧道自愈
#
# 拓扑：训练容器 127.0.0.1:3081 (train/monitor.py)
#   ⇐ ssh -R 0.0.0.0:3081:127.0.0.1:3081 deploy@192.168.50.108
#   ⇒ NUC 宿主 3081（Tailscale 100.71.179.101:3081 直达浏览器）
#
# 与旧的 DSH 会话端口转发相比：隧道由本容器主动发起，不依赖 rw_forward；
# 容器重启后重新执行一次本脚本即可（见 README）。
set -u
cd "$(dirname "$0")/.." || exit 1
ROOT=$(pwd)
KEY="${NUC_SSH_KEY:-$HOME/dsh_Workspace/.ssh/nuc_ed25519}"
KNOWN_HOSTS="${NUC_KNOWN_HOSTS:-$HOME/.ssh/known_hosts}"
NUC_TARGET="${NUC_TARGET:-deploy@192.168.50.108}"
LOG=$ROOT/build/tunnel_3081.log
mkdir -p "$ROOT/build"

ts() { date '+%F %T'; }

echo "[$(ts)] serve_forever 启动" >>"$LOG"
while true; do
  # 1) 监控进程自愈
  if ! curl -sf --noproxy "*" -m 15 -o /dev/null http://127.0.0.1:3081/api/state; then
    echo "[$(ts)] monitor 无响应，重启" >>"$LOG"
    bash "$ROOT/scripts/monitor.sh" stop  >/dev/null 2>&1
    bash "$ROOT/scripts/monitor.sh" start >/dev/null 2>&1
    sleep 2
  fi

  # 2) 隧道自愈（-R 绑定失败会立即退出，由循环重试）
  if ! pgrep -f '[s]sh -N .*-R 0\.0\.0\.0:3081:127\.0\.0\.1:3081' >/dev/null 2>&1; then
    echo "[$(ts)] 隧道断开，重连" >>"$LOG"
    KEY="$KEY" KNOWN_HOSTS="$KNOWN_HOSTS" NUC_TARGET="$NUC_TARGET" setsid nohup bash -c 'ssh -N -i "$KEY" \
      -o IdentitiesOnly=yes \
      -o StrictHostKeyChecking=accept-new \
      -o UserKnownHostsFile="$KNOWN_HOSTS" \
      -o ServerAliveInterval=30 \
      -o ServerAliveCountMax=3 \
      -o ExitOnForwardFailure=yes \
      -R 0.0.0.0:3081:127.0.0.1:3081 \
      "$NUC_TARGET"' >>"$LOG" 2>&1 &
    sleep 3
  fi

  sleep 20
done
