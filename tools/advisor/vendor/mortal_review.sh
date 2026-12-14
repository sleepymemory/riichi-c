#!/bin/bash
# mjai-reviewer 的 Mortal 引擎入口：行协议 + 复盘模式。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
MORTAL_SRC="${MORTAL_SRC:-$HOME/repo/Mortal/Mortal}"

if [ ! -f "$MORTAL_SRC/mortal/mortal.py" ]; then
  echo "mortal.py 不存在: $MORTAL_SRC/mortal/mortal.py (设置 MORTAL_SRC 指向 Mortal 仓库)" >&2
  exit 2
fi

# mortal_cfg.toml 里的模型路径相对仓库根，因此先切到仓库根。
cd "$ROOT"
exec env MORTAL_REVIEW_MODE=1 MORTAL_CFG="$ROOT/tools/advisor/vendor/mortal_cfg.toml" \
  PYTHONPATH="$MORTAL_SRC/target/release:$MORTAL_SRC" \
  python3 "$MORTAL_SRC/mortal/mortal.py" "$@" 2>>/tmp/mortal_engine.err
