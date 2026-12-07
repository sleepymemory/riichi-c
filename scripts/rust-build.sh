#!/usr/bin/env bash
# 构建 Rust 基线。只构建 lib（src/bin 下的 stat/validate_logs 需要 libpython，
# 且与本迁移无关）。
#   用法: scripts/rust-build.sh [--lib|--bin golden|<cargo args>]
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/env.sh"

ARGS=("$@")
if [[ ${#ARGS[@]} -eq 0 ]]; then ARGS=(--lib); fi

cd "$LIBRIICHI_SRC"
exec cargo build --release "${ARGS[@]}"
