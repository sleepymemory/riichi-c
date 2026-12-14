#!/bin/bash
# 构建/更新 mjai-reviewer 到 tools/advisor/vendor/mjai-reviewer。
# 该二进制被 .gitignore 忽略，新环境需要先执行本脚本（需要 Rust/cargo 与网络）。
#
# 用法：
#   bash tools/advisor/mr_setup.sh              # 已有可执行文件则直接报告版本
#   bash tools/advisor/mr_setup.sh --force      # 强制重新拉取源码并构建
# 环境变量：
#   MJAI_REVIEWER_VERSION  默认 v1.5.10
#   MJAI_REVIEWER_SRC      源码缓存目录，默认 ${TMPDIR:-/tmp}/mjai-reviewer
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
BIN="$HERE/vendor/mjai-reviewer"
VERSION="${MJAI_REVIEWER_VERSION:-v1.5.10}"
SRC="${MJAI_REVIEWER_SRC:-${TMPDIR:-/tmp}/mjai-reviewer}"
REPO="https://github.com/Equim-chan/mjai-reviewer.git"

FORCE=0
case "${1:-}" in
  "") ;;
  --force) FORCE=1 ;;
  -h|--help)
    sed -n '2,12p' "$0"
    exit 0
    ;;
  *)
    echo "未知参数: $1" >&2
    exit 2
    ;;
esac

if [ "$FORCE" = 0 ] && [ -x "$BIN" ]; then
  echo "已存在: $BIN"
  "$BIN" --version
  exit 0
fi

command -v cargo >/dev/null 2>&1 || {
  echo "找不到 cargo，请先安装 Rust 工具链 (https://rustup.rs/)" >&2
  exit 1
}
command -v git >/dev/null 2>&1 || {
  echo "找不到 git" >&2
  exit 1
}

if [ -f "$SRC/Cargo.toml" ]; then
  echo "更新源码: $SRC ($VERSION)"
  git -C "$SRC" fetch --depth 1 origin "refs/tags/$VERSION"
  git -C "$SRC" checkout -q FETCH_HEAD
else
  if [ -e "$SRC" ]; then
    echo "源码目录已存在但不是 mjai-reviewer 仓库: $SRC" >&2
    exit 1
  fi
  echo "克隆: $REPO @ $VERSION -> $SRC"
  git clone --depth 1 --branch "$VERSION" "$REPO" "$SRC"
fi

echo "构建 mjai-reviewer（cargo build --release）…"
cargo build --release --manifest-path "$SRC/Cargo.toml"

mkdir -p "$(dirname "$BIN")"
install -m 0755 "$SRC/target/release/mjai-reviewer" "$BIN"
echo "已安装: $BIN"
"$BIN" --version
