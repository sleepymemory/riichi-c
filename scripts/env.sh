#!/usr/bin/env bash
# 统一环境：Rust 工具链 + 源码位置 + 构建产物位置
# 用法：source scripts/env.sh
set -uo pipefail

: "${CARGO_HOME:=$HOME/.cargo}"
: "${RUSTUP_HOME:=$HOME/.rustup}"
export CARGO_HOME RUSTUP_HOME
export PATH="$CARGO_HOME/bin:$PATH"
export RUSTUP_DIST_SERVER=https://rsproxy.cn
export RUSTUP_UPDATE_ROOT=https://rsproxy.cn/rustup
# 用系统 cc 而不是 conda 的 x86_64-conda-linux-gnu-cc（后者会混入 conda sysroot）
export CC=/usr/bin/cc
export CXX=/usr/bin/c++
unset CFLAGS CXXFLAGS LDFLAGS CPPFLAGS 2>/dev/null || true

# 上游源码（只读基线，改动只加文件不改原文件）
export MORTAL_SRC="${MORTAL_SRC:-$HOME/repo/Mortal/Mortal}"
export LIBRIICHI_SRC="$MORTAL_SRC/libriichi"
# 构建产物放在上游 target/，不占工作区
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$MORTAL_SRC/target}"

# 本项目
export MORTAL_C_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export MORTAL_C_LOGS="${MORTAL_C_LOGS:-/tmp/mortal-c-build}"
mkdir -p "$MORTAL_C_LOGS"
