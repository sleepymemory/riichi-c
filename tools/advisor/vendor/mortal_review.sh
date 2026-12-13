#!/bin/bash
# mjai-reviewer 的 Mortal 引擎入口：行协议 + 复盘模式。
exec env MORTAL_REVIEW_MODE=1 MORTAL_CFG="$(dirname "$0")/mortal_cfg.toml" \
  PYTHONPATH=/home/process/repo/Mortal/Mortal/target/release:/home/process/repo/Mortal/Mortal \
  python3 /home/process/repo/Mortal/Mortal/mortal/mortal.py "$@" 2>>/tmp/mortal_engine.err
