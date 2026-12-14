#!/bin/bash
HERE="$(cd "$(dirname "$0")" && pwd)"
exec python3 "$HERE/../student_engine.py" "$@" 2>>/tmp/se_live.log
