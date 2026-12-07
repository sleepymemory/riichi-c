#!/usr/bin/env bash
# Fetch the ONNX Runtime shared library used by rp_ort_* (dlopen at runtime).
# The C headers for API version 20 are vendored in third_party/onnxruntime/include.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$ROOT/third_party/onnxruntime/lib"
VER="${ONNXRUNTIME_VERSION:-1.20.1}"
PYVER="${PYVER:-3.12}"
INDEX="${PIP_INDEX_URL:-https://mirrors.aliyun.com/pypi/simple/}"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

mkdir -p "$DEST"

echo "downloading onnxruntime==$VER (cp$PYVER) from $INDEX"
python3 -m pip download "onnxruntime==$VER" \
  --no-deps --only-binary=:all: \
  --platform manylinux_2_27_x86_64 --platform manylinux_2_28_x86_64 \
  --python-version "$PYVER" --implementation cp --abi "cp${PYVER//./}" \
  -d "$TMP" -i "$INDEX" >/dev/null

WHEEL="$(ls "$TMP"/onnxruntime-*.whl)"
python3 - "$WHEEL" "$DEST" <<'PY'
import pathlib, sys, zipfile

wheel, dest = sys.argv[1], pathlib.Path(sys.argv[2])
with zipfile.ZipFile(wheel) as z:
    for name in z.namelist():
        if name.startswith("onnxruntime/capi/") and ".so" in name:
            target = dest / pathlib.Path(name).name
            target.write_bytes(z.read(name))
            print("wrote", target)
PY

ln -sf "libonnxruntime.so.$VER" "$DEST/libonnxruntime.so"
echo "done: $DEST"
