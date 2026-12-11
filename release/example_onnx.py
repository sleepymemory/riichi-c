#!/usr/bin/env python3
"""Minimal ONNX Runtime smoke test for the shipped riichi-c models.

Usage:
    python3 release/example_onnx.py release/riichi_bc_weighted_v3.onnx
"""
import sys

import numpy as np
import onnxruntime as ort


def main(path: str) -> None:
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    shape = [d if isinstance(d, int) else 1 for d in inp.shape]
    rows = shape[1]
    obs = np.random.randn(4, rows, 34).astype(np.float32)
    mask = np.ones((4, 46), dtype=bool)
    q = sess.run(None, {inp.name: obs})[0]
    print("input :", inp.name, inp.shape)
    print("output:", q.shape, "range", float(q.min()), "..", float(q.max()))

    # masked argmax (the only correct way to consume these q-values)
    qm = np.where(mask, q, -np.inf)
    print("argmax:", qm.argmax(axis=1).tolist())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "release/riichi_bc_weighted_v3.onnx")
