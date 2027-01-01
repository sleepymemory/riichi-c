"""Offline GPU equivalence tests for tools/miai_gpu (needs build/miai artifacts + CUDA).

Run from the repo root:
  ~/.venvs/riichienv/bin/python -m unittest tests.test_miai_gpu -v
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
MODEL = REPO / "build/miai/riichi-4p-2613.safetensors"
LIB = REPO / "build/miai/native/libmikiri_c.so"
BIND = REPO / "build/miai/bindings/python"
LOGS = REPO / "build/rh_miai_1000/p0"


@unittest.skipUnless(MODEL.exists() and LIB.exists() and LOGS.exists(), "build/miai artifacts missing")
class TestGpuForward(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        sys.path.insert(0, str(REPO / "tools/miai_gpu"))
        sys.path.insert(0, str(BIND))
        # libmikiri_c.so must be loaded before torch (otherwise ctypes picks the
        # system libstdc++, which lacks GLIBCXX_3.4.29 on this host).
        from mikiri import MikiriLibrary
        import torch

        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA not available")
        from miai_gpu_model import MikiriGpuModel
        from verify import build_hands, gpu_run_batched, gpu_run_hand, native_reference

        cls.torch = torch
        cls.lib = MikiriLibrary(str(LIB))
        cls.nm = cls.lib.load_file(str(MODEL))
        cls.hand = build_hands(cls.lib, [str(LOGS / "0000.jsonl")], 0, 1, max_frames=24)[0]
        cls.gm = MikiriGpuModel(str(MODEL), device="cuda", compute="fp32")
        cls.native_reference = staticmethod(native_reference)
        cls.gpu_run_hand = staticmethod(gpu_run_hand)
        cls.gpu_run_batched = staticmethod(gpu_run_batched)

    def test_param_count(self) -> None:
        self.assertEqual(self.gm.param_count, 24_585_091)
        self.assertEqual(self.gm.layers, 6)
        self.assertEqual(self.gm.width, 512)

    def test_fp32_matches_native(self) -> None:
        hand = self.hand
        self.assertGreater(int(hand.decision.sum()), 0)
        ref = self.native_reference(self.nm, hand, with_outcome=True)
        got = self.gpu_run_hand(self.gm, hand, with_outcome=True, chunk=8)
        for t in range(hand.frames):
            legal = hand.legal[t]
            dl = float(np.abs(got["logits"][t][legal] - ref["logits"][t][legal]).max())
            self.assertLess(dl, 2e-2, f"frame {t} logits max abs {dl}")
            dp = float(np.abs(got["probs"][t][legal] - ref["probs"][t][legal]).max())
            self.assertLess(dp, 5e-3, f"frame {t} probs max abs {dp}")
            self.assertEqual(int(np.argmax(got["logits"][t])), int(np.argmax(ref["logits"][t])))
        self.assertLess(float(np.abs(got["action"] - ref["action"]).max()), 5e-3)
        self.assertLess(float(np.abs(got["value"] - ref["value"]).max()), 2e-3)
        self.assertLess(float(np.abs(got["temp"] - ref["temp"]).max()), 1e-4)
        self.assertLess(float(np.abs(got["danger"] - ref["danger"]).max()), 1e-3)

    def test_temporal_window_long_hand(self) -> None:
        """Regression: a single chunk longer than the 128-frame window must
        not let queries attend to new-chunk frames older than the window."""
        from verify import build_hands

        hands = build_hands(self.lib, [str(LOGS / "0005.jsonl")], 0, 8, max_frames=400)
        hand = max(hands, key=lambda h: h.frames)
        self.assertGreater(hand.frames, self.gm.window)
        single = self.gpu_run_hand(self.gm, hand, with_outcome=False, chunk=hand.frames)
        chunked = self.gpu_run_hand(self.gm, hand, with_outcome=False, chunk=8)
        dp = float(np.abs(single["probs"] - chunked["probs"]).max())
        self.assertLess(dp, 5e-3, f"temporal window leak: probs max abs {dp}")

    def test_batched_padding_matches_single(self) -> None:
        from verify import Hand

        full = self.hand
        short = Hand(name="short", cells=full.cells[:12].copy(), masks=full.masks[:12].copy())
        single_full = self.gpu_run_hand(self.gm, full, with_outcome=True, chunk=8)
        single_short = self.gpu_run_hand(self.gm, short, with_outcome=True, chunk=8)
        batched = self.gpu_run_batched(self.gm, [full, short], with_outcome=True, chunk=8)
        # B=2 vs B=1 cuBLAS kernels reduce in a different order, so allow a
        # small per-output tolerance (the same order as the fp32 native error).
        tol = {"logits": 1e-2, "probs": 1e-3, "action": 1e-3,
               "value": 2e-4, "temp": 1e-5, "danger": 1e-4}
        for key, atol in tol.items():
            a = batched[0][key]
            b = single_full[key]
            self.assertEqual(a.shape, b.shape, key)
            self.assertLess(float(np.abs(a - b).max()), atol, key)
            a2 = batched[1][key]
            b2 = single_short[key]
            self.assertEqual(a2.shape, b2.shape, key)
            self.assertLess(float(np.abs(a2 - b2).max()), atol, key)


if __name__ == "__main__":
    unittest.main()
