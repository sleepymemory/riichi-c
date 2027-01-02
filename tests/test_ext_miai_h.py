"""MIAI H（人类微调权重）在 tools/rh_table.py 的回归测试。

Run from the repo root:
    ~/.venvs/riichienv/bin/python -m unittest tests.test_ext_miai_h -v

H 与 B 共用同一引擎/格式（684 动作、128 窗口），只是权重与 bot id 不同：
H = riichi-4p-H-2613.safetensors + bot="H"，B = riichi-4p-2613.safetensors + bot="B"。
权重在 gitignored 的 build/miai/ 下，不随仓库分发；缺少时模型用例自动 skip。
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
for _p in (str(REPO), str(REPO / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tools import rh_table  # noqa: E402

MIAI_DIR = REPO / "build" / "miai"
MODEL_H = MIAI_DIR / "riichi-4p-H-2613.safetensors"
MODEL_B = MIAI_DIR / "riichi-4p-2613.safetensors"
LIB = MIAI_DIR / "native" / "libmikiri_c.so"
H_SHA_PREFIX, H_SHA_SUFFIX = "cc3edb79", "90d1"
B_SHA_PREFIX, B_SHA_SUFFIX = "18fcb4e4", "6a69"
ARTIFACTS = MODEL_H.exists() and MODEL_B.exists() and LIB.exists()


class TestParseSpec(unittest.TestCase):
    def test_h_bot_spec(self):
        sp = rh_table.parse_spec("x:build/miai/riichi-4p-H-2613.safetensors:H")
        self.assertEqual(sp["kind"], "x")
        self.assertEqual(sp["path"], "build/miai/riichi-4p-H-2613.safetensors")
        self.assertEqual(sp["bot"], "H")
        self.assertEqual(sp["label"], "x:riichi-4p-H-2613.safetensors:H")

    def test_default_bot_is_b(self):
        sp = rh_table.parse_spec("x:build/miai/riichi-4p-2613.safetensors")
        self.assertEqual(sp["bot"], "B")
        self.assertEqual(sp["label"], "x:riichi-4p-2613.safetensors:B")

    def test_explicit_b_bot(self):
        sp = rh_table.parse_spec("x:build/miai/riichi-4p-2613.safetensors:B")
        self.assertEqual(sp["bot"], "B")


@unittest.skipUnless(ARTIFACTS, "build/miai artifacts missing (weights are not redistributed)")
class TestMiaiHWeights(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import riichienv_miai as rm

        cls.rm = rm
        cls.lib = rm.load_library()
        cls.model_h = rm.load_model(cls.lib, str(MODEL_H))
        cls.model_b = rm.load_model(cls.lib, str(MODEL_B))

    @classmethod
    def tearDownClass(cls):
        for model in (cls.model_h, cls.model_b):
            close = getattr(model, "close", None)
            if close is not None:
                close()

    def test_h_weight_sha256_and_same_layout(self):
        ih, ib = self.model_h.info, self.model_b.info
        hx, bx = ih.model_sha256.hex(), ib.model_sha256.hex()
        self.assertTrue(hx.startswith(H_SHA_PREFIX) and hx.endswith(H_SHA_SUFFIX), hx)
        self.assertTrue(bx.startswith(B_SHA_PREFIX) and bx.endswith(B_SHA_SUFFIX), bx)
        self.assertNotEqual(ih.model_sha256, ib.model_sha256)
        # H 与 B 同一引擎/格式：4 人、684 动作、128 帧窗口。
        for info in (ih, ib):
            self.assertEqual(info.players, 4)
            self.assertEqual(info.actions, 684)
            self.assertEqual(info.window, 128)

    def test_h_bot_id_registered_with_own_scoring(self):
        # 模型句柄本身没有 bot 字段；bot 是 lib 的会话/计分参数。
        # H 的顺位点与 B 不同，必须使用 H 的 bot id，不能混用 B。
        bots = self.lib.bots(4)
        self.assertIn("H", bots)
        self.assertIn("B", bots)
        sh = self.lib.scoring(4, "H")
        sb = self.lib.scoring(4, "B")
        self.assertIsNotNone(sh)
        self.assertIsNotNone(sb)
        self.assertNotEqual(sh.place_points, sb.place_points)
        self.assertEqual(sh.place_points, (300000.0, 150000.0, 0.0, -450000.0))
        self.assertEqual(sb.place_points, (450000.0, 150000.0, -150000.0, -450000.0))

    def test_h_agent_takes_decision_on_synthetic_opening(self):
        from riichienv import RiichiEnv

        env = RiichiEnv(2)
        obs_map = env.reset()
        ag = self.rm.MiaiAgent(self.lib, self.model_h, 0, "H")
        self.assertEqual(ag.bot, "H")
        self.assertEqual(ag.seat, 0)
        try:
            for ev in env.mjai_log:
                ag.feed(ev)
            # RiichiEnv.reset() 的开局事件正是 start_game/start_kyoku/tsumo。
            self.assertEqual([e["type"] for e in env.mjai_log[:3]],
                             ["start_game", "start_kyoku", "tsumo"])
            pending = ag.pending
            self.assertIsNotNone(pending)
            self.assertEqual(pending.get("type"), "dahai")
            self.assertEqual(pending.get("actor"), 0)
            act, reply = ag.take_action(obs_map[0])
            self.assertEqual(reply, pending)
            self.assertIsNotNone(act)
            self.assertTrue(str(act.action_type).endswith("DISCARD"))
            self.assertEqual(ag.n_unmatched, 0)
            self.assertIsNone(ag.pending)
        finally:
            ag.close()


if __name__ == "__main__":
    unittest.main()
