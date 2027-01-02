"""Offline tests for tools/ext_epsilon.py (no Java needed).

The live bridge test is skipped unless EPSILON_JAR and EPSILON_LIVE_MODEL are
set (see tools/ext_epsilon_bridge/README.md).
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import ext_epsilon as ee  # noqa: E402


class _DummyHub:
    def __init__(self):
        self.agents = []
        self.sent = []

    def rpc(self, obj):
        self.sent.append(obj)
        return {"ok": True}


def _agent(seat=0, hub=None):
    return ee.EpsilonAgent(hub, seat, label="e:test")


class TestTileToMjai(unittest.TestCase):
    def test_tiles(self):
        self.assertEqual(ee._tile_to_mjai(0), "1m")
        self.assertEqual(ee._tile_to_mjai(4), "5m")
        self.assertEqual(ee._tile_to_mjai(4, red=True), "5mr")
        self.assertEqual(ee._tile_to_mjai(9), "1p")
        self.assertEqual(ee._tile_to_mjai(13, red=True), "5pr")
        self.assertEqual(ee._tile_to_mjai(18), "1s")
        self.assertEqual(ee._tile_to_mjai(22, red=True), "5sr")
        self.assertEqual(ee._tile_to_mjai(27), "E")
        self.assertEqual(ee._tile_to_mjai(28), "S")
        self.assertEqual(ee._tile_to_mjai(29), "W")
        self.assertEqual(ee._tile_to_mjai(30), "N")
        self.assertEqual(ee._tile_to_mjai(31), "P")
        self.assertEqual(ee._tile_to_mjai(32), "F")
        self.assertEqual(ee._tile_to_mjai(33), "C")
        self.assertEqual(ee._tile_to_mjai(5, red=True), "6m")  # red only for fives
        with self.assertRaises(ValueError):
            ee._tile_to_mjai(34)


class TestResolveModel(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self._old_cache = os.environ.get("EPSILON_CACHE_DIR")
        os.environ["EPSILON_CACHE_DIR"] = str(self.tmp / "cache")

    def tearDown(self):
        if self._old_cache is None:
            os.environ.pop("EPSILON_CACHE_DIR", None)
        else:
            os.environ["EPSILON_CACHE_DIR"] = self._old_cache
        self._tmp.cleanup()

    def test_directory(self):
        d = self.tmp / "model"
        d.mkdir()
        (d / "policy.json").write_text("{}")
        self.assertEqual(Path(ee._resolve_model_dir(str(d))), d.resolve())

    def test_zip_wrapper(self):
        z = self.tmp / "w.zip"
        with zipfile.ZipFile(z, "w") as zf:
            zf.writestr("epsilon-prism-v4.0-balance/policy.json", "{}")
            zf.writestr("epsilon-prism-v4.0-balance/m0/model.json", "{}")
        out = Path(ee._resolve_model_dir(str(z)))
        self.assertEqual(out.name, "epsilon-prism-v4.0-balance")
        self.assertTrue((out / "policy.json").is_file())
        # second call hits the extracted cache
        self.assertEqual(Path(ee._resolve_model_dir(str(z))), out)

    def test_zip_run_dir(self):
        z = self.tmp / "run.zip"
        with zipfile.ZipFile(z, "w") as zf:
            zf.writestr("m0/policy.json", "{}")
            zf.writestr("m1/policy.json", "{}")
        out = Path(ee._resolve_model_dir(str(z)))
        self.assertTrue((out / "m0" / "policy.json").is_file())
        self.assertTrue((out / "m1" / "policy.json").is_file())

    def test_zip_slip_rejected(self):
        z = self.tmp / "evil.zip"
        with zipfile.ZipFile(z, "w") as zf:
            zf.writestr("../evil/policy.json", "{}")
        with self.assertRaises(RuntimeError):
            ee._resolve_model_dir(str(z))

    def test_missing(self):
        with self.assertRaises(RuntimeError):
            ee._resolve_model_dir(str(self.tmp / "nope"))


class TestActionMapping(unittest.TestCase):
    def test_dahai(self):
        ag = _agent()
        self.assertEqual(
            ag._to_mjai({"type": "DAHAI", "tile": 4, "red": True, "tsumogiri": False,
                         "faces": ["5mr"], "tiles": []}),
            {"type": "dahai", "actor": 0, "pai": "5mr", "tsumogiri": False})
        self.assertEqual(
            ag._to_mjai({"type": "DAHAI", "tile": 0, "red": False, "tsumogiri": True,
                         "faces": []}),
            {"type": "dahai", "actor": 0, "pai": "1m", "tsumogiri": True})

    def test_riichi_two_phase(self):
        ag = _agent()
        a = {"type": "RIICHI_DAHAI", "tile": 8, "red": False, "tsumogiri": True,
             "faces": ["9m"], "tiles": []}
        self.assertEqual(ag._to_mjai(a), {"type": "reach", "actor": 0})
        ag._awaiting_reach_discard = True
        self.assertEqual(
            ag._to_mjai(a),
            {"type": "dahai", "actor": 0, "pai": "9m", "tsumogiri": True})

    def test_calls_use_last_discard(self):
        ag = _agent()
        ag.last_discard = (1, "4m")
        self.assertEqual(
            ag._to_mjai({"type": "CHI", "faces": ["5m", "6m"]}),
            {"type": "chi", "actor": 0, "target": 1, "pai": "4m",
             "consumed": ["5m", "6m"]})
        self.assertEqual(
            ag._to_mjai({"type": "PON", "faces": ["4m", "4m"]}),
            {"type": "pon", "actor": 0, "target": 1, "pai": "4m",
             "consumed": ["4m", "4m"]})
        self.assertEqual(
            ag._to_mjai({"type": "DAIMINKAN", "faces": ["4m", "4m", "4m"]}),
            {"type": "daiminkan", "actor": 0, "target": 1, "pai": "4m",
             "consumed": ["4m", "4m", "4m"]})
        ag.last_discard = None
        self.assertIsNone(ag._to_mjai({"type": "CHI", "faces": ["5m", "6m"]}))

    def test_kans(self):
        ag = _agent()
        self.assertEqual(
            ag._to_mjai({"type": "ANKAN", "faces": ["E", "E", "E", "E"]}),
            {"type": "ankan", "actor": 0, "consumed": ["E", "E", "E", "E"]})
        self.assertEqual(
            ag._to_mjai({"type": "KAKAN", "faces": ["E"]}),
            {"type": "kakan", "actor": 0, "pai": "E"})
        self.assertIsNone(ag._to_mjai({"type": "ANKAN", "faces": ["E"]}))

    def test_agari(self):
        ag = _agent()
        ag.last_draw = "4p"
        self.assertEqual(
            ag._to_mjai({"type": "TSUMO_AGARI"}),
            {"type": "hora", "actor": 0, "pai": "4p", "target": 0})
        ag.last_discard = (2, "7s")
        self.assertEqual(
            ag._to_mjai({"type": "RON_AGARI"}),
            {"type": "hora", "actor": 0, "pai": "7s", "target": 2})
        self.assertIsNone(_agent()._to_mjai({"type": "RON_AGARI"}))

    def test_pass_and_unknown(self):
        ag = _agent()
        self.assertIsNone(ag._to_mjai({"type": "PASS"}))
        self.assertIsNone(ag._to_mjai({"type": "SOMETHING"}))
        self.assertEqual(ag._to_mjai({"type": "KYUSHU_KYUHAI"}),
                         {"type": "ryukyoku", "actor": 0})


class _Act:
    def __init__(self, name, tile=None):
        self.action_type = name
        self.tile = tile


class TestFallback(unittest.TestCase):
    def test_pass_first(self):
        ag = _agent()
        la = [_Act("DISCARD"), _Act("PASS")]
        self.assertIs(ag._fallback(la), la[1])
        la2 = [_Act("DISCARD"), _Act("CHI")]
        self.assertIs(ag._fallback(la2), la2[0])
        self.assertIsNone(ag._fallback([]))

    def test_find_pass_with_enum_style(self):
        a = _Act("ActionType.PASS")
        self.assertIs(ee._find_pass([_Act("DISCARD"), a]), a)


class TestFeedTracking(unittest.TestCase):
    def test_tracks_events_and_forwards(self):
        hub = _DummyHub()
        ag = _agent(0, hub)
        self.assertIn(ag, hub.agents)
        ag.feed({"type": "start_game"})
        ag.feed({"type": "dahai", "actor": 2, "pai": "7p", "tsumogiri": False})
        self.assertEqual(ag.last_discard, (2, "7p"))
        ag.feed({"type": "tsumo", "actor": 0, "pai": "3s"})
        self.assertEqual(ag.last_draw, "3s")
        ag.feed({"type": "tsumo", "actor": 1, "pai": "9s"})
        self.assertEqual(ag.last_draw, "3s")
        ag.feed({"type": "start_game"})
        self.assertIsNone(ag.last_discard)
        self.assertIsNone(ag.last_draw)
        self.assertEqual(len(hub.sent), 5)
        self.assertEqual(hub.sent[1], {"cmd": "event", "seat": 0,
                                       "ev": {"type": "dahai", "actor": 2,
                                              "pai": "7p", "tsumogiri": False}})

    def test_close_last_agent_closes_hub(self):
        class ClosingHub(_DummyHub):
            def __init__(self):
                super().__init__()
                self.closed = 0

            def close(self):
                self.closed += 1

        hub = ClosingHub()
        a0 = _agent(0, hub)
        a1 = _agent(1, hub)
        a0.close()
        self.assertEqual(hub.closed, 0)
        a1.close()
        self.assertEqual(hub.closed, 1)
        self.assertEqual(hub.agents, [])


@unittest.skipUnless(os.environ.get("EPSILON_JAR") and os.environ.get("EPSILON_LIVE_MODEL"),
                     "set EPSILON_JAR and EPSILON_LIVE_MODEL to run the live bridge test")
class TestLiveBridge(unittest.TestCase):
    def test_start_round_and_decide(self):
        ag = ee.create_agent(0, {"kind": "e", "path": os.environ["EPSILON_LIVE_MODEL"]})
        try:
            self.assertEqual(ag.hub.info.get("variant"), "TENHOU_4P")
            hand0 = ["1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m",
                     "1p", "1p", "2p", "3p"]
            others = ["1s", "2s", "3s", "4s", "5s", "6s", "7s", "8s", "9s",
                      "E", "S", "W", "N"]
            ag.feed({"type": "start_game"})
            ag.feed({"type": "start_kyoku", "bakaze": "E", "kyoku": 1, "honba": 0,
                     "kyotaku": 0, "oya": 0, "dora_marker": "9s",
                     "scores": [25000, 25000, 25000, 25000],
                     "tehais": [hand0, others, others, others]})
            ag.feed({"type": "tsumo", "actor": 0, "pai": "4p"})
            resp = ag.hub.rpc({"cmd": "decide", "seat": 0})
            action = resp.get("action")
            self.assertIsNotNone(action, resp)
            self.assertIn(action["type"], ("DAHAI", "RIICHI_DAHAI", "TSUMO_AGARI"))
            self.assertIsInstance(action["code"], int)
            if action["type"] in ("DAHAI", "RIICHI_DAHAI"):
                self.assertTrue(action["faces"])
            # A decision request for a seat with no pending decision is null.
            resp2 = ag.hub.rpc({"cmd": "decide", "seat": 1})
            self.assertIsNone(resp2.get("action"))
        finally:
            ag.close()


if __name__ == "__main__":
    unittest.main()
