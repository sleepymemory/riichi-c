"""paipu.py / align.py 的离线测试（合成牌谱，不依赖真实雀魂文件）。"""
from __future__ import annotations

import unittest

import json
import tempfile
from pathlib import Path

from tools.advisor import align, bridge, paipu, pipeline, session

T0 = 1_760_000_000  # 任意固定 unix 时间


def rec(name: str, data: dict, passed: int) -> dict:
    return {"passed": passed, "type": 1,
            "result": {"name": f".lq.{name}", "data": data}}


def base_tiles() -> dict:
    return {
        "tiles0": ["1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m", "1p", "2p", "3p", "4p"],
        "tiles1": ["1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m", "5p", "6p", "7p", "8p"],
        "tiles2": ["1m", "1m", "2m", "3m", "4m", "5mr", "6m", "7m", "9m", "9s", "9s", "9s", "9s"],
        "tiles3": ["6p", "7p", "8p", "9p", "1s", "2s", "3s", "4s", "5s", "6s", "7s", "8s", "9s"],
    }


def new_round(passed: int, **extra) -> dict:
    d = {
        "chang": 0, "ju": 0, "ben": 0,
        "dora": "5z", "doras": ["5z"],
        "scores": [25000] * 4, "liqibang": 0,
        "left_tile_count": 70, "paishan": "x" * 100,
    }
    d.update(base_tiles())
    d.update(extra)
    return rec("RecordNewRound", d, passed)


def doc(actions: list[dict]) -> dict:
    return {"head": {"uuid": "test-uuid", "start_time": T0},
            "data": {"name": ".lq.GameDetailRecords",
                     "data": {"actions": actions, "version": 210715}}}


class TestPaipu(unittest.TestCase):
    def test_riichi_discard(self):
        acts = [
            new_round(0),
            rec("RecordDealTile", {"seat": 0, "tile": "1z", "left_tile_count": 69}, 500),
            rec("RecordDiscardTile", {"seat": 0, "tile": "9p", "moqie": True}, 1500),
            rec("RecordDealTile", {"seat": 1, "tile": "2z", "left_tile_count": 68}, 2000),
            rec("RecordDiscardTile", {"seat": 1, "tile": "8p", "moqie": True}, 2600),
            rec("RecordDealTile", {"seat": 2, "tile": "4s", "left_tile_count": 67}, 3000),
            rec("RecordDiscardTile", {"seat": 2, "tile": "4s", "moqie": False, "is_liqi": True}, 5000),
        ]
        p = paipu.load_doc(doc(acts), me=2)
        self.assertEqual(len(p.decisions), 1)
        d = p.decisions[0]
        self.assertEqual(d.kind, "riichi")
        self.assertEqual(d.action, "4s")
        st = d.state
        self.assertEqual(st["jikaze"], "W")
        self.assertEqual(len(st["hand"]), 14)
        self.assertFalse(st["riichi"][0])
        self.assertEqual(st["scores"], [25000, 25000, 25000, 25000])
        # 立直后：自风位扣 1000、供托 +1000
        self.assertTrue(p.riichi[2])
        self.assertEqual(p.scores[2], 24000)
        self.assertEqual(p.kyotaku, 1000)
        self.assertEqual(p.rivers[2][-1].tile, "4s")
        self.assertTrue(p.rivers[2][-1].riichi)

    def test_chi_then_ankan(self):
        acts = [
            new_round(0),
            rec("RecordDealTile", {"seat": 0, "tile": "1z", "left_tile_count": 69}, 500),
            rec("RecordDiscardTile", {"seat": 0, "tile": "9p", "moqie": True}, 1500),
            rec("RecordDealTile", {"seat": 1, "tile": "2z", "left_tile_count": 68}, 2000),
            rec("RecordDiscardTile", {"seat": 1, "tile": "8p", "moqie": True}, 2600),
            rec("RecordDealTile", {"seat": 2, "tile": "4s", "left_tile_count": 67}, 3000),
            rec("RecordDiscardTile", {"seat": 2, "tile": "9m", "moqie": False}, 4000),
            # 上家（座 3）打 2m，我吃 1m2m3m（从手牌拿 1m 和 3m）
            rec("RecordDealTile", {"seat": 3, "tile": "3z", "left_tile_count": 66}, 4500),
            rec("RecordDiscardTile", {"seat": 3, "tile": "2m", "moqie": True}, 5000),
            rec("RecordChiPengGang", {
                "seat": 2, "type": 0, "tiles": ["1m", "2m", "3m"],
                "froms": [2, 3, 2], "scores": [25000] * 4, "liqibang": 0,
            }, 6000),
            rec("RecordDiscardTile", {"seat": 2, "tile": "4s", "moqie": True}, 7000),
            rec("RecordDealTile", {"seat": 0, "tile": "1p", "left_tile_count": 65}, 7500),
            rec("RecordDiscardTile", {"seat": 0, "tile": "1p", "moqie": True}, 8000),
            rec("RecordDealTile", {"seat": 1, "tile": "2p", "left_tile_count": 64}, 8500),
            rec("RecordDiscardTile", {"seat": 1, "tile": "2p", "moqie": True}, 9000),
            rec("RecordDealTile", {"seat": 3, "tile": "3p", "left_tile_count": 63}, 9500),
            rec("RecordDiscardTile", {"seat": 3, "tile": "3p", "moqie": True}, 10000),
            rec("RecordDealTile", {"seat": 2, "tile": "7p", "left_tile_count": 62}, 10500),
            rec("RecordAnGangAddGang", {"seat": 2, "tiles": "9s", "type": 3,
                                        "doras": ["5z", "1p"]}, 11000),
        ]
        p = paipu.load_doc(doc(acts), me=2)
        kinds = [d.kind for d in p.decisions]
        self.assertEqual(kinds, ["dahai", "chi", "dahai", "ankan"])

        chi = p.decisions[1]
        self.assertEqual(chi.action, "2m")
        self.assertEqual(len(chi.state["hand"]), 13)
        self.assertEqual(chi.state["melds"][0], [])

        after_chi = p.decisions[2]
        self.assertEqual(after_chi.state["melds"][0][0]["type"], "chi")
        self.assertEqual(after_chi.state["melds"][0][0]["from"], 1)  # 座 3 → 相对 1（上家）
        self.assertEqual(len(after_chi.state["hand"]), 11)

        ankan = p.decisions[3]
        self.assertEqual(len(ankan.state["hand"]), 11)   # 暗杠前：手里 11 张
        self.assertEqual(len(ankan.state["dora"]), 1)    # 杠后新宝牌还没翻
        self.assertEqual(p.melds[2][-1]["type"], "ankan")
        self.assertEqual(len(p.dora), 2)
        self.assertEqual(len(p.hands[2]), 7)             # 杠后手里 7 张

    def test_old_format_rejected(self):
        with self.assertRaises(paipu.PaipuError):
            paipu.load_doc({"data": {"data": {"records": []}}}, me=0)

    def test_mjai_stream(self):
        acts = [
            new_round(0),
            rec("RecordDealTile", {"seat": 0, "tile": "1z", "left_tile_count": 69}, 500),
            rec("RecordDiscardTile", {"seat": 0, "tile": "9p", "moqie": True}, 1500),
        ]
        p = paipu.load_doc(doc(acts), me=2)
        types = [x["type"] for x in p.mjai]
        self.assertEqual(types[:3], ["start_kyoku", "tsumo", "dahai"])
        self.assertEqual(p.mjai[0]["tehais"][2][0], "1m")


class TestAlign(unittest.TestCase):
    def test_search_offset(self):
        dec = [T0 + 100, T0 + 120, T0 + 140]
        frames = [(1, T0 + 99.5), (2, T0 + 119.5), (3, T0 + 139.5), (4, T0 + 200)]
        off, score = align.search_offset(dec, [t for _, t in frames], -10, 10)
        self.assertAlmostEqual(off, -0.5, delta=0.2)
        self.assertGreater(score, 0.6)

    def test_assign_and_offsets(self):
        decisions = [
            {"abs_t": T0 + 100, "kyoku": 0, "t": 100, "kind": "dahai", "seat": 2,
             "action": "4p", "tiles": ["4p"], "state": {}, "extra": {}},
            {"abs_t": T0 + 130, "kyoku": 0, "t": 130, "kind": "dahai", "seat": 2,
             "action": "3p", "tiles": ["3p"], "state": {}, "extra": {}},
            {"abs_t": T0 + 300, "kyoku": 1, "t": 300, "kind": "dahai", "seat": 2,
             "action": "2p", "tiles": ["2p"], "state": {}, "extra": {}},
        ]
        frames = [(1, T0 + 99.5), (2, T0 + 129.5), (3, T0 + 299.5)]
        offsets = align.estimate_offsets(decisions, frames)
        self.assertAlmostEqual(offsets[0]["offset"], -0.5, delta=0.3)
        rows = align.assign(decisions, frames, offsets)
        self.assertEqual([r["frame"] for r in rows], [1, 2, 3])
        self.assertTrue(all(r["conf"] > 0.5 for r in rows))


class TestBridgeSnapshot(unittest.TestCase):
    def test_chi_only_from_left_seat(self):
        so = Path(__file__).resolve().parents[1] / "build" / "librp.so"
        eng = bridge.Engine(str(so), 4)
        st = dict(me=0, bakaze="E", jikaze="E", kyoku=1, honba=0, kyotaku=0,
                  scores=[25000] * 4,
                  hand=["2m", "3m", "1p", "2p", "3p", "4p", "5p", "6p", "7p", "8p", "9p", "E", "E"],
                  melds=[[], [], [], []], rivers=[[], [], [], []],
                  dora=["9s"], ura=[], wall_left=70, phase=3, last_tsumo=None,
                  last_discard="1m", last_discard_seat=3,
                  riichi=[False] * 4, riichi_accepted=[False] * 4, doras_seen=0)
        for seat in (1, 2):
            s2 = dict(st); s2["last_discard_seat"] = seat
            _, mask, _ = bridge.encode_state(eng, s2)
            self.assertFalse(any(mask[38:41]), f"chi must be illegal from seat {seat}")
        _, mask, _ = bridge.encode_state(eng, st)
        self.assertTrue(any(mask[38:41]), "chi must be legal from left seat 3")


class TestPipeline(unittest.TestCase):
    def test_end_to_end_prefill(self):
        acts = [
            new_round(0),
            rec("RecordDealTile", {"seat": 0, "tile": "1z", "left_tile_count": 69}, 500),
            rec("RecordDiscardTile", {"seat": 0, "tile": "9p", "moqie": True}, 1500),
            rec("RecordDealTile", {"seat": 1, "tile": "2z", "left_tile_count": 68}, 2000),
            rec("RecordDiscardTile", {"seat": 1, "tile": "8p", "moqie": True}, 2600),
            rec("RecordDealTile", {"seat": 2, "tile": "4s", "left_tile_count": 67}, 3000),
            rec("RecordDiscardTile", {"seat": 2, "tile": "9m", "moqie": False}, 4000),
        ]
        d = doc(acts)
        p = paipu.load_doc(d, me=2)
        self.assertEqual(len(p.decisions), 1)
        root = Path(tempfile.mkdtemp())
        sess = session.new_session(str(root), "s1", {"fps": 2})
        session.save_frame(sess, 1, b"fake", ts=p.decisions[0].abs_t - 0.5)
        pj = root / "p.json"
        pj.write_text(json.dumps(d), encoding="utf-8")
        res = pipeline.run(str(pj), sess, me=2, apply=True)
        self.assertEqual(res["summary"]["n_matched"], 1)
        self.assertEqual(res["summary"]["written"], 1)
        sc = session.load_sidecar(sess, 1)
        self.assertEqual(sc["action"], "9m")
        self.assertEqual(sc["auto"]["dora"], ["P"])
        self.assertEqual(sc["auto_meta"]["source"], "paipu")


if __name__ == "__main__":
    unittest.main()
