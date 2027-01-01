"""MiaiEngine 适配器的离线单测：不加载真实权重，用 Fake session 验证增量同步、
回滚快照/分片重建、错误降级与 46 维动作概率映射。"""
from __future__ import annotations

import copy
import unittest
from unittest import mock

from tools.advisor import bridge, miai_engine
from tools.advisor.miai_engine import MiaiEngine, map_entries, _reply_name

SELF_TILES = ["1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m",
              "1p", "2p", "3p", "E"]


def _start(kyoku=1, honba=0, dora="1m"):
    return {
        "type": "start_kyoku", "bakaze": "E", "kyoku": kyoku, "honba": honba,
        "dora_marker": dora,
        "tehais": [list(SELF_TILES), ["1p"] * 13, ["2p"] * 13, ["3p"] * 13],
        "scores": [25000] * 4,
    }


def _events(n=6, kyoku=1):
    ev = [_start(kyoku=kyoku)]
    for i in range(1, n):
        ev.append({"type": "tsumo", "actor": (i % 3) + 1, "pai": f"{i}m"})
    return ev


class FakeSession:
    def __init__(self, world):
        self.world = world
        self.events = []
        self.closed = False

    def feed(self, ev):
        if self.world.feed_error:
            raise RuntimeError("feed boom")
        self.events.append(copy.deepcopy(ev))
        self.world.feed_calls.append(ev)
        idx = len(self.events) - 1
        res = {"acted": idx in self.world.act_indices}
        if res["acted"]:
            res["reply"] = copy.deepcopy(self.world.reply)
            res["chosen_action"] = self.world.chosen_action
            res["top_k"] = copy.deepcopy(self.world.top_k)
        return res

    def apply_event_only(self, ev):
        if self.world.apply_error:
            raise RuntimeError("apply boom")
        self.events.append(copy.deepcopy(ev))
        self.world.apply_calls.append(ev)

    def export_cache(self):
        if self.world.export_error:
            raise RuntimeError("export boom")
        self.world.exports += 1
        return {"prefix": copy.deepcopy(self.events)}

    def import_cache(self, cache):
        if self.world.import_error:
            return False
        if cache["prefix"] != self.events:
            return False
        self.world.imports += 1
        return True

    def close(self):
        self.closed = True
        self.world.sessions.append(self)


class FakeModel:
    def __init__(self, world):
        self.world = world

    def new_mjai_session(self, seat=0, bot="B", top_k=48):
        ses = FakeSession(self.world)
        self.world.created.append(ses)
        return ses


class World:
    def __init__(self):
        self.act_indices = set()
        self.reply = {"type": "dahai", "pai": "9m"}
        self.chosen_action = 3
        self.top_k = [
            {"action_id": 1, "prob": 0.7, "label": "dahai_9m",
             "mjai": {"type": "dahai", "pai": "9m"}},
            {"action_id": 2, "prob": 0.2, "label": "dahai_1m",
             "mjai": {"type": "dahai", "pai": "1m"}},
            {"action_id": 3, "prob": 0.05, "label": "dahai_5mr",
             "mjai": {"type": "dahai", "pai": "5mr"}},
            {"action_id": 4, "prob": 0.05, "label": "pon",
             "mjai": {"type": "pon"}},
        ]
        self.feed_error = False
        self.apply_error = False
        self.export_error = False
        self.import_error = False
        self.feed_calls = []
        self.apply_calls = []
        self.created = []
        self.sessions = []
        self.exports = 0
        self.imports = 0


class EngineTestBase(unittest.TestCase):
    def make_engine(self, world, **kw):
        with mock.patch.object(miai_engine, "load_library", return_value=object()), \
                mock.patch.object(miai_engine, "load_model", return_value=FakeModel(world)):
            return MiaiEngine(**kw)


class TestMapEntries(unittest.TestCase):
    def test_map_entries_all_action_families(self):
        entries = [
            {"prob": 0.40, "label": "dahai_2m", "mjai": {"type": "dahai", "pai": "2m"}},
            {"prob": 0.20, "label": "dahai_5pr", "mjai": {"type": "dahai", "pai": "5pr"}},
            {"prob": 0.10, "label": "reach_dahai_1m",
             "mjai": {"type": "reach_dahai", "pai": "1m"}},
            {"prob": 0.05, "label": "chi_low", "mjai": {"type": "chi"}},
            {"prob": 0.04, "label": "chi_mid", "mjai": {"type": "chi"}},
            {"prob": 0.03, "label": "chi_high", "mjai": {"type": "chi"}},
            {"prob": 0.02, "label": "pon", "mjai": {"type": "pon"}},
            {"prob": 0.01, "label": "kan", "mjai": {"type": "kan"}},
            {"prob": 0.005, "label": "ron", "mjai": {"type": "ron"}},
            {"prob": 0.004, "label": "none", "mjai": {"type": "none"}},
            {"prob": 0.003, "label": "ryukyoku", "mjai": {"type": "ryukyoku"}},
            {"prob": 0.002, "label": "bogus", "mjai": {"type": "bogus"}},
            {"prob": 0.001, "label": "bad_tile", "mjai": {"type": "dahai", "pai": "??"}},
        ]
        q = map_entries(entries)
        self.assertEqual(len(q), 46)
        self.assertAlmostEqual(q[bridge.tile_id("2m")], 0.40)
        self.assertAlmostEqual(q[bridge.tile_id("5pr")], 0.20)
        self.assertAlmostEqual(q[37], 0.10)
        self.assertAlmostEqual(q[38], 0.05)
        self.assertAlmostEqual(q[39], 0.04)
        self.assertAlmostEqual(q[40], 0.03)
        self.assertAlmostEqual(q[41], 0.02)
        self.assertAlmostEqual(q[42], 0.01)
        self.assertAlmostEqual(q[43], 0.005)
        self.assertAlmostEqual(q[45], 0.004)
        self.assertAlmostEqual(q[44], 0.003)
        # 未知类型/非法牌名被忽略，不应产生额外概率。
        self.assertAlmostEqual(sum(q), 0.40 + 0.20 + 0.10 + 0.05 + 0.04 + 0.03
                               + 0.02 + 0.01 + 0.005 + 0.004 + 0.003)

    def test_reply_names(self):
        self.assertEqual(_reply_name({"type": "dahai", "pai": "7p"}), "7p")
        self.assertEqual(_reply_name({"type": "reach"}), "立直")
        self.assertEqual(_reply_name({"type": "reach_dahai", "pai": "1m"}), "立直")
        self.assertEqual(_reply_name({"type": "chi"}), "吃")
        self.assertEqual(_reply_name({"type": "pon"}), "碰")
        self.assertEqual(_reply_name({"type": "kakan"}), "杠")
        self.assertEqual(_reply_name({"type": "ron"}), "和了")
        self.assertEqual(_reply_name({"type": "tsumo"}), "和了")
        self.assertEqual(_reply_name({"type": "ryukyoku"}), "九种九牌")
        self.assertEqual(_reply_name({"type": "none"}), "过")
        self.assertIsNone(_reply_name(None))


class TestSyncAdvice(EngineTestBase):
    def test_incremental_sync_sanitizes_and_maps_advice(self):
        w = World()
        w.act_indices = {1}
        eng = self.make_engine(w)
        ev = _events(4)
        stats = eng.sync(ev[:2])
        self.assertEqual(stats["fed"], 2)
        self.assertTrue(stats["ok"])
        self.assertFalse(stats["pending"])
        # 别家手牌被 sanitize 掩码，自家保持不变。
        first_fed = w.feed_calls[0]
        self.assertEqual(first_fed["tehais"][0], SELF_TILES)
        self.assertEqual(first_fed["tehais"][1], ["?"] * 13)
        self.assertEqual(first_fed["tehais"][2], ["?"] * 13)
        mask = [0] * 46
        for name in ("1m", "9m", "3p"):
            mask[bridge.tile_id(name)] = 1
        mask[41] = 1
        mask[45] = 1
        adv = eng.advice(mask, top_n=5)
        self.assertIsNotNone(adv)
        self.assertEqual(adv["engine"], "miai")
        self.assertEqual(adv["top"][:2], [("9m", 0.7), ("1m", 0.2)])
        self.assertEqual(adv["top"][2], ("3p", 0.0))
        # 5mr 不在 mask 中，被过滤；special 按 mask 保留并带上 0 概率项。
        self.assertEqual(dict(adv["special"]), {"碰": 0.05, "过": 0.0})
        self.assertEqual(adv["reply_name"], "9m")
        self.assertEqual(adv["chosen_action"], 3)
        # 再喂两个事件（未 acted）：旧 decision 过期，advice 返回 None。
        stats = eng.sync(ev)
        self.assertEqual(stats["fed"], 4)
        self.assertIsNone(eng.advice(mask))

    def test_advice_none_when_pending_disabled_or_short_mask(self):
        w = World()
        w.act_indices = {1}
        eng = self.make_engine(w)
        ev = _events(3)
        eng.sync(ev[:2])
        self.assertIsNone(eng.advice([0] * 10))
        eng.sync(ev)
        self.assertIsNone(eng.advice([0] * 10))

    def test_new_hand_replaces_session_without_full_replay(self):
        w = World()
        eng = self.make_engine(w)
        hand_a = _events(3, kyoku=1)
        eng.sync(hand_a)
        self.assertEqual(len(eng.fed), 3)
        hand_b = _events(3, kyoku=2)
        eng.sync(hand_b)
        self.assertEqual(len(eng.fed), 3)
        # 新 session 只喂了第二手的事件（旧 session 被关闭）。
        self.assertEqual(len(w.created), 2)
        self.assertTrue(w.created[0].closed)
        self.assertEqual([e.get("kyoku") for e in w.created[1].events[:1]], [2])
        self.assertEqual(eng.counts.get("rollbacks"), 1)

    def test_empty_live_events_resets(self):
        w = World()
        eng = self.make_engine(w)
        eng.sync(_events(3))
        stats = eng.sync([])
        self.assertEqual(stats["fed"], 0)
        self.assertEqual(eng.fed, [])
        self.assertEqual(eng.snapshots, [])
        self.assertFalse(eng.describe()["pending"])
        eng.sync(_events(2, kyoku=3))
        self.assertEqual(len(eng.fed), 2)
        self.assertEqual(w.created[-1].events[0]["kyoku"], 3)


    def test_large_first_sync_is_chunked_to_keep_frame_budget(self):
        w = World()
        eng = self.make_engine(w, snapshot_every=2, rebuild_budget=3, catchup_budget=4)
        ev = _events(10)
        s1 = eng.sync(ev)
        self.assertTrue(s1["pending"])
        self.assertFalse(s1["ok"])
        self.assertEqual(s1["fed"], 4)
        self.assertEqual(eng.counts.get("catchups"), 1)
        self.assertIsNone(eng.advice([1] * 46))
        s2 = eng.sync(ev)
        self.assertEqual(s2["fed"], 7)
        self.assertTrue(s2["pending"])
        s3 = eng.sync(ev)
        self.assertEqual(s3["fed"], 10)
        self.assertFalse(s3["pending"])
        self.assertTrue(s3["ok"])
        self.assertEqual(eng.describe()["fed"], 10)

    def test_reset_then_large_catchup_is_chunked(self):
        w = World()
        eng = self.make_engine(w, snapshot_every=2, rebuild_budget=2, catchup_budget=4)
        eng.sync(_events(4))
        eng.reset()
        ev = _events(8)
        s1 = eng.sync(ev)
        self.assertTrue(s1["pending"])
        self.assertEqual(s1["fed"], 4)
        s2 = eng.sync(ev)
        self.assertEqual(s2["fed"], 6)
        self.assertTrue(s2["pending"])
        s3 = eng.sync(ev)
        self.assertEqual(s3["fed"], 8)
        self.assertFalse(s3["pending"])
        self.assertTrue(s3["ok"])


class TestRollback(EngineTestBase):
    def test_snapshot_restore_after_late_rewrite(self):
        w = World()
        w.act_indices = {9}
        eng = self.make_engine(w, snapshot_every=2, rebuild_budget=2)
        ev = _events(10)
        for k in range(2, 11, 2):
            stats = eng.sync(ev[:k])
            self.assertTrue(stats["ok"], stats)
        self.assertEqual(eng.counts.get("snapshots"), 5)
        self.assertEqual(eng.describe()["fed"], 10)
        # LiveModel 原地修正第 10 个事件（index 9）：快照 8 仍匹配前缀。
        live = ev[:9] + [{"type": "tsumo", "actor": 2, "pai": "9p"}]
        stats = eng.sync(live)
        self.assertTrue(stats["ok"], stats)
        # 别家摸牌在喂给 MIAI 前已被掩码为 "?"（改写的牌名变化仍体现在前缀/快照里）。
        self.assertEqual(eng.fed[-1], {"type": "tsumo", "actor": 2, "pai": "?"})
        self.assertEqual(eng.counts.get("rollbacks"), 1)
        self.assertEqual(eng.counts.get("snapshot_restores"), 1)
        self.assertEqual(w.imports, 1)
        self.assertEqual(len(w.apply_calls), 8)
        # 恢复后只补喂 2 个事件（8 -> 10）。
        self.assertEqual(stats["fed"], 10)
        adv = eng.advice([1 if i in (bridge.tile_id("9m"), bridge.tile_id("1m")) else 0
                          for i in range(46)], top_n=5)
        self.assertIsNotNone(adv)
        self.assertEqual(adv["top"][0][0], "9m")

    def test_missing_snapshot_rebuilds_in_budgeted_chunks(self):
        w = World()
        eng = self.make_engine(w, snapshot_every=2, rebuild_budget=2)
        ev = _events(6)
        for k in range(2, 7, 2):
            eng.sync(ev[:k])
        # 改写事件 0/1（start_kyoku 同局同本场、但牌面修正），所有旧快照都失效。
        new0 = _start(kyoku=1, honba=0, dora="9p")
        new1 = {"type": "tsumo", "actor": 2, "pai": "9p"}
        live = [new0, new1] + ev[2:]
        s1 = eng.sync(live)
        self.assertTrue(s1["pending"])
        self.assertFalse(s1["ok"])
        self.assertEqual(s1["fed"], 2)
        self.assertIsNone(eng.advice([1] * 46))
        s2 = eng.sync(live)
        self.assertTrue(s2["pending"])
        self.assertEqual(s2["fed"], 4)
        s3 = eng.sync(live)
        self.assertFalse(s3["pending"])
        self.assertTrue(s3["ok"])
        self.assertEqual(s3["fed"], 6)
        self.assertEqual(eng.counts.get("rebuilds"), 1)
        self.assertEqual(eng.counts.get("rebuild_done"), 1)
        self.assertEqual(eng.describe()["fed"], 6)
        self.assertTrue(eng.describe()["synced"])
        # 重放重建后喂进去的正是改写后的事件，且 sanitize 生效。
        self.assertEqual(w.created[-1].events[0]["dora_marker"], "9p")
        self.assertEqual(w.created[-1].events[0]["tehais"][1], ["?"] * 13)

    def test_import_cache_rejected_falls_back_to_rebuild(self):
        w = World()
        w.import_error = True
        eng = self.make_engine(w, snapshot_every=2, rebuild_budget=10)
        ev = _events(6)
        for k in range(2, 7, 2):
            eng.sync(ev[:k])
        live = ev[:5] + [{"type": "tsumo", "actor": 2, "pai": "8p"}]
        stats = eng.sync(live)
        self.assertTrue(stats["ok"], stats)
        self.assertEqual(eng.counts.get("snapshot_restore_errors"), 1)
        self.assertEqual(eng.counts.get("rebuild_done"), 1)
        self.assertEqual(len(eng.fed), 6)

    def test_export_error_does_not_break_sync(self):
        w = World()
        w.export_error = True
        eng = self.make_engine(w)
        stats = eng.sync(_events(3))
        self.assertTrue(stats["ok"])
        self.assertGreaterEqual(eng.counts.get("snapshot_export_errors"), 1)
        self.assertIn("export_cache:", eng.last_error)


class TestErrors(EngineTestBase):
    def test_feed_error_falls_back_then_disables_and_reset_recovers(self):
        w = World()
        w.feed_error = True
        eng = self.make_engine(w, max_consecutive_errors=2)
        s1 = eng.sync(_events(3))
        self.assertEqual(s1["fallback"], "error")
        self.assertFalse(s1["ok"])
        self.assertTrue(s1["pending"])
        self.assertEqual(eng.counts.get("errors"), 1)
        self.assertFalse(eng.disabled)
        s2 = eng.sync(_events(3))
        self.assertEqual(s2["fallback"], "error")
        self.assertTrue(eng.disabled)
        self.assertEqual(eng.counts.get("disabled"), 1)
        s3 = eng.sync(_events(3))
        self.assertTrue(s3["disabled"])
        self.assertEqual(s3["fallback"], "disabled")
        self.assertIsNone(eng.advice([1] * 46))
        w.feed_error = False
        eng.reset()
        self.assertFalse(eng.disabled)
        s4 = eng.sync(_events(3))
        self.assertTrue(s4["ok"], s4)
        self.assertEqual(s4["fed"], 3)

    def test_apply_error_during_restore_degrades_to_rebuild(self):
        w = World()
        eng = self.make_engine(w, snapshot_every=2, rebuild_budget=10)
        ev = _events(6)
        for k in range(2, 7, 2):
            eng.sync(ev[:k])
        w.apply_error = True
        live = ev[:5] + [{"type": "tsumo", "actor": 2, "pai": "8p"}]
        stats = eng.sync(live)
        # 快照恢复 apply 失败 → 新 session 重置并按重建路径补喂（apply_error 只影响旧路径）。
        self.assertEqual(eng.counts.get("snapshot_restore_errors"), 1)
        self.assertTrue(stats["ok"], stats)
        self.assertEqual(len(eng.fed), 6)

    def test_snapshot_restore_refills_in_budget_chunks(self):
        w = World()
        w.act_indices = {5}
        eng = self.make_engine(w, snapshot_every=2, rebuild_budget=1)
        ev = _events(6)
        for k in range(2, 7, 2):
            self.assertTrue(eng.sync(ev[:k])["ok"])
        # 改写最后一个事件：最佳快照为 4，剩余差异 2 个事件 > budget=1。
        live = ev[:5] + [{"type": "tsumo", "actor": 2, "pai": "9p"}]
        mask = [1 if i in (bridge.tile_id("9m"), bridge.tile_id("1m")) else 0
                for i in range(46)]
        s1 = eng.sync(live)
        self.assertTrue(s1["pending"], s1)
        self.assertFalse(s1["ok"])
        self.assertEqual(s1["fed"], 5)
        self.assertEqual(eng.counts.get("snapshot_restores"), 1)
        # 补喂期间 advice 不可用 → live_watch fallback 到 ONNX，不阻塞当帧。
        self.assertIsNone(eng.advice(mask, top_n=5))
        s2 = eng.sync(live)
        self.assertFalse(s2["pending"], s2)
        self.assertTrue(s2["ok"])
        self.assertEqual(s2["fed"], 6)
        self.assertEqual(eng.counts.get("snapshot_restores"), 1)
        self.assertEqual(eng.counts.get("rebuild_done"), 1)
        adv = eng.advice(mask, top_n=5)
        self.assertIsNotNone(adv)
        self.assertEqual(adv["top"][0][0], "9m")

    def test_rollback_during_pending_refill_reuses_snapshot(self):
        w = World()
        w.act_indices = {5}
        eng = self.make_engine(w, snapshot_every=2, rebuild_budget=1)
        ev = _events(6)
        for k in range(2, 7, 2):
            self.assertTrue(eng.sync(ev[:k])["ok"])
        # 改写已喂过的事件 4（快照 4 仍匹配），补喂 budget=1 后仍 pending。
        live1 = ev[:4] + [{"type": "tsumo", "actor": 3, "pai": "9p"}, ev[5]]
        self.assertTrue(eng.sync(live1)["pending"])
        live2 = ev[:4] + [{"type": "tsumo", "actor": 1, "pai": "8p"}, ev[5]]
        s2 = eng.sync(live2)
        self.assertTrue(s2["pending"], s2)
        self.assertEqual(s2["fed"], 5)
        self.assertEqual(eng.counts.get("snapshot_restores"), 2)
        # 待补喂期间再次回滚不应从 0 硬重建，而是继续用前缀快照。
        self.assertEqual(eng.counts.get("rebuild_restarts", 0), 0)
        s3 = eng.sync(live2)
        self.assertTrue(s3["ok"], s3)
        self.assertEqual(s3["fed"], 6)
        self.assertEqual(eng.counts.get("rebuild_done"), 1)


if __name__ == "__main__":
    unittest.main()
