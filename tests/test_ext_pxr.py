"""Offline tests for tools/ext_pxr.py (CPU only; GPU is not used).

Run from the repo root:
  ~/.venvs/riichienv/bin/python -m unittest tests.test_ext_pxr -v

The real-model tests run on the CPU when the PXR wheel is importable and the
weights exist (`PXR_WEIGHTS`, default /tmp/io_repos/weights/pxr_v1.3.pt); they
are skipped otherwise.  The fake-player tests need neither weights nor pxr.
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import ext_pxr  # noqa: E402

WEIGHTS = Path(os.environ.get("PXR_WEIGHTS", "/tmp/io_repos/weights/pxr_v1.3.pt"))


def _have_pxr() -> bool:
    try:
        ext_pxr.import_pxr()
        return True
    except Exception:  # noqa: BLE001
        return False


def _have_riichienv() -> bool:
    try:
        import riichienv  # noqa: F401, PLC0415
        return True
    except Exception:  # noqa: BLE001
        return False


class _Action:
    """Minimal riichienv Action stand-in (no _riichienv needed)."""

    def __init__(self, action_type="ActionType.DISCARD", tile=0, consume_tiles=()):
        self.action_type = action_type
        self.tile = tile
        self.consume_tiles = list(consume_tiles)

    def __repr__(self):
        return (f"Action({self.action_type}, tile={self.tile}, "
                f"consume_tiles={self.consume_tiles})")


class _Obs:
    def __init__(self, player_id=0):
        self.player_id = player_id


class _FakePlayer:
    def __init__(self, result=None, exc=None):
        self.result = result
        self.exc = exc
        self.ended = []
        self.acts = 0

    def act(self, obs):
        self.acts += 1
        if self.exc is not None:
            raise self.exc
        return self.result

    def end_game(self, game):
        self.ended.append(game)


class _RaisingEndPlayer(_FakePlayer):
    def end_game(self, game):
        raise RuntimeError("end_game failed")


class TestActionKey(unittest.TestCase):
    def test_same_action_matches_across_objects(self):
        a = _Action(tile=5)
        b = _Action(tile=5)
        self.assertNotEqual(a, b)
        self.assertEqual(ext_pxr.action_key(a), ext_pxr.action_key(b))

    def test_consumed_tiles_order_ignored(self):
        a = _Action("ActionType.CHI", tile=5, consume_tiles=[4, 6])
        b = _Action("ActionType.CHI", tile=5, consume_tiles=[6, 4])
        self.assertEqual(ext_pxr.action_key(a), ext_pxr.action_key(b))

    def test_distinguishes_type_and_tile(self):
        self.assertNotEqual(ext_pxr.action_key(_Action(tile=5)),
                            ext_pxr.action_key(_Action(tile=6)))
        self.assertNotEqual(ext_pxr.action_key(_Action("ActionType.DISCARD", 5)),
                            ext_pxr.action_key(_Action("ActionType.PON", 5)))
        self.assertNotEqual(ext_pxr.action_key(_Action("ActionType.CHI", 5, [4, 6])),
                            ext_pxr.action_key(_Action("ActionType.CHI", 5, [3, 6])))

    def test_handles_missing_tile(self):
        a = _Action("ActionType.PASS", tile=None, consume_tiles=[])
        self.assertEqual(ext_pxr.action_key(a),
                         ("ActionType.PASS", None, ()))


class TestAgent(unittest.TestCase):
    def _agent(self, result=None, exc=None, seat=1):
        player = _FakePlayer(result, exc)
        return ext_pxr.PxrAgent(seat, {"kind": "p", "path": "w.pt"}, player), player

    def test_act_returns_legal_action(self):
        act = _Action(tile=5)
        ag, player = self._agent(result=act)
        self.assertIs(ag.act(_Obs(1), [_Action(tile=5), _Action(tile=6)]), act)
        self.assertEqual(player.acts, 1)
        self.assertEqual((ag.n_act, ag.n_unmatched, ag.n_errors), (1, 0, 0))

    def test_act_rejects_illegal_action(self):
        ag, _ = self._agent(result=_Action(tile=7))
        self.assertIsNone(ag.act(_Obs(1), [_Action(tile=5), _Action(tile=6)]))
        self.assertEqual((ag.n_act, ag.n_unmatched, ag.n_errors), (0, 1, 0))

    def test_act_rejects_wrong_seat_without_calling_pxr(self):
        ag, player = self._agent(result=_Action(tile=5), seat=1)
        self.assertIsNone(ag.act(_Obs(2), [_Action(tile=5)]))
        self.assertEqual(player.acts, 0)
        self.assertEqual(ag.n_errors, 1)

    def test_act_exception_returns_none(self):
        ag, _ = self._agent(exc=RuntimeError("boom"))
        self.assertIsNone(ag.act(_Obs(1), [_Action(tile=5)]))
        self.assertEqual((ag.n_act, ag.n_unmatched, ag.n_errors), (0, 0, 1))

    def test_act_none_result_is_error(self):
        ag, _ = self._agent(result=None)
        self.assertIsNone(ag.act(_Obs(1), [_Action(tile=5)]))
        self.assertEqual(ag.n_errors, 1)

    def test_act_after_close_returns_none(self):
        ag, _ = self._agent(result=_Action(tile=5))
        ag.close()
        self.assertIsNone(ag.act(_Obs(1), [_Action(tile=5)]))
        self.assertEqual(ag.n_errors, 1)

    def test_feed_only_counts(self):
        ag, player = self._agent(result=_Action(tile=5))
        for ev in ({"type": "start_game"}, {"type": "dahai"}):
            ag.feed(ev)
        self.assertEqual(ag.n_events, 2)
        self.assertEqual(player.acts, 0)

    def test_end_game_drops_game_zero(self):
        ag, player = self._agent()
        ag.end_game()
        self.assertEqual(player.ended, [0])
        self.assertEqual(ag.n_errors, 0)

    def test_end_game_error_is_counted_not_raised(self):
        player = _RaisingEndPlayer()
        ag = ext_pxr.PxrAgent(0, {"kind": "p", "path": "w.pt"}, player)
        ag.end_game()
        self.assertEqual(ag.n_errors, 1)

    def test_close_is_idempotent(self):
        ag, player = self._agent()
        ag.close()
        ag.close()
        self.assertEqual(player.ended, [0])
        self.assertIsNone(ag.player)

    def test_describe_merges_player_description(self):
        player = _FakePlayer(result=_Action(tile=5))
        player.describe = lambda: {"device": "cpu", "kernels": False}
        ag = ext_pxr.PxrAgent(3, {"kind": "p", "path": "w.pt"}, player)
        d = ag.describe()
        self.assertEqual((d["seat"], d["kind"], d["device"]), (3, "pxr", "cpu"))


class TestCreateAgentConfig(unittest.TestCase):
    def _fake_pxr(self, loads, fail_first=False):
        class FakePxr:
            @staticmethod
            def load(path, device=None):
                loads.append((path, device))
                if fail_first and len(loads) == 1:
                    raise RuntimeError("CUDA out of memory")
                return _FakePlayer(result=_Action(tile=0))
        return FakePxr()

    def test_rejects_wrong_kind(self):
        with self.assertRaises(ValueError):
            ext_pxr.create_agent(0, {"kind": "x", "path": "/tmp/nope"})

    def test_rejects_missing_path(self):
        with self.assertRaises(ValueError):
            ext_pxr.create_agent(0, {"kind": "p"})

    def test_rejects_missing_weights(self):
        with self.assertRaises(FileNotFoundError):
            ext_pxr.create_agent(0, {"kind": "p", "path": "/nonexistent/pxr.pt"})

    def test_passes_device_from_env(self):
        loads = []
        with tempfile.NamedTemporaryFile(suffix=".pt") as f, \
                mock.patch.object(ext_pxr, "import_pxr", return_value=self._fake_pxr(loads)), \
                mock.patch.dict(os.environ, {"PXR_DEVICE": "cpu"}):
            ag = ext_pxr.create_agent(2, {"kind": "p", "path": f.name, "label": "p:x"})
        self.assertEqual(loads, [(f.name, "cpu")])
        self.assertEqual((ag.seat, ag.spec["label"]), (2, "p:x"))

    def test_unset_device_uses_pxr_auto(self):
        loads = []
        env = {k: v for k, v in os.environ.items() if k != "PXR_DEVICE"}
        with tempfile.NamedTemporaryFile(suffix=".pt") as f, \
                mock.patch.object(ext_pxr, "import_pxr", return_value=self._fake_pxr(loads)), \
                mock.patch.dict(os.environ, env, clear=True):
            ext_pxr.create_agent(0, {"kind": "p", "path": f.name})
        self.assertEqual(loads, [(f.name, None)])

    def test_auto_cuda_failure_retries_cpu(self):
        loads = []
        with tempfile.NamedTemporaryFile(suffix=".pt") as f, \
                mock.patch.object(ext_pxr, "import_pxr",
                                  return_value=self._fake_pxr(loads, fail_first=True)), \
                mock.patch.object(ext_pxr, "_cuda_available", return_value=True), \
                mock.patch.dict(os.environ, {}, clear=True):
            ext_pxr.create_agent(0, {"kind": "p", "path": f.name})
        self.assertEqual([dev for _, dev in loads], [None, "cpu"])

    def test_explicit_cuda_failure_raises(self):
        loads = []
        with tempfile.NamedTemporaryFile(suffix=".pt") as f, \
                mock.patch.object(ext_pxr, "import_pxr",
                                  return_value=self._fake_pxr(loads, fail_first=True)), \
                mock.patch.object(ext_pxr, "_cuda_available", return_value=True), \
                mock.patch.dict(os.environ, {"PXR_DEVICE": "cuda"}, clear=True):
            with self.assertRaises(RuntimeError):
                ext_pxr.create_agent(0, {"kind": "p", "path": f.name})
        self.assertEqual(loads, [(f.name, "cuda")])


@unittest.skipUnless(_have_riichienv() and _have_pxr() and WEIGHTS.is_file(),
                     f"needs riichienv + pxr-mahjong + weights at {WEIGHTS}")
class TestRealPxr(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import riichienv  # noqa: PLC0415
        cls.riichienv = riichienv

    def _agent(self, seat=0):
        with mock.patch.dict(os.environ, {"PXR_DEVICE": "cpu"}):
            return ext_pxr.create_agent(
                seat, {"kind": "p", "path": str(WEIGHTS), "label": "p:" + WEIGHTS.name})

    def test_action_keys_of_real_observations_are_stable(self):
        env = self.riichienv.RiichiEnv(game_mode=2)
        obs = env.reset()[0]
        keys_a = {ext_pxr.action_key(a) for a in obs.legal_actions()}
        keys_b = {ext_pxr.action_key(a) for a in obs.legal_actions()}
        self.assertTrue(keys_a)
        self.assertEqual(keys_a, keys_b)

    def test_act_returns_one_of_legal_actions(self):
        ag = self._agent(0)
        try:
            env = self.riichienv.RiichiEnv(game_mode=2)
            obs = env.reset()[0]
            legal = obs.legal_actions()
            act = ag.act(obs, legal)
            self.assertIsNotNone(act, "PXR returned no action")
            self.assertIn(ext_pxr.action_key(act), {ext_pxr.action_key(a) for a in legal})
            self.assertEqual((ag.n_act, ag.n_unmatched, ag.n_errors), (1, 0, 0))
        finally:
            ag.end_game()
            ag.close()

    def test_few_steps_are_all_legal(self):
        ag = self._agent(0)
        try:
            env = self.riichienv.RiichiEnv(game_mode=2)
            obs_map = env.reset()
            for _ in range(30):
                if env.done():
                    break
                acts = {}
                for pid, obs in obs_map.items():
                    legal = obs.legal_actions()
                    if not legal:
                        continue
                    if pid == 0:
                        act = ag.act(obs, legal)
                        self.assertIsNotNone(act, f"seat 0 failed at step: {ag.n_errors} errors")
                    else:
                        act = legal[0]
                    acts[pid] = act
                if not acts:
                    break
                obs_map = env.step(acts)
            self.assertEqual((ag.n_unmatched, ag.n_errors), (0, 0))
            self.assertGreater(ag.n_act, 0)
        finally:
            ag.end_game()
            ag.close()

    def test_end_game_then_new_game(self):
        ag = self._agent(0)
        try:
            env = self.riichienv.RiichiEnv(game_mode=2)
            for _ in range(2):
                obs = env.reset()[0]
                legal = obs.legal_actions()
                act = ag.act(obs, legal)
                self.assertIsNotNone(act)
                ag.end_game()
                env = self.riichienv.RiichiEnv(game_mode=2)
            self.assertEqual(ag.n_errors, 0)
        finally:
            ag.close()


if __name__ == "__main__":
    unittest.main()
