"""RiichiLM 外部适配器（tools/ext_riichilm.py）单测。

不加载 409MB 真实权重：用一个实现相同行协议的假 serve-mjai 子进程，验证
feed/act/end_game/重拉/超时/崩溃信息。真权重端到端冒烟由
RH_RIICHILM_LIVE=1 开启（需要 /tmp/venv-riichilm 与权重）。
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import textwrap
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.join(os.path.dirname(HERE), "tools")
if TOOLS not in sys.path:
    sys.path.insert(0, TOOLS)

import ext_riichilm  # noqa: E402

FAKE_SERVER = textwrap.dedent(
    """
    import json, sys, time
    seat = int(sys.argv[1])
    mode = sys.argv[2] if len(sys.argv) > 2 else "ok"
    first = ["1m"]
    for line in sys.stdin:
        ev = json.loads(line)
        t = ev.get("type")
        if t == "end_game":
            break
        if t == "start_kyoku" and isinstance(ev.get("tehais"), list):
            first = list(ev["tehais"][seat])
        if mode == "crash" and t == "start_kyoku":
            print("fake server exploded", file=sys.stderr, flush=True)
            sys.exit(3)
        if mode == "slow" and t == "tsumo" and ev.get("actor") == seat:
            time.sleep(5)
        if t == "tsumo" and ev.get("actor") == seat:
            out = {"type": "dahai", "actor": seat, "pai": first[0], "tsumogiri": False}
        elif t == "reach" and ev.get("actor") == seat:
            out = {"type": "dahai", "actor": seat, "pai": "2m", "tsumogiri": False}
        elif t == "dahai" and ev.get("actor") != seat:
            out = {"type": "none"}
        else:
            out = {"type": "none"}
        print(json.dumps(out), flush=True)
    """
)


class FakeAgent(ext_riichilm.RiichiLMAgent):
    """子进程换成假 serve-mjai；其余（锁步读写、状态机）与真实适配器一致。"""

    def __init__(self, seat, spec, script, mode="ok", repo=None):
        self._fake_script = script
        self._fake_mode = mode
        self._fake_repo = repo
        super().__init__(seat, spec)

    def _repo(self):
        return self._fake_repo

    def _command(self):
        return [sys.executable, self._fake_script, str(self.seat), self._fake_mode]


def _make_repo():
    d = tempfile.mkdtemp(prefix="rh_fakerepo_")
    os.makedirs(os.path.join(d, "src", "mahjong"))
    return d


def _make_fake():
    d = tempfile.mkdtemp(prefix="rh_fakesrv_")
    script = os.path.join(d, "fake_server.py")
    with open(script, "w") as f:
        f.write(FAKE_SERVER)
    weights = os.path.join(d, "dummy.pt")
    with open(weights, "wb") as f:
        f.write(b"")
    return script, weights


class UnmatchedTest(unittest.TestCase):
    """不依赖 riichienv：act 的无回复/无可匹配路径。"""

    def test_act_none_reply_is_pass_not_unmatched(self):
        ag = ext_riichilm.RiichiLMAgent.__new__(ext_riichilm.RiichiLMAgent)
        ag.seat = 1
        ag._pending = None
        ag.n_act_fail = 0

        class A:
            def __init__(self, t):
                self.action_type = t

        pass_a = A("PASS")
        self.assertIs(ag.act(object(), [A("PON"), pass_a]), pass_a)
        self.assertEqual(ag.n_act_fail, 0)
        self.assertIsNone(ag.act(object(), [A("PON")]))

    def test_act_conversion_failure_counts(self):
        ag = ext_riichilm.RiichiLMAgent.__new__(ext_riichilm.RiichiLMAgent)
        ag.seat = 2
        ag._pending = {"type": "dahai", "actor": 2, "pai": "1m", "tsumogiri": True}
        ag.n_act_fail = 0

        class Obs:
            def select_action_from_mjai(self, s):
                return None

        class A:
            action_type = "DAHAI"

        self.assertIsNone(ag.act(Obs(), [A()]))
        self.assertEqual(ag.n_act_fail, 1)
        self.assertIsNone(ag._pending)


class FakeServerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.repo = _make_repo()
        cls.script, cls.weights = _make_fake()

    def _agent(self, mode="ok", seat=0):
        return FakeAgent(seat, {"kind": "l", "path": self.weights,
                                "label": "l:dummy.pt"},
                         self.script, mode, repo=self.repo)

    def test_lockstep_reply_and_end_game(self):
        ag = self._agent()
        try:
            ag.feed({"type": "start_game"})
            # 假服务端回 none；n_replies 只数动作行
            self.assertEqual(ag.n_replies, 0)
            ag.feed({"type": "start_kyoku"})
            ag.feed({"type": "tsumo", "actor": 0, "pai": "1m"})
            self.assertEqual(ag.n_replies, 1)
            self.assertEqual(ag._pending["type"], "dahai")
            self.assertGreater(ag.load_seconds, 0)
            ag.end_game()
            self.assertIsNone(ag._proc)
            self.assertIsNone(ag._pending)
        finally:
            ag.close()

    def test_restart_on_new_game(self):
        ag = self._agent()
        try:
            ag.feed({"type": "start_game"})
            self.assertEqual(ag.n_restarts, 1)
            ag.feed({"type": "end_game"})
            self.assertIsNone(ag._proc)
            ag.feed({"type": "start_game"})
            self.assertEqual(ag.n_restarts, 2)
            ag.feed({"type": "tsumo", "actor": 0, "pai": "1m"})
            self.assertEqual(ag.n_replies, 1)
        finally:
            ag.close()

    def test_restart_on_start_game_without_end_game(self):
        ag = self._agent()
        try:
            ag.feed({"type": "start_game"})
            ag.feed({"type": "start_game"})
            self.assertEqual(ag.n_restarts, 2)
        finally:
            ag.close()

    def test_crash_reports_stderr(self):
        ag = self._agent(mode="crash")
        try:
            ag.feed({"type": "start_game"})
            with self.assertRaises(RuntimeError) as cm:
                ag.feed({"type": "start_kyoku"})
            msg = str(cm.exception)
            self.assertIn("riichilm stderr", msg)
            self.assertIn("fake server exploded", msg)
        finally:
            ag.close()

    def test_timeout(self):
        old = os.environ.get("RH_RIICHILM_TIMEOUT")
        os.environ["RH_RIICHILM_TIMEOUT"] = "0.8"
        ag = self._agent(mode="slow")
        try:
            ag.feed({"type": "start_game"})
            t0 = time.time()
            with self.assertRaises(RuntimeError) as cm:
                ag.feed({"type": "tsumo", "actor": 0, "pai": "1m"})
            self.assertIn("超时", str(cm.exception))
            self.assertLess(time.time() - t0, 4.0)
        finally:
            os.environ.pop("RH_RIICHILM_TIMEOUT", None)
            if old is not None:
                os.environ["RH_RIICHILM_TIMEOUT"] = old
            ag.close()

    def test_missing_weights_clear_error(self):
        with self.assertRaises(FileNotFoundError) as cm:
            FakeAgent(0, {"kind": "l", "path": "/nonexistent/riichilm.pt",
                          "label": "l:x"}, self.script, repo=self.repo)
        self.assertIn("权重不存在", str(cm.exception))


def _riichienv_available():
    try:
        import riichienv  # noqa: F401
    except Exception:  # noqa: BLE001
        return False
    return True


@unittest.skipUnless(_riichienv_available(), "需要 riichienv")
class RealEnvTest(unittest.TestCase):
    """用真实 RiichiEnv(2) 的局面驱动适配器（服务端仍是假子进程）。"""

    @classmethod
    def setUpClass(cls):
        import riichienv
        cls.RiichiEnv = riichienv.RiichiEnv
        cls.repo = _make_repo()
        cls.script, cls.weights = _make_fake()

    def test_discard_action_from_reply(self):
        from riichienv import convert
        env = self.RiichiEnv(2)
        obs_map = env.reset()
        ag = FakeAgent(0, {"kind": "l", "path": self.weights,
                           "label": "l:dummy.pt"},
                       self.script, repo=self.repo)
        try:
            import json as _json
            for ev in env.mjai_log:
                ag.feed(ev)
            obs = obs_map[0]
            la = obs.legal_actions()
            act = ag.act(obs, la)
            self.assertIsNotNone(act)
            # riichienv 0.4.11 的弃牌 action_type 是 DISCARD（to_mjai 才是 dahai）
            self.assertTrue(str(act.action_type).upper().endswith(("DISCARD", "DAHAI")))
            # Action 没有 __eq__，按 (action_type, tile) 比对
            self.assertTrue(any(str(a.action_type) == str(act.action_type)
                                and getattr(a, "tile", None) == getattr(act, "tile", None)
                                for a in la))
            self.assertEqual(ag.n_act_fail, 0)
        finally:
            ag.close()

    def test_pass_returned_explicitly(self):
        env = self.RiichiEnv(2)
        obs_map = env.reset()
        obs = obs_map[0]
        la = obs.legal_actions()
        # 构造一个只有 PASS 的局面不现实，直接验证无 pending 时 act 返回 PASS
        ag = FakeAgent(0, {"kind": "l", "path": self.weights,
                           "label": "l:dummy.pt"},
                       self.script, repo=self.repo)
        try:
            for ev in env.mjai_log:
                ag.feed(ev)
            ag._pending = None

            class A:
                action_type = "PASS"

            pass_a = A()
            self.assertIs(ag.act(obs, [pass_a]), pass_a)
        finally:
            ag.close()


def _live_enabled():
    if os.environ.get("RH_RIICHILM_LIVE") != "1":
        return False
    base = ext_riichilm.DEFAULT_PYTHON
    weights = os.environ.get(
        "RH_RIICHILM_WEIGHTS", "/tmp/io_repos/weights/riichilm-base-1m.pt")
    return os.path.isfile(base) and os.path.isfile(weights)


@unittest.skipUnless(_riichienv_available() and _live_enabled(),
                     "需 RH_RIICHILM_LIVE=1 + /tmp/venv-riichilm + 权重")
class LiveWeightTest(unittest.TestCase):
    """真实权重 + 真实 serve-mjai：完整对 3×random 的一局（需显式开启）。"""

    def test_full_game_vs_random(self):
        import random
        import riichienv
        weights = os.environ.get(
            "RH_RIICHILM_WEIGHTS", "/tmp/io_repos/weights/riichilm-base-1m.pt")
        ag = ext_riichilm.create_agent(
            0, {"kind": "l", "path": weights, "label": "l:riichilm"})
        try:
            env = riichienv.RiichiEnv(2)
            rng = random.Random(7)
            obs_map = env.reset()
            fed = 0
            steps = 0
            while not env.done() and steps < 5000:
                log = env.mjai_log
                while fed < len(log):
                    ag.feed(log[fed])
                    fed += 1
                acts = {}
                for pid, o in obs_map.items():
                    la = o.legal_actions()
                    if not la:
                        continue
                    if pid == 0:
                        a = ag.act(o, la)
                        if a is None:
                            a = next((x for x in la
                                      if str(x.action_type).upper().endswith("PASS")), la[0])
                        acts[pid] = a
                    else:
                        acts[pid] = rng.choice(la)
                obs_map = env.step(acts)
                steps += 1
            ag.end_game()
            self.assertTrue(env.done())
            st = ag.stats()
            self.assertGreater(st["decision_calls"], 10)
            self.assertEqual(st["n_act_fail"], 0)
            self.assertGreater(st["n_replies"], 10)
        finally:
            ag.close()


if __name__ == "__main__":
    unittest.main()
