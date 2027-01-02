"""RiichiLM 外部适配器：`tools/rh_table.py` 的 `l:<权重路径>` 引擎。

RiichiLM（github.com/Draft12138/RiichiLM, commit c74c6b0）是 Qwen3 LoRA SFT 的
麻雀策略模型（代码 Apache-2.0，权重 CC-BY-NC-4.0，仅非商用研究）。它自带
`python -m mahjong serve-mjai` 的 MJAI bot，本适配器为每个座位起一个子进程：

    stdin  <- 逐条 JSON（riichienv 的 mjai_log 事件，与 OurAgent.feed 同一套）
    stdout -> 每输入一条事件回一行；mjai-standard 协议下非决策点回
              {"type":"none"}，决策点回动作事件（dahai / reach / pon / chi ...）

`feed()` 发送事件并同步读取这一行回复，把非 none 的动作挂起；
`act(obs, legal_actions)` 用 `riichienv_ours.make_rh_action`（即
`obs.select_action_from_mjai` + 副露红五兜底）把挂起动作转成 riichienv Action，
转换失败返回 None，由 rh_table 记 n_unmatched 并兜底 PASS。

子进程读到 end_game 会直接退出；每局结束 `end_game()` 回收进程，下一局第一次
`feed()`（start_game）自动重新拉起。服务端依赖 RiichiLM 自带的 riichienv 0.4.10
（有 `env.live_remaining` 等属性，`~/.venvs/riichienv` 的 0.4.11 没有），所以子
进程用单独的 venv：

    RH_RIICHILM_PYTHON  子进程解释器（默认 /tmp/venv-riichilm/bin/python）
    RH_RIICHILM_REPO    RiichiLM 源码目录（默认 /tmp/io_repos/RiichiLM，需含 src/）
    RH_RIICHILM_DEVICE  serve-mjai --device（默认 auto：有 CUDA 用 cuda:0，否则 cpu）
    RH_RIICHILM_TIMEOUT 单条回复超时秒数（默认 300；模型首次加载也计入第一次回复）
    RH_RIICHILM_TEMPERATURE  采样温度（默认 0，贪心）
    RH_RIICHILM_TOP_P   默认 1.0
    RH_RIICHILM_SEED    torch 采样种子（默认 20261204）
    RH_RIICHILM_END_TIMEOUT  等待子进程退出的秒数（默认 30）

依赖体积：单独 venv 约 ~120MB（除复用 ~/.venvs/riichienv 的 torch 2.12.1 /
lightning 外，transformers 5.19.0 + tokenizers + safetensors + lightning-fabric +
hydra-core + omegaconf + psutil + maturin 构建的 riichienv 0.4.10 wheel）。
权重 409MB 在 /tmp/io_repos/weights/，不进仓库。
"""
from __future__ import annotations

import collections
import json
import os
import queue
import subprocess
import sys
import threading
import time

try:  # rh_table 把 tools/ 塞进 sys.path 后以顶层模块导入
    from riichienv_ours import make_rh_action
except ImportError:  # 以 tools.ext_riichilm 导入（单测）
    from tools.riichienv_ours import make_rh_action

DEFAULT_PYTHON = "/tmp/venv-riichilm/bin/python"
DEFAULT_REPO = "/tmp/io_repos/RiichiLM"


def _env_float(name, default):
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return float(raw)


class RiichiLMAgent:
    """一个座位一个 `mahjong serve-mjai` 子进程；跨局复用（每局重拉进程）。"""

    def __init__(self, seat, spec):
        self.seat = int(seat)
        self.spec = dict(spec or {})
        self.path = os.path.abspath(self.spec["path"])
        self.label = self.spec.get("label") or f"l:{os.path.basename(self.path)}"
        if not os.path.isfile(self.path):
            raise FileNotFoundError(
                f"RiichiLM 权重不存在: {self.path}（应从 HF Draft12138/RiichiLM-Base "
                "下载到 /tmp/io_repos/weights/，不要提交进仓库）"
            )
        self.n_unmatched = 0  # rh_table 会自己覆盖；这里仅作默认属性
        self.n_act_fail = 0
        self.n_replies = 0
        self.n_events = 0
        self.n_restarts = 0
        self.load_seconds = None
        self.decision_latencies = []  # 决策动作回复的等待秒数
        self._proc = None
        self._q = None
        self._pending = None
        self._game_seen = False
        self._load_pending_since = None
        self._stderr = collections.deque(maxlen=80)
        self._stderr_thread = None
        self._start()

    # ------------------------------------------------------------------ 子进程
    def _python(self):
        return os.environ.get("RH_RIICHILM_PYTHON") or (
            DEFAULT_PYTHON if os.path.isfile(DEFAULT_PYTHON) else sys.executable)

    def _repo(self):
        return os.environ.get("RH_RIICHILM_REPO") or DEFAULT_REPO

    def _command(self):
        cmd = [
            self._python(), "-m", "mahjong", "serve-mjai",
            "--model", f"weights:{self.path}",
            "--mode", "hanchan",  # rh_table 默认 --game-mode 2 = 4p-red-half
            "--protocol", "mjai-standard",
            "--seat", str(self.seat),
            "--device", os.environ.get("RH_RIICHILM_DEVICE", "auto"),
            "--temperature", os.environ.get("RH_RIICHILM_TEMPERATURE", "0"),
            "--top-p", os.environ.get("RH_RIICHILM_TOP_P", "1.0"),
            "--seed", os.environ.get("RH_RIICHILM_SEED", "20261204"),
        ]
        return cmd

    def _start(self):
        repo = self._repo()
        if not os.path.isdir(os.path.join(repo, "src", "mahjong")):
            raise FileNotFoundError(
                f"RiichiLM 源码目录不可用: {repo}（设 RH_RIICHILM_REPO 指向 clone）")
        env = dict(os.environ)
        env["PYTHONPATH"] = os.path.join(repo, "src") + (
            os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        env.setdefault("OMP_NUM_THREADS", "2")
        self._stderr.clear()
        self._proc = subprocess.Popen(
            self._command(), cwd=repo, env=env,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", bufsize=1,
        )
        q = queue.Queue()
        self._q = q
        threading.Thread(target=self._read_stdout, args=(self._proc.stdout, q),
                         daemon=True).start()
        self._stderr_thread = threading.Thread(
            target=self._read_stderr, args=(self._proc.stderr,), daemon=True)
        self._stderr_thread.start()
        self._pending = None
        self._game_seen = False
        self._load_pending_since = time.time()
        self.n_restarts += 1

    @staticmethod
    def _read_stdout(stream, q):
        try:
            for line in stream:
                q.put(line)
        except Exception:  # noqa: BLE001 - 子进程被杀时管道关闭
            pass
        finally:
            q.put(None)

    def _read_stderr(self, stream):
        try:
            for line in stream:
                self._stderr.append(line.rstrip("\n"))
        except Exception:  # noqa: BLE001
            pass

    def _alive(self):
        return self._proc is not None and self._proc.poll() is None

    def _stderr_tail(self, n=30):
        return "\n".join(list(self._stderr)[-n:])

    def _stop(self, wait=30.0):
        proc, self._proc = self._proc, None
        self._q = None
        self._pending = None
        self._game_seen = False
        self._load_pending_since = None
        if proc is None:
            return
        try:
            if proc.poll() is None:
                try:
                    proc.stdin.write('{"type":"end_game"}\n')
                    proc.stdin.flush()
                except Exception:  # noqa: BLE001 - 进程可能已退出
                    pass
                try:
                    proc.wait(timeout=wait)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    try:
                        proc.wait(timeout=5)
                    except Exception:  # noqa: BLE001
                        pass
        finally:
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                try:
                    stream.close()
                except Exception:  # noqa: BLE001
                    pass

    def _fail(self, message):
        tail = self._stderr_tail()
        self._stop(wait=1.0)
        if tail:
            message += f"\n--- riichilm stderr ---\n{tail}"
        return RuntimeError(message)

    def _write(self, event):
        proc = self._proc
        try:
            proc.stdin.write(json.dumps(event, ensure_ascii=False) + "\n")
            proc.stdin.flush()
        except (BrokenPipeError, OSError, ValueError) as exc:
            raise self._fail(f"RiichiLM 子进程管道已关闭: {exc}") from exc

    def _read_reply(self, timeout):
        q = self._q
        try:
            line = q.get(timeout=timeout)
        except queue.Empty:
            raise self._fail(f"等待 RiichiLM 回复超时（{timeout:.0f}s）") from None
        if line is None:
            code = None
            proc = self._proc
            if proc is not None:
                try:
                    code = proc.wait(timeout=5)
                except Exception:  # noqa: BLE001
                    pass
            raise self._fail(
                f"RiichiLM 子进程退出 rc={code}（末条事件之前它已停止输出）")
        try:
            reply = json.loads(line)
        except ValueError as exc:
            raise self._fail(f"RiichiLM 输出非 JSON: {line[:200]!r}") from exc
        if not isinstance(reply, dict):
            raise self._fail(f"RiichiLM 输出不是 JSON 对象: {line[:200]!r}")
        return reply

    # ------------------------------------------------------------------ 契约
    def feed(self, event):
        """送入一条 MJAI 事件并同步吃掉服务端这一行的回复。"""
        if not isinstance(event, dict):
            return
        kind = event.get("type")
        if kind == "end_game":
            # serve-mjai 读到 end_game 直接 break 退出，不回行。
            self._stop(wait=_env_float("RH_RIICHILM_END_TIMEOUT", 30.0))
            return
        if self._proc is None or not self._alive():
            self._stop(wait=1.0)
            self._start()
        elif kind == "start_game" and self._game_seen:
            # 上一局没有收到 end_game（异常收尾）时不能复用旧局面。
            self._stop(wait=5.0)
            self._start()
        if kind == "start_game":
            self._game_seen = True
        self._write(event)
        self.n_events += 1
        t0 = time.time()
        reply = self._read_reply(_env_float("RH_RIICHILM_TIMEOUT", 300.0))
        dt = time.time() - t0
        if self._load_pending_since is not None:
            # 模型在 serve-mjai 启动阶段加载；第一条回复把启动+加载时间一起算进来
            self.load_seconds = time.time() - self._load_pending_since
            self._load_pending_since = None
        rtype = reply.get("type")
        if rtype not in (None, "none"):
            self._pending = reply
            self.n_replies += 1
            self.decision_latencies.append(dt)
            if len(self.decision_latencies) > 1000:
                del self.decision_latencies[:500]

    def act(self, obs, legal_actions):
        """把服务端最近一次动作回复转成 riichienv Action；失败返回 None。"""
        reply, self._pending = self._pending, None
        if reply is None:
            # 服务端对这些决策点明确回了 {"type":"none"}（不鸣牌/不立直）或没有
            # 对应事件：有 PASS 就显式 PASS，不算未匹配。
            return next((a for a in legal_actions
                         if str(getattr(a, "action_type", "")).upper().endswith("PASS")), None)
        try:
            act = make_rh_action(obs, reply)
        except Exception as exc:  # noqa: BLE001 - 转换失败按未匹配处理
            act = None
            if self.n_act_fail < 5:
                print(f"[riichilm] seat={self.seat} act 转换异常: "
                      f"{type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        if act is None:
            self.n_act_fail += 1
            if self.n_act_fail <= 8:
                legal = [str(getattr(a, "action_type", a)) for a in legal_actions][:10]
                summary = {k: reply[k] for k in ("type", "pai", "actor") if k in reply}
                print(f"[riichilm] seat={self.seat} 回复无法匹配合法动作: "
                      f"reply={summary} legal={legal}", file=sys.stderr, flush=True)
        return act

    def end_game(self):
        self._stop(wait=_env_float("RH_RIICHILM_END_TIMEOUT", 30.0))

    def close(self):
        self._stop(wait=10.0)

    # ------------------------------------------------------------------ 诊断
    def stats(self):
        lat = self.decision_latencies
        return {
            "seat": self.seat, "label": self.label,
            "load_seconds": None if self.load_seconds is None else round(self.load_seconds, 2),
            "n_events": self.n_events, "n_replies": self.n_replies,
            "n_restarts": self.n_restarts, "n_act_fail": self.n_act_fail,
            "decision_calls": len(lat),
            "mean_decision_s": round(sum(lat) / len(lat), 3) if lat else None,
            "max_decision_s": round(max(lat), 3) if lat else None,
        }


def create_agent(seat, spec):
    """rh_table 入口：建一个 RiichiLM 适配器（立即拉起子进程并加载模型）。"""
    return RiichiLMAgent(seat, spec)
