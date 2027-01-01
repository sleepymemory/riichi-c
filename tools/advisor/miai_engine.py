"""MIAI 原生引擎（Mikiri + riichi-4p-2613）在实时建议管线中的适配器（实验）。

设计要点
--------
* 事件增量喂给一个长期存活的 MIAI session（``new_mjai_session``），绝不每帧
  重放整手；每手/每局由 start_kyoku / 空事件流自动重建 session。
* ``LiveModel.events`` 是唯一事件源。LiveModel 会原地改写历史事件
  （立直插入 ``reach``、鸣牌换序/延迟自摸、重复牌剔除、dora 修正、自摸牌
  修复），因此每次同步都做前缀比对。发现 live 事件不再以已喂前缀开头时，
  优先从“最近事件前缀 + export_cache 快照”恢复：新 session →
  ``apply_event_only``（约 0.5ms/整手）→ ``import_cache``（约 7ms）→ 只补喂
  差异事件。缓存包不匹配/没有可用快照时，不阻塞 live：停用 MIAI、调用方
  fallback 到 ONNX，并在后续每帧最多补喂 ``rebuild_budget`` 个事件完成分片
  重建（默认 3 事件 ≈ 54ms/帧）。中盘首次出现/重置后若一帧已累积超过
  ``catchup_budget``（默认 4）个事件，同样先进入 pending 分片补喂，避免
  一次喂 69–79 个事件（reset 后首帧实测 1.2–1.5s）卡住 OCR 周期。
* ``sync`` / ``advice`` 永不向调用方抛异常；任何失败只置内部状态并计
  fallback 次数。连续失败 ``max_consecutive_errors`` 次后停用到 ``reset``。
* 动作概率映射到现有 46 维 advice 结构（与 ``suggest.pack_advice`` 同形）：
  非立直打牌按牌名聚合（手切+摸切），立直 = 所有 reach+dahai 之和，吃/碰/
  杠/和了/九种九牌/过按调用类型聚合；合法集合仍由 ``live_model.encode`` 的
  mask 给出，因此 ``special`` / ``legal_calls`` 与旧路径完全同口径。
* 许可：MIAI（Miai Mahjong by nanomena, https://riichi.miai.moe/）权重不在
  仓库内；本模块只在本地私有使用，不分发权重/衍生权重。
"""
from __future__ import annotations

import copy
import time
from collections import defaultdict, deque

from tools.advisor import bridge
from tools.riichienv_miai import DEFAULT_BOT, load_library, load_model, sanitize_event

SPECIAL_NAMES = (
    (37, "立直"), (38, "吃"), (39, "吃"), (40, "吃"), (41, "碰"),
    (42, "杠"), (43, "和了"), (44, "九种九牌"), (45, "过"),
)


def _pai_index(pai) -> int | None:
    """mjai 牌名（含 5mr/5pr/5sr）→ 46 维 advice 的牌下标 0..36。"""
    if not isinstance(pai, str):
        return None
    try:
        i = int(bridge.tile_id(pai))
    except Exception:  # noqa: BLE001
        return None
    return i if 0 <= i < 37 else None


def _chi_slot(label: str) -> int:
    label = str(label or "")
    if label.startswith("chi_low"):
        return 38
    if label.startswith("chi_mid"):
        return 39
    if label.startswith("chi_high"):
        return 40
    return 38


def map_entries(entries) -> list[float]:
    """MIAI top_k entries → 46 维概率（与 pack_advice 的 q 同形）。"""
    q = [0.0] * 46
    for ent in entries or []:
        mj = ent.get("mjai") or {}
        if not isinstance(mj, dict):
            continue
        p = float(ent.get("prob") or 0.0)
        typ = mj.get("type")
        label = str(ent.get("label") or "")
        if typ == "dahai":
            i = _pai_index(mj.get("pai"))
            if i is not None:
                q[i] += p
        elif typ == "reach_dahai":
            q[37] += p
        elif typ == "reach":
            q[37] += p
        elif typ == "chi":
            q[_chi_slot(label)] += p
        elif typ == "pon":
            q[41] += p
        elif typ in ("kan", "ankan", "kakan", "daiminkan"):
            q[42] += p
        elif typ in ("ron", "tsumo", "hora"):
            q[43] += p
        elif typ == "ryukyoku":
            q[44] += p
        elif typ in ("none", "pass"):
            q[45] += p
    return q


def _reply_name(reply) -> str | None:
    """MIAI reply → 显示用动作名（与 pick_one_action 的命名一致）。"""
    if not isinstance(reply, dict):
        return None
    typ = reply.get("type")
    if typ == "dahai":
        return reply.get("pai")
    if typ in ("reach", "reach_dahai"):
        return "立直"
    if typ == "chi":
        return "吃"
    if typ == "pon":
        return "碰"
    if typ in ("kan", "ankan", "kakan", "daiminkan"):
        return "杠"
    if typ in ("ron", "tsumo", "hora"):
        return "和了"
    if typ == "ryukyoku":
        return "九种九牌"
    if typ == "none":
        return "过"
    return None


class _Snapshot:
    __slots__ = ("events", "cache")

    def __init__(self, events, cache):
        self.events = events
        self.cache = cache


class MiaiEngine:
    """单个 seat 的 MIAI 实时适配器。一个进程/一个 live 会话一个实例。"""

    def __init__(self, seat: int = 0, bot: str = DEFAULT_BOT, top_k: int = 48,
                 max_snapshots: int = 4, snapshot_every: int = 8,
                 rebuild_budget: int = 3, catchup_budget: int = 4,
                 max_consecutive_errors: int = 3):
        self.seat = int(seat)
        self.bot = bot
        self.top_k = int(top_k)
        self.max_snapshots = int(max_snapshots)
        self.snapshot_every = max(1, int(snapshot_every))
        self.rebuild_budget = int(rebuild_budget)
        # 首次出现/重置后的追帧上限：LiveModel 在一帧里可能已经累积了几十
        # 个事件（重连/reset 后中盘首帧），一次喂完单核要 1–1.5s，会卡住 OCR。
        # 超过这个数就进入 pending 状态，按 rebuild_budget 分片补喂，期间建议
        # 走 ONNX fallback（pending 时 advice 返回 None）。
        self.catchup_budget = int(catchup_budget)
        self.max_consecutive_errors = int(max_consecutive_errors)
        self.lib = load_library()
        self.model = load_model(self.lib)
        self.session = None
        self.fed: list[dict] = []
        self.snapshots: list[_Snapshot] = []
        self.pending_rebuild = False
        self.restored_pending = False
        self.disabled = False
        self.consecutive_errors = 0
        self.last_error: str | None = None
        self.last_decision: dict | None = None
        self.last_sync: dict = {}
        self.last_advice_ms: float | None = None
        self.counts = defaultdict(int)
        self.feed_times = deque(maxlen=20000)
        self.sync_times = deque(maxlen=20000)
        self.advice_times = deque(maxlen=20000)
        self.feed_times_by_type = defaultdict(lambda: deque(maxlen=20000))
        self._new_session()

    # ------------------------------------------------------------------ lifecycle
    def _new_session(self):
        if self.session is not None:
            try:
                self.session.close()
            except Exception:  # noqa: BLE001
                pass
        self.session = self.model.new_mjai_session(
            seat=self.seat, bot=self.bot, top_k=self.top_k)

    def reset(self, clear_disabled: bool = True):
        """硬重置（live 帧超时重建 Tracker/LiveModel 时调用）。"""
        try:
            if self.session is not None:
                self.session.close()
        except Exception:  # noqa: BLE001
            pass
        self.session = None
        self.fed = []
        self.snapshots = []
        self.pending_rebuild = False
        self.restored_pending = False
        self.last_decision = None
        self.last_sync = {}
        if clear_disabled:
            self.disabled = False
            self.consecutive_errors = 0
        self._new_session()

    def close(self):
        try:
            if self.session is not None:
                self.session.close()
        except Exception:  # noqa: BLE001
            pass
        self.session = None

    # ------------------------------------------------------------------ helpers
    def _common_prefix(self, live: list[dict]) -> int:
        fed = self.fed
        n = 0
        m = min(len(fed), len(live))
        while n < m and fed[n] == live[n]:
            n += 1
        return n

    def _best_snapshot(self, live: list[dict]) -> _Snapshot | None:
        best = None
        for snap in self.snapshots:
            k = len(snap.events)
            if k > len(live):
                continue
            if best is not None and k <= len(best.events):
                continue
            ok = True
            for i in range(k):
                if snap.events[i] != live[i]:
                    ok = False
                    break
            if ok:
                best = snap
        return best

    def _restore_snapshot(self, snap: _Snapshot):
        self._new_session()
        for ev in snap.events:
            self.session.apply_event_only(ev)
        if not self.session.import_cache(snap.cache):
            # 理论上不会发生（同一库/模型/seat/前缀）；按无快照处理
            raise RuntimeError("import_cache rejected snapshot")
        self.fed = copy.deepcopy(snap.events)
        self.last_decision = None
        self.counts["snapshot_restores"] += 1

    def _record_feed(self, ev: dict, res: dict, idx: int, ms: float):
        self.counts["events_fed"] += 1
        self.feed_times.append(ms)
        self.feed_times_by_type[ev.get("type")].append(ms)
        if res.get("acted"):
            self.counts["acted"] += 1
            entries = res.get("top_k") or []
            self.last_decision = {
                "index": idx,
                "reply": copy.deepcopy(res.get("reply")),
                "chosen_action": res.get("chosen_action"),
                "entries": [
                    {
                        "action_id": x.get("action_id"),
                        "prob": float(x.get("prob") or 0.0),
                        "label": str(x.get("label") or ""),
                        "mjai": copy.deepcopy(x.get("mjai") or {}),
                    }
                    for x in entries
                ],
            }

    def _maybe_snapshot(self):
        if not self.fed:
            return
        if self.snapshots:
            last = self.snapshots[-1]
            if last.events == self.fed:
                return
            # 快照 export 约 12ms；每喂 snapshot_every 个事件才拍一次，
            # 4 个快照可覆盖最近 ~32 个事件，同时避免每事件都多付 12ms。
            if len(self.fed) - len(last.events) < self.snapshot_every:
                return
        try:
            cache = self.session.export_cache()
        except Exception as exc:  # noqa: BLE001
            self.counts["snapshot_export_errors"] += 1
            self.last_error = f"export_cache: {type(exc).__name__}: {exc}"
            return
        self.snapshots.append(_Snapshot(copy.deepcopy(self.fed), cache))
        while len(self.snapshots) > self.max_snapshots:
            self.snapshots.pop(0)
        self.counts["snapshots"] += 1

    # ------------------------------------------------------------------ sync
    def sync(self, live_events, budget: int | None = None) -> dict:
        """让 MIAI session 追上 ``LiveModel.events``。永不上抛。"""
        t0 = time.perf_counter()
        stats = {"ok": False, "fed": 0, "events": 0, "fallback": None,
                 "pending": False, "disabled": False}
        try:
            if self.disabled:
                stats["disabled"] = True
                stats["fallback"] = "disabled"
                return stats
            # 统一先 sanitize（对 LiveModel 已掩码的事件幂等）：前缀/快照比对
            # 与真正喂给 session 的事件必须是同一形态，否则调用方若传原始牌谱
            # 事件（别家手牌可见）会每帧误判为 rollback 并触发重建。
            live = [sanitize_event(ev, self.seat) for ev in (live_events or [])]
            stats["events"] = len(live)
            self._sync_inner(live, budget, stats)
            stats["pending"] = self.pending_rebuild
            stats["ok"] = (not self.pending_rebuild)
            self.consecutive_errors = 0
        except Exception as exc:  # noqa: BLE001
            self.counts["errors"] += 1
            self.consecutive_errors += 1
            self.last_error = f"{type(exc).__name__}: {exc}"
            stats["fallback"] = "error"
            stats["error"] = self.last_error
            try:
                self._new_session()
            except Exception:  # noqa: BLE001
                self.session = None
            self.fed = []
            self.snapshots = []
            self.pending_rebuild = True
            self.restored_pending = False
            self.last_decision = None
            if self.consecutive_errors >= self.max_consecutive_errors:
                self.disabled = True
                self.counts["disabled"] += 1
        finally:
            ms = (time.perf_counter() - t0) * 1000.0
            self.sync_times.append(ms)
            stats["sync_ms"] = ms
            stats["fed"] = len(self.fed)
            stats["pending"] = bool(self.pending_rebuild)
            stats["disabled"] = bool(self.disabled)
            stats.setdefault("fallback", None)
            self.last_sync = stats
        return stats

    def _sync_inner(self, live: list[dict], budget, stats: dict):
        if self.session is None:
            self._new_session()
        if not live:
            if self.fed or self.snapshots or self.pending_rebuild or self.last_decision:
                self._new_session()
            self.fed = []
            self.snapshots = []
            self.pending_rebuild = False
            self.restored_pending = False
            self.last_decision = None
            return

        if not self.fed and not self.pending_rebuild:
            # 新的一手/一局：旧 session 里的事件前缀与新事件无关
            if self.session is None:
                self._new_session()
            self.snapshots = []
            self.last_decision = None
        elif self.fed:
            n = self._common_prefix(live)
            if n < len(self.fed):
                self.counts["rollbacks"] += 1
                old = self.fed
                new0 = live[0]
                old0 = old[0]
                same_hand_start = (
                    isinstance(old0, dict) and isinstance(new0, dict)
                    and old0.get("type") == "start_kyoku"
                    and new0.get("type") == "start_kyoku"
                    and all(old0.get(k) == new0.get(k) for k in ("bakaze", "kyoku", "honba"))
                )
                if self.pending_rebuild and not self.restored_pending:
                    self._new_session()
                    self.fed = []
                    self.snapshots = []
                    self.last_decision = None
                    self.counts["rebuild_restarts"] += 1
                elif not same_hand_start:
                    self._new_session()
                    self.fed = []
                    self.snapshots = []
                    self.last_decision = None
                    # 换局/换手且前缀完全变了：也从分片补喂开始，避免一帧
                    # 内把整手事件喂完（150+ 事件 ≈ 2–3s）卡住 live。
                    self.pending_rebuild = True
                    self.restored_pending = False
                    self.counts["rebuilds"] += 1
                else:
                    snap = self._best_snapshot(live)
                    if snap is not None:
                        try:
                            self._restore_snapshot(snap)
                            # 快照恢复后只补喂剩余差异事件；若差异超过
                            # rebuild_budget，则分片补喂（pending），期间
                            # advice 返回 None，调用方 fallback 到 ONNX。
                            self.pending_rebuild = True
                            self.restored_pending = True
                        except Exception as exc:  # noqa: BLE001
                            self.last_error = f"snapshot restore: {type(exc).__name__}: {exc}"
                            self.counts["snapshot_restore_errors"] += 1
                            self._new_session()
                            self.fed = []
                            self.snapshots = []
                            self.last_decision = None
                            self.pending_rebuild = True
                            self.restored_pending = False
                    else:
                        self._new_session()
                        self.fed = []
                        self.snapshots = []
                        self.last_decision = None
                        self.pending_rebuild = True
                        self.restored_pending = False
                        self.counts["rebuilds"] += 1
        remaining = len(live) - len(self.fed)
        if remaining > 0:
            if self.pending_rebuild:
                lim = budget if budget is not None else self.rebuild_budget
            else:
                lim = budget if budget is not None else remaining
                if budget is None and remaining > self.catchup_budget:
                    # 中盘首帧/重置后追帧：不能一次喂完（单事件 ~17ms，几十个
                    # 事件会卡住 OCR 250ms 周期）。先进 pending 分片补，期间
                    # advice 返回 None，调用方自动 fallback ONNX。
                    lim = self.catchup_budget
                    self.pending_rebuild = True
                    self.restored_pending = False
                    self.counts["catchups"] += 1
            lim = max(0, min(int(lim), remaining))
            start = len(self.fed)
            for idx in range(start, start + lim):
                ev = copy.deepcopy(sanitize_event(live[idx], self.seat))
                t0 = time.perf_counter()
                res = self.session.feed(ev)
                self._record_feed(ev, res, idx, (time.perf_counter() - t0) * 1000.0)
                self.fed.append(ev)
                self.counts["feeds"] += 1
            if self.pending_rebuild:
                self.counts["rebuild_events"] += lim
                if len(self.fed) >= len(live):
                    self.pending_rebuild = False
                    self.restored_pending = False
                    self.counts["rebuild_done"] += 1
        if not self.pending_rebuild:
            self._maybe_snapshot()
        stats["fed"] = len(self.fed)

    # ------------------------------------------------------------------ advice
    def advice(self, mask, top_n: int = 5) -> dict | None:
        """当前决策的 advice（与 suggest.pack_advice 同形）。不可用时返回 None。"""
        t0 = time.perf_counter()
        try:
            if self.disabled or self.pending_rebuild or self.session is None:
                return None
            dec = self.last_decision
            if dec is None or dec.get("index") != len(self.fed) - 1:
                return None
            q = map_entries(dec.get("entries"))
            m = [bool(x) for x in mask]
            if len(m) < 46:
                return None
            legal = [i for i in range(37) if m[i]]
            legal.sort(key=lambda i: -q[i])
            top = [(bridge.tile_str(i), float(q[i])) for i in legal[:max(1, int(top_n))]]
            special = []
            for i, name in SPECIAL_NAMES:
                if m[i]:
                    special.append((name, float(q[i])))
            out = {
                "top": top,
                "special": special,
                "qmap": {bridge.tile_str(i): float(q[i]) for i in legal},
                "q_all": [float(x) for x in q],
                "mask": [1 if x else 0 for x in m],
                "q_span": float(q[legal[0]] - q[legal[-1]]) if legal else 0.0,
                "engine": "miai",
                "reply": copy.deepcopy(dec.get("reply")),
                "chosen_action": dec.get("chosen_action"),
                "reply_name": _reply_name(dec.get("reply")),
            }
            return out
        except Exception as exc:  # noqa: BLE001
            self.counts["advice_errors"] += 1
            self.last_error = f"advice: {type(exc).__name__}: {exc}"
            return None
        finally:
            ms = (time.perf_counter() - t0) * 1000.0
            self.advice_times.append(ms)
            self.last_advice_ms = ms

    def describe(self) -> dict:
        return {
            "fed": len(self.fed),
            "snapshots": len(self.snapshots),
            "pending": self.pending_rebuild,
            "disabled": self.disabled,
            "synced": (not self.pending_rebuild) and (not self.disabled),
        }

    def metrics(self) -> dict:
        def _pct(vals, p):
            xs = sorted(vals)
            if not xs:
                return None
            k = (len(xs) - 1) * p
            lo = int(k)
            hi = min(lo + 1, len(xs) - 1)
            return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)

        out = {k: int(v) for k, v in self.counts.items()}
        for name, dq in (("feed", self.feed_times), ("sync", self.sync_times),
                         ("advice", self.advice_times)):
            xs = list(dq)
            out[name] = {
                "n": len(xs),
                "p50": _pct(xs, 0.5), "p95": _pct(xs, 0.95),
                "max": max(xs) if xs else None,
                "mean": (sum(xs) / len(xs)) if xs else None,
            }
        out["feed_by_type"] = {
            str(k): {"n": len(v), "p50": _pct(list(v), 0.5),
                     "p95": _pct(list(v), 0.95), "max": max(v) if v else None}
            for k, v in self.feed_times_by_type.items() if v
        }
        out["last_error"] = self.last_error
        return out
