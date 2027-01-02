"""TanyaoDojo LeanACNet (HF ``bc_lean_g402.pkl``) adapter for ``tools/rh_table.py``.

The network architecture and observation layout are re-implemented from the
MIT-licensed TanyaoDojo core files (``jax_rl/obs_lean.py`` / ``net_lean.py``).
No code is copied from the AGPL-3.0 ``jax_rl/mjai_bot/`` bridge, and no
weights are stored in this repository: pass the weight path in the agent spec
(``t:<path>`` or plain path; see ``tools/rh_table.py``).

The adapter implements the external-agent contract:

    create_agent(seat, spec) -> ag
    ag.feed(event)                 # MJAI event dict
    ag.act(obs, legal_actions)     # riichienv Action | None
    ag.end_game() / ag.close()     # optional

It also accepts a spec-level ``"device"`` (or env ``TANYAO_DEVICE``) to pick
``cpu`` or ``cuda`` for the PyTorch forward path.
"""
from __future__ import annotations

import os
import pickle
import threading
from functools import lru_cache

import numpy as np

SUITS = "mps"
HONORS = "ESWNPFC"
FIVE_IDX = (4, 13, 22)
ORPHANS = (0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33)
SLOT_N = 87

# ---------------------------------------------------------------------------
# Tile id helpers
# ---------------------------------------------------------------------------
# LeanACNet uses 37 "slots" for hand/rivers: 0..33 normal tile types and
# 34..36 red fives of m/p/s.  riichienv uses 136 physical ids; 16/52/88 are
# the red fives; the 4 copies of a tile type are consecutive.


def mjai_tile_to_slot(p: str) -> int:
    """MJAI tile string -> 0..36 (red fives 34..36)."""
    if not p:
        raise ValueError("empty tile string")
    if p in HONORS:
        return 27 + HONORS.index(p)
    if len(p) == 2 and p[0].isdigit():
        return SUITS.index(p[1]) * 9 + int(p[0]) - 1
    if len(p) == 3 and p[0] == "5" and p[2] == "r":
        return 34 + SUITS.index(p[1])
    raise ValueError(f"bad mjai tile: {p!r}")


def physical_to_slot(t: int) -> int:
    """riichienv 136-based physical id -> 0..36 slot."""
    t = int(t)
    if t in (16, 52, 88):
        return 34 + t // 36
    if t < 108:
        suit = t // 36
        return suit * 9 + (t % 36) // 4
    return 27 + (t - 108) // 4


def slot_base34(slot: int) -> int:
    """Slot (red five slot folds onto its base five) -> 0..33 tile type."""
    slot = int(slot)
    if slot >= 34:
        return (slot - 34) * 9 + 4
    return slot


def is_red_slot(slot: int) -> bool:
    return 34 <= int(slot) <= 36


# ---------------------------------------------------------------------------
# Shanten / agari (independent implementation; validated against mahjax)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=200000)
def _suit_t(c):
    """For a 9-count suit tuple return best_t[m]: max taatsu for m melds."""
    if not any(c):
        return (0, -99, -99, -99, -99)
    i = 0
    while c[i] == 0:
        i += 1
    best = [-99] * 5
    cl = list(c)

    def merge(res, dm, dt):
        for m in range(5):
            t = res[m]
            if t < 0:
                continue
            if m + dm < 5 and t + dt > best[m + dm]:
                best[m + dm] = t + dt

    cl[i] -= 1
    merge(_suit_t(tuple(cl)), 0, 0)
    cl[i] += 1
    if cl[i] >= 3:
        cl[i] -= 3
        merge(_suit_t(tuple(cl)), 1, 0)
        cl[i] += 3
    if i <= 6 and cl[i + 1] > 0 and cl[i + 2] > 0:
        cl[i] -= 1
        cl[i + 1] -= 1
        cl[i + 2] -= 1
        merge(_suit_t(tuple(cl)), 1, 0)
        cl[i] += 1
        cl[i + 1] += 1
        cl[i + 2] += 1
    if cl[i] >= 2:
        cl[i] -= 2
        merge(_suit_t(tuple(cl)), 0, 1)
        cl[i] += 2
    if i <= 7 and cl[i + 1] > 0:
        cl[i] -= 1
        cl[i + 1] -= 1
        merge(_suit_t(tuple(cl)), 0, 1)
        cl[i] += 1
        cl[i + 1] += 1
    if i <= 6 and cl[i + 2] > 0:
        cl[i] -= 1
        cl[i + 2] -= 1
        merge(_suit_t(tuple(cl)), 0, 1)
        cl[i] += 1
        cl[i + 2] += 1
    return tuple(best)


@lru_cache(maxsize=100000)
def _honor_t_rec(c):
    if not any(c):
        return (0, -99, -99, -99, -99)
    i = 0
    while c[i] == 0:
        i += 1
    best = [-99] * 5
    cl = list(c)

    def merge(res, dm, dt):
        for m in range(5):
            t = res[m]
            if t < 0:
                continue
            if m + dm < 5 and t + dt > best[m + dm]:
                best[m + dm] = t + dt

    cl[i] -= 1
    merge(_honor_t_rec(tuple(cl)), 0, 0)
    cl[i] += 1
    if cl[i] >= 3:
        cl[i] -= 3
        merge(_honor_t_rec(tuple(cl)), 1, 0)
        cl[i] += 3
    if cl[i] >= 2:
        cl[i] -= 2
        merge(_honor_t_rec(tuple(cl)), 0, 1)
        cl[i] += 2
    return tuple(best)


def _decomp_all(hand):
    arrs = [_suit_t(tuple(hand[s * 9:(s + 1) * 9])) for s in range(3)]
    arrs.append(_honor_t_rec(tuple(hand[27:34])))
    dp = [0, -99, -99, -99, -99]
    for a in arrs:
        nd = [-99] * 5
        for m in range(5):
            if dp[m] < 0:
                continue
            for m2 in range(5 - m):
                if a[m2] < 0:
                    continue
                v = dp[m] + a[m2]
                if v > nd[m + m2]:
                    nd[m + m2] = v
        dp = nd
    return dp


def _norm_from(hand, p, total):
    n_set = min(total // 3, 4)
    dp = _decomp_all(hand)
    best = 99
    for m in range(min(n_set, 4) + 1):
        if dp[m] < 0:
            continue
        t = min(dp[m], n_set - m)
        v = 2 * n_set - 2 * m - t - p
        if v < best:
            best = v
    return best


def normal_shanten(hand):
    total = int(sum(hand))
    best = _norm_from(hand, 0, total)
    for i in range(34):
        if hand[i] >= 2:
            h = list(hand)
            h[i] -= 2
            v = _norm_from(h, 1, total)
            if v < best:
                best = v
    return best


def shanten(hand) -> int:
    """Standard shanten matching mahjax Shanten.number (complete hand = -1)."""
    hand = [int(x) for x in hand]
    n_pair = sum(1 for x in hand if x >= 2)
    n_kind = sum(1 for x in hand if x > 0)
    seven = 6 - n_pair + max(0, 7 - n_kind)
    op = [hand[i] for i in ORPHANS]
    okind = sum(1 for x in op if x > 0)
    opair = 1 if any(x >= 2 for x in op) else 0
    thirteen = 13 - okind - opair
    return min(normal_shanten(hand), seven, thirteen)


# ---------------------------------------------------------------------------
# Observation / tracker state rebuilt from MJAI events
# ---------------------------------------------------------------------------


class State:
    """Rebuilds the exact LeanACNet observation from an MJAI event stream."""

    def __init__(self, seat: int = 0):
        self.seat = int(seat)
        self._reset()
        # Representative defaults until start_kyoku.
        self.oya = self.seat
        self.round = 0
        self.scores = [250, 250, 250, 250]

    def _reset(self):
        self.hand37 = np.zeros(37, np.int16)
        self.rivers = [[] for _ in range(4)]  # slots 0..36, append-only
        self.melds = [[] for _ in range(4)]
        # meld: [kind, tiles34, target34, red_suits(set)]; kind one of
        # chi / pon / kan_open / kan_closed / kan_added
        self.dora_ind = []
        self.riichi = [False] * 4
        self.pending_reach = [False] * 4
        self.last_draw = -1
        self.forbidden34 = np.zeros(34, dtype=bool)
        self.waits = np.zeros(34, dtype=bool)
        self.furiten_pass = False
        self.live_draws = 0
        self.wall_shift = 0
        self.pending_rinshan = None  # (actor, add_wall_shift)
        self.kyotaku = 0
        self.honba = 0
        self.oya = 0
        self.round = 0
        self.scores = [250, 250, 250, 250]

    # -- derived -----------------------------------------------------------
    def hand34(self):
        h = self.hand37[:34].astype(np.int16).copy()
        for i, fi in enumerate(FIVE_IDX):
            h[fi] += self.hand37[34 + i]
        return h

    def _recompute_waits(self):
        h34 = self.hand34()
        if int(h34.sum()) % 3 != 1:
            return
        w = np.zeros(34, dtype=bool)
        for tt in range(34):
            if h34[tt] >= 4:
                continue
            hh = h34.copy()
            hh[tt] += 1
            if shanten(hh.tolist()) == -1:
                w[tt] = True
        self.waits = w

    def note_ron_passed(self):
        self.furiten_pass = True

    # -- events ------------------------------------------------------------
    def feed(self, ev: dict):
        ty = ev.get("type")
        me = self.seat
        if ty == "start_kyoku":
            self._reset()
            self.oya = int(ev.get("oya", 0))
            self.honba = int(ev.get("honba", 0))
            self.kyotaku = int(ev.get("kyotaku", 0))
            bakaze = str(ev.get("bakaze", "E"))
            bakaze_i = "ESWN".index(bakaze) if bakaze in "ESWN" else 0
            kyoku = int(ev.get("kyoku", 1))
            self.round = bakaze_i * 4 + (kyoku - 1)
            self.scores = [int(s) // 100 for s in ev.get("scores", [25000] * 4)]
            tehais = ev.get("tehais") or []
            if len(tehais) == 4:
                for pai in tehais[me]:
                    self.hand37[mjai_tile_to_slot(pai)] += 1
            dm = ev.get("dora_marker")
            if dm:
                self.dora_ind = [mjai_tile_to_slot(dm)]
            self.last_draw = -1
            if int(self.hand34().sum()) % 3 == 1:
                self._recompute_waits()
            return

        if ty == "tsumo":
            actor = int(ev.get("actor", 0))
            slot = mjai_tile_to_slot(ev.get("pai", ""))
            if self.pending_rinshan is not None and self.pending_rinshan[0] == actor:
                if self.pending_rinshan[1]:
                    self.wall_shift += 1
                self.pending_rinshan = None
            else:
                self.live_draws += 1
            if actor == me:
                self.hand37[slot] += 1
                self.last_draw = slot
                if not self.riichi[me]:
                    self.furiten_pass = False
            return

        if ty == "reach":
            actor = int(ev.get("actor", 0))
            self.pending_reach[actor] = True
            return

        if ty == "reach_accepted":
            actor = int(ev.get("actor", 0))
            self.riichi[actor] = True
            self.pending_reach[actor] = False
            self.scores[actor] -= 10
            self.kyotaku += 1
            return

        if ty == "dahai":
            actor = int(ev.get("actor", 0))
            slot = mjai_tile_to_slot(ev.get("pai", ""))
            self.rivers[actor].append(slot)
            self.pending_reach[actor] = False
            if actor == me:
                self.hand37[slot] -= 1
                self.forbidden34[:] = False
                self._recompute_waits()
            self.last_draw = -1
            return

        if ty == "dora":
            dm = ev.get("dora_marker")
            if dm:
                self.dora_ind.append(mjai_tile_to_slot(dm))
            return

        if ty in ("pon", "chi", "daiminkan", "ankan", "kakan"):
            actor = int(ev.get("actor", 0))
            pai_s = ev.get("pai")
            pai = mjai_tile_to_slot(pai_s) if pai_s else None
            cons = [mjai_tile_to_slot(p) for p in (ev.get("consumed") or [])]
            alltiles = list(cons) + ([pai] if pai is not None else [])
            reds = {s - 34 for s in alltiles if s >= 34}

            if actor == me:
                if ty == "kakan":
                    # consumed are the already-exposed pon tiles; `pai` is the
                    # added fourth tile taken from hand.
                    if pai is not None:
                        self.hand37[pai] -= 1
                else:
                    for s in cons:
                        self.hand37[s] -= 1

            if ty == "pon":
                tt = slot_base34(pai)
                self.melds[actor].append(["pon", [tt] * 3, tt, set(reds)])
                self.last_draw = -1
                if actor == me:
                    self.forbidden34[:] = False
                    self.forbidden34[tt] = True
            elif ty == "chi":
                tts = sorted(slot_base34(s) for s in alltiles)
                tt = slot_base34(pai)
                self.melds[actor].append(["chi", tts, tt, set(reds)])
                self.last_draw = -1
                if actor == me:
                    self.forbidden34[:] = False
                    ct = tt
                    self.forbidden34[ct] = True
                    if ct == tts[0] and ct % 9 <= 5:
                        self.forbidden34[ct + 3] = True
                    elif ct == tts[2] and ct % 9 >= 3:
                        self.forbidden34[ct - 3] = True
            elif ty == "daiminkan":
                tt = slot_base34(pai)
                if tt in FIVE_IDX:
                    reds.add(tt // 9)
                self.melds[actor].append(["kan_open", [tt] * 4, tt, set(reds)])
                self.pending_rinshan = (actor, True)
                self.last_draw = -1
            elif ty == "ankan":
                tt = slot_base34(cons[0]) if cons else slot_base34(pai)
                if tt in FIVE_IDX:
                    reds.add(tt // 9)
                self.melds[actor].append(["kan_closed", [tt] * 4, tt, set(reds)])
                self.wall_shift += 1
                self.pending_rinshan = (actor, False)
            elif ty == "kakan":
                tt = slot_base34(pai)
                if tt in FIVE_IDX:
                    reds.add(tt // 9)
                for m in self.melds[actor]:
                    if m[0] == "pon" and m[2] == tt:
                        m[0] = "kan_added"
                        m[1] = [tt] * 4
                        m[3] = set(m[3]) | reds
                        break
                self.pending_rinshan = (actor, True)
            if actor == me:
                self._recompute_waits()
            return

    # -- sync from riichienv observation (fills event-tracking gaps) ---------
    def sync_from_obs(self, obs):
        me = self.seat
        hand = getattr(obs, "hand", None)
        if hand is not None:
            h = np.zeros(37, np.int16)
            for t in hand:
                h[physical_to_slot(int(t))] += 1
            self.hand37 = h
        discards = getattr(obs, "discards", None)
        if discards is not None and len(discards) == 4:
            self.rivers = [
                [physical_to_slot(int(t)) for t in discards[p]] for p in range(4)
            ]
        melds = getattr(obs, "melds", None)
        if melds is not None and len(melds) == 4:
            newm = []
            for p in range(4):
                lst = []
                for m in melds[p]:
                    mt = str(getattr(m, "meld_type", "")).split(".")[-1].lower()
                    tiles = [int(t) for t in getattr(m, "tiles", [])]
                    called = getattr(m, "called_tile", None)
                    called = int(called) if called is not None else -1
                    base = [physical_to_slot(t) for t in tiles]
                    tts = sorted(slot_base34(v) for v in base)
                    reds = {v - 34 for v in base if v >= 34}
                    if mt == "chi":
                        kind = "chi"
                        tgt = (slot_base34(physical_to_slot(called))
                               if called >= 0 else tts[0])
                    elif mt == "pon":
                        kind = "pon"
                        tgt = (slot_base34(physical_to_slot(called))
                               if called >= 0 else tts[0])
                        tts = [tgt] * 3
                    elif mt in ("daiminkan", "ankan", "kakan"):
                        kind = {"daiminkan": "kan_open", "ankan": "kan_closed",
                                "kakan": "kan_added"}[mt]
                        tgt = (slot_base34(physical_to_slot(called))
                               if called >= 0 else tts[0])
                        tts = [tgt] * 4
                    else:
                        continue
                    lst.append([kind, tts, tgt, reds])
                newm.append(lst)
            self.melds = newm
        dora = getattr(obs, "dora_indicators", None)
        if dora is not None:
            self.dora_ind = [physical_to_slot(int(t)) for t in dora]
        rd = getattr(obs, "riichi_declared", None)
        if rd is not None and len(rd) == 4:
            for p in range(4):
                if rd[p] and not self.pending_reach[p]:
                    self.riichi[p] = True
        sc = getattr(obs, "scores", None)
        if sc is not None and len(sc) == 4:
            self.scores = [int(round(float(x) / 100.0)) for x in sc]
        sticks = getattr(obs, "riichi_sticks", None)
        if sticks is not None:
            try:
                self.kyotaku = int(sticks)
            except (TypeError, ValueError):
                pass
        if int(self.hand34().sum()) % 3 == 1:
            self._recompute_waits()

    # -- observation -------------------------------------------------------
    def observation(self):
        """Return (planes (34,20) float32, scalars (26,) float32)."""
        me = self.seat
        h34 = self.hand34()
        planes = np.zeros((34, 20), dtype=np.float32)
        for k in range(1, 5):
            planes[:, k - 1] = (h34 >= k)
        for i in range(3):
            if self.hand37[34 + i] > 0:
                planes[FIVE_IDX[i], 4] = 1.0
        if self.last_draw >= 0:
            planes[slot_base34(self.last_draw), 5] = 1.0

        for i in range(4):
            r = (me + i) % 4
            riv = self.rivers[r]
            cnt = np.zeros(34, dtype=np.float32)
            for v in riv:
                cnt[slot_base34(v)] += 1.0
            planes[:, 6 + i] = cnt / 4.0
            if riv:
                planes[slot_base34(riv[-1]), 10 + i] = 1.0
            mc = np.zeros(34, dtype=np.float32)
            for m in self.melds[r]:
                kind, tiles, target, _reds = m
                if kind == "chi":
                    for t in tiles:
                        mc[t] += 1.0
                elif kind == "pon":
                    mc[target] += 3.0
                else:
                    mc[target] += 4.0
            planes[:, 14 + i] = mc / 4.0

        vis = h34.astype(np.float32).copy()
        for r in range(4):
            for v in self.rivers[r]:
                vis[slot_base34(v)] += 1.0
            for m in self.melds[r]:
                kind, tiles, target, _reds = m
                if kind == "chi":
                    for t in tiles:
                        vis[t] += 1.0
                elif kind == "pon":
                    vis[target] += 3.0
                else:
                    vis[target] += 4.0
                if kind != "kan_closed":
                    vis[target] -= 1.0
        for d in self.dora_ind:
            vis[slot_base34(d)] += 1.0
        planes[:, 18] = vis / 4.0

        dc = np.zeros(34, dtype=np.float32)
        for d in self.dora_ind:
            dc[slot_base34(d)] += 1.0
        planes[:, 19] = dc / 4.0

        s = np.zeros(26, dtype=np.float32)
        for i in range(4):
            r = (me + i) % 4
            s[i] = 1.0 if self.riichi[r] else 0.0
            s[4 + i] = float(self.scores[r]) / 500.0
        s[8] = float(shanten(h34.tolist())) / 6.0
        own_river_types = {slot_base34(v) for v in self.rivers[me]}
        furiten = bool(self.furiten_pass) or any(
            self.waits[t] and t in own_river_types for t in range(34)
        )
        s[9] = 1.0 if furiten else 0.0
        s[10] = float(self.round) / 12.0
        s[11] = float(self.honba) / 10.0
        s[12] = float(self.kyotaku) / 10.0
        s[13 + (self.round // 4) % 4] = 1.0
        s[17 + ((me - self.oya) % 4)] = 1.0
        s[21] = (len(self.dora_ind) - 1) / 4.0
        reds_seen = 0
        for suit in range(3):
            rs = 34 + suit
            seen = any(rs in r for r in self.rivers)
            if not seen:
                seen = any(suit in m[3] for r in range(4) for m in self.melds[r])
            if not seen:
                seen = any(d == rs for d in self.dora_ind)
            if seen:
                reds_seen += 1
        s[22] = reds_seen / 3.0
        s[23] = len(self.melds[me]) / 4.0
        live_left = 70 - self.live_draws - self.wall_shift
        s[24] = 1.0 if live_left <= 0 else 0.0
        s[25] = live_left / 70.0
        return planes, s


# ---------------------------------------------------------------------------
# 87-slot action mask + riichienv action selection
# ---------------------------------------------------------------------------


def _atype(a) -> str:
    return str(getattr(a, "action_type", "")).split(".")[-1].upper()


def _atile(a):
    t = getattr(a, "tile", None)
    return int(t) if t is not None else None


def _aconsume(a):
    return [int(t) for t in (getattr(a, "consume_tiles", None) or [])]


def _chi_layout(consume_bases, tt):
    c = sorted(consume_bases)
    if c == [tt + 1, tt + 2]:
        return 0
    if c == [tt - 1, tt + 1]:
        return 1
    if c == [tt - 2, tt - 1]:
        return 2
    return -1


def _chi_pattern(a, tt):
    cons = [slot_base34(physical_to_slot(t)) for t in _aconsume(a)]
    return _chi_layout(cons, tt)


def _chi_slot(a, tt):
    pat = _chi_pattern(a, tt)
    if pat < 0:
        return -1
    red = any(physical_to_slot(t) >= 34 for t in _aconsume(a))
    return 78 + 2 * pat + (1 if red else 0)


def _find_drawn_discard(state, discards, drawn_tid):
    if drawn_tid is not None:
        for a in discards:
            if _atile(a) == drawn_tid:
                return a
    ld = state.last_draw
    if ld >= 0:
        for a in discards:
            t = _atile(a)
            if t is not None and physical_to_slot(t) == ld:
                return a
    return None


def _shanten_after_discard(state, slot):
    h = state.hand34().tolist()
    base = slot_base34(slot)
    h[base] -= 1
    return shanten(h)


def _slot_forbidden(state, slot):
    return bool(state.forbidden34[slot_base34(slot)])


def build_mask(state: State, legal_actions, drawn_tid=None):
    """Build the 87-slot LeanACNet mask from legal riichienv actions."""
    la = list(legal_actions or [])
    types = [_atype(a) for a in la]
    mask = np.zeros(SLOT_N, dtype=bool)
    me = state.seat

    discards = [a for a, t in zip(la, types) if t == "DISCARD"]
    if discards:
        if state.riichi[me]:
            if _find_drawn_discard(state, discards, drawn_tid) is not None:
                mask[71] = True
        else:
            cand = set()
            for a in discards:
                t = _atile(a)
                if t is not None:
                    cand.add(physical_to_slot(t))
            if state.pending_reach[me]:
                cand = {s for s in cand
                        if _shanten_after_discard(state, s) <= 0}
            else:
                cand = {s for s in cand if not _slot_forbidden(state, s)}
            ld = state.last_draw
            if ld >= 0 and ld in cand and state.hand37[ld] < 2:
                cand.discard(ld)
            for s in cand:
                mask[s] = True
            if ld >= 0 and _find_drawn_discard(state, discards, drawn_tid) is not None:
                mask[71] = True
        if "RIICHI" in types and not state.pending_reach[me]:
            mask[72] = True

    if "TSUMO" in types:
        mask[73] = True
    if "RON" in types:
        mask[74] = True

    pon_actions = [a for a, t in zip(la, types) if t == "PON"]
    if pon_actions:
        t = _atile(pon_actions[0])
        tt = slot_base34(physical_to_slot(t)) if t is not None else -1
        if tt >= 0:
            if state.hand37[tt] >= 2:
                mask[75] = True
            if tt in FIVE_IDX:
                redslot = 34 + tt // 9
                if state.hand37[redslot] > 0 and state.hand37[tt] >= 1:
                    mask[76] = True

    chi_actions = [a for a, t in zip(la, types) if t == "CHI"]
    if chi_actions:
        t = _atile(chi_actions[0])
        tt = slot_base34(physical_to_slot(t)) if t is not None else -1
        if tt >= 0 and tt < 27:
            pats = {_chi_pattern(a, tt) for a in chi_actions}
            for pat, need in (
                (0, (tt + 1, tt + 2)),
                (1, (tt - 1, tt + 1)),
                (2, (tt - 2, tt - 1)),
            ):
                if pat not in pats:
                    continue
                if tt % 9 + {0: 2, 1: 1, 2: 0}[pat] > 8:
                    continue
                if min(need) < 0 or max(need) >= 34:
                    continue
                if any(n // 9 != tt // 9 for n in need):
                    continue
                blacks_ok = True
                all_black = True
                any_red = False
                for n in need:
                    if n in FIVE_IDX:
                        rs = 34 + n // 9
                        hb = int(state.hand37[n])
                        hr = int(state.hand37[rs])
                        if hb <= 0 and hr <= 0:
                            blacks_ok = False
                            break
                        if hb <= 0:
                            all_black = False
                        if hr > 0:
                            any_red = True
                    else:
                        if state.hand37[n] <= 0:
                            blacks_ok = False
                            all_black = False
                            break
                if not blacks_ok:
                    continue
                base = 78 + 2 * pat
                if all_black:
                    mask[base] = True
                if any_red:
                    mask[base + 1] = True

    for a, t in zip(la, types):
        if t in ("KAKAN", "ANKAN"):
            tile = _atile(a)
            if tile is None:
                cons = _aconsume(a)
                if not cons:
                    continue
                tile = cons[0]
            tt = slot_base34(physical_to_slot(tile))
            mask[37 + tt] = True

    if "DAIMINKAN" in types:
        mask[77] = True
    if "PASS" in types:
        mask[84] = True
    if "KYUSHU_KYUHAI" in types or "RYUKYOKU" in types:
        mask[85] = True
    return mask


def select_action(state: State, legal_actions, slot: int, drawn_tid=None):
    """Map the chosen 87-slot back to a concrete legal riichienv Action."""
    la = list(legal_actions or [])
    types = [_atype(a) for a in la]
    pairs = list(zip(la, types))

    if slot < 37:
        cands = [
            a for a, t in pairs
            if t == "DISCARD" and _atile(a) is not None
            and physical_to_slot(_atile(a)) == slot
        ]
        if not cands:
            return None
        ld = state.last_draw
        if (drawn_tid is not None and ld == slot
                and state.hand37[slot] >= 2):
            prefer = [a for a in cands if _atile(a) != drawn_tid]
            if prefer:
                return prefer[0]
        return cands[0]

    if slot == 71:
        cands = [a for a, t in pairs if t == "DISCARD"]
        return _find_drawn_discard(state, cands, drawn_tid)

    if 37 <= slot < 71:
        tt = slot - 37
        for a, t in pairs:
            if t not in ("KAKAN", "ANKAN"):
                continue
            tile = _atile(a)
            if tile is None:
                cons = _aconsume(a)
                if not cons:
                    continue
                tile = cons[0]
            if slot_base34(physical_to_slot(tile)) == tt:
                return a
        return None

    if slot == 72:
        return next((a for a, t in pairs if t == "RIICHI"), None)
    if slot == 73:
        return next((a for a, t in pairs if t == "TSUMO"), None)
    if slot == 74:
        return next((a for a, t in pairs if t == "RON"), None)
    if slot == 75 or slot == 76:
        pon_actions = [a for a, t in pairs if t == "PON"]
        if not pon_actions:
            return None
        want_red = slot == 76
        exact = []
        for a in pon_actions:
            has_red = any(physical_to_slot(x) >= 34 for x in _aconsume(a))
            if has_red == want_red:
                exact.append(a)
        if exact:
            return exact[0]
        return pon_actions[0]
    if slot == 77:
        return next((a for a, t in pairs if t == "DAIMINKAN"), None)
    if 78 <= slot <= 83:
        chi_actions = [a for a, t in pairs if t == "CHI"]
        if not chi_actions:
            return None
        t0 = _atile(chi_actions[0])
        tt = slot_base34(physical_to_slot(t0)) if t0 is not None else -1
        want = slot - 78
        exact = []
        same_pat = []
        for a in chi_actions:
            ps = _chi_slot(a, tt)
            if ps == slot:
                exact.append(a)
            if ps >= 0 and (ps - 78) // 2 == want // 2:
                same_pat.append(a)
        if exact:
            return exact[0]
        if same_pat:
            return same_pat[0]
        return None
    if slot == 84:
        return next((a for a, t in pairs if t == "PASS"), None)
    if slot == 85:
        return next((a for a, t in pairs
                     if t in ("KYUSHU_KYUHAI", "RYUKYOKU")), None)
    return None


# ---------------------------------------------------------------------------
# PyTorch reconstruction of LeanACNet
# ---------------------------------------------------------------------------

_TORCH = None
_TORCH_ERR = None


def _torch():
    global _TORCH, _TORCH_ERR
    if _TORCH is not None:
        return _TORCH
    if _TORCH_ERR is not None:
        raise _TORCH_ERR
    try:
        import torch
        # Match the FP32 JAX/CPU reference: disable TF32 tensor cores so CUDA
        # convolution/matmul stays at ~1e-5 agreement instead of ~2e-2.
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        except Exception:  # noqa: BLE001
            pass
        _TORCH = torch
        return torch
    except Exception as exc:  # noqa: BLE001
        _TORCH_ERR = exc
        raise


_NUMPY_GLOBALS = {
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"),
    ("numpy._core.multiarray", "scalar"),
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
}


class _NumpyOnlyUnpickler(pickle.Unpickler):
    """Restricted unpickler: only numpy array reconstruction is allowed."""

    def find_class(self, module, name):
        key = (module, name)
        if key in _NUMPY_GLOBALS or (
            module.startswith("numpy") and name in {"_reconstruct", "ndarray", "dtype", "scalar"}
        ):
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"blocked global in weights: {module}.{name}")


def load_weight_dict(path):
    """Safely load a Flax/msgpack-style pickled numpy parameter dict."""
    with open(path, "rb") as f:
        obj = _NumpyOnlyUnpickler(f).load()
    if isinstance(obj, dict) and isinstance(obj.get("params"), dict):
        obj = obj["params"]
    if not isinstance(obj, dict):
        raise ValueError("weights pickle is not a parameter dict")
    out = {}

    def walk(prefix, d):
        for k, v in d.items():
            key = f"{prefix}{k}"
            if isinstance(v, dict):
                walk(key + "/", v)
            elif isinstance(v, np.ndarray):
                out[key] = np.ascontiguousarray(v, dtype=np.float32)
            else:
                raise ValueError(f"unsupported weight entry {key}: {type(v)}")

    walk("", obj)
    return out


def _build_model():
    torch = _torch()
    nn = torch.nn
    F = torch.nn.functional

    class ResBlock1D(nn.Module):
        def __init__(self, ch):
            super().__init__()
            self.ln_a = nn.LayerNorm(ch, eps=1e-6)
            self.conv_a = nn.Conv1d(ch, ch, 3, padding=1)
            self.ln_b = nn.LayerNorm(ch, eps=1e-6)
            self.conv_b = nn.Conv1d(ch, ch, 3, padding=1)

        def forward(self, x):  # x: (B, 34, C)
            y = F.relu(self.ln_a(x))
            y = self.conv_a(y.transpose(1, 2)).transpose(1, 2)
            y = F.relu(self.ln_b(y))
            y = self.conv_b(y.transpose(1, 2)).transpose(1, 2)
            return x + y

    class LeanACNet(nn.Module):
        def __init__(self, scalar_dim=26, scalar_hidden=32, channels=256,
                     n_blocks=10, head_dim=256, out_dim=87):
            super().__init__()
            self.scalar_dim = scalar_dim
            self.dense0 = nn.Linear(scalar_dim, scalar_hidden)
            self.conv0 = nn.Conv1d(20 + scalar_hidden, channels, 3, padding=1)
            self.blocks = nn.ModuleList([ResBlock1D(channels) for _ in range(n_blocks)])
            self.ln_final = nn.LayerNorm(channels, eps=1e-6)
            self.dense1 = nn.Linear(34 * channels, head_dim)
            self.dense2 = nn.Linear(head_dim, out_dim)
            self.dense3 = nn.Linear(head_dim, 1)

        def forward(self, planes, scalars):
            # planes: (B, 34, 20), scalars: (B, S)
            s = F.relu(self.dense0(scalars))  # (B, 32)
            x = torch.cat(
                [planes, s.unsqueeze(1).expand(-1, planes.shape[1], -1)], dim=-1
            )  # (B, 34, 20+32)
            x = self.conv0(x.transpose(1, 2)).transpose(1, 2)  # (B, 34, C)
            for blk in self.blocks:
                x = blk(x)
            x = F.relu(self.ln_final(x))
            flat = x.reshape(x.shape[0], -1)  # tile-major
            h = F.relu(self.dense1(flat))
            logits = self.dense2(h)
            value = self.dense3(h).squeeze(-1)
            return logits, value

    return LeanACNet


_MODEL_CLASS = None
_MODEL_CACHE = {}
_MODEL_LOCK = threading.Lock()


def param_count(params):
    return int(sum(int(v.size) for v in params.values()))


def _load_params_into(model, params):
    torch = _torch()

    def arr(name):
        if name not in params:
            raise KeyError(f"missing weight: {name}")

    def set_linear(lin, prefix):
        arr(prefix + "/kernel")
        arr(prefix + "/bias")
        with torch.no_grad():
            lin.weight.copy_(torch.from_numpy(params[prefix + "/kernel"].T.copy()))
            lin.bias.copy_(torch.from_numpy(params[prefix + "/bias"].copy()))

    def set_ln(ln, prefix):
        arr(prefix + "/scale")
        arr(prefix + "/bias")
        with torch.no_grad():
            ln.weight.copy_(torch.from_numpy(params[prefix + "/scale"].copy()))
            ln.bias.copy_(torch.from_numpy(params[prefix + "/bias"].copy()))

    def set_conv(conv, prefix):
        arr(prefix + "/kernel")
        arr(prefix + "/bias")
        with torch.no_grad():
            k = params[prefix + "/kernel"]  # (k, in, out)
            conv.weight.copy_(torch.from_numpy(k.transpose(2, 1, 0).copy()))
            conv.bias.copy_(torch.from_numpy(params[prefix + "/bias"].copy()))

    set_linear(model.dense0, "Dense_0")
    set_conv(model.conv0, "Conv_0")
    for i, blk in enumerate(model.blocks):
        p = f"ResBlock1D_{i}"
        set_ln(blk.ln_a, p + "/LayerNorm_0")
        set_conv(blk.conv_a, p + "/Conv_0")
        set_ln(blk.ln_b, p + "/LayerNorm_1")
        set_conv(blk.conv_b, p + "/Conv_1")
    set_ln(model.ln_final, "LayerNorm_0")
    set_linear(model.dense1, "Dense_1")
    set_linear(model.dense2, "Dense_2")
    set_linear(model.dense3, "Dense_3")


def get_model(path, device="cpu"):
    """Load (and cache) the PyTorch LeanACNet for ``path`` on ``device``."""
    global _MODEL_CLASS
    torch = _torch()
    key = (os.path.realpath(path), str(device))
    with _MODEL_LOCK:
        model = _MODEL_CACHE.get(key)
        if model is not None:
            return model
        params = load_weight_dict(path)
        if _MODEL_CLASS is None:
            _MODEL_CLASS = _build_model()
        scalar_dim = int(params["Dense_0/kernel"].shape[0])
        scalar_hidden = int(params["Dense_0/kernel"].shape[1])
        channels = int(params["Conv_0/kernel"].shape[2])
        conv_in = int(params["Conv_0/kernel"].shape[1])
        if conv_in != 20 + scalar_hidden:
            raise ValueError(
                f"Conv_0 input channels {conv_in} != 20 + scalar hidden {scalar_hidden}"
            )
        blocks = 0
        while f"ResBlock1D_{blocks}" in params or f"ResBlock1D_{blocks}/Conv_0/kernel" in params:
            blocks += 1
        head_dim = int(params["Dense_1/kernel"].shape[1])
        out_dim = int(params["Dense_2/kernel"].shape[1])
        model = _MODEL_CLASS(
            scalar_dim=scalar_dim, scalar_hidden=scalar_hidden,
            channels=channels, n_blocks=blocks, head_dim=head_dim, out_dim=out_dim,
        )
        _load_params_into(model, params)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        model.to(torch.device(device))
        model.eval()
        _MODEL_CACHE[key] = model
        return model


def forward_np(model, planes, scalars, device="cpu"):
    """Run numpy inputs through the model; returns (logits (B,87), value (B,))."""
    torch = _torch()
    with torch.inference_mode():
        p = torch.from_numpy(np.asarray(planes, dtype=np.float32)).to(device)
        s = torch.from_numpy(np.asarray(scalars, dtype=np.float32)).to(device)
        if p.ndim == 2:
            p = p.unsqueeze(0)
        if s.ndim == 1:
            s = s.unsqueeze(0)
        logits, value = model(p, s)
    return logits.detach().cpu().numpy(), value.detach().cpu().numpy()


def clear_model_cache():
    _MODEL_CACHE.clear()


# ---------------------------------------------------------------------------
# External-agent adapter
# ---------------------------------------------------------------------------


class TanyaoAgent:
    """rh_table external agent: tracks state and plays LeanACNet policy."""

    def __init__(self, seat, weights_path, model, device="cpu",
                 label=None):
        self.seat = int(seat)
        self.weights_path = weights_path
        self.model = model
        self.device = str(device)
        self.label = label or f"t:{weights_path}"
        self.state = State(self.seat)
        self.n_unmatched = 0
        self.n_events = 0
        self.n_acts = 0
        self.n_mask_empty = 0
        self.n_map_fail = 0
        self.n_errors = 0
        self.last_mask = None
        self.last_logits = None
        self.last_slot = None

    def feed(self, ev):
        self.n_events += 1
        self.state.feed(ev)

    def _drawn_tid(self, obs):
        if self.state.last_draw < 0:
            return None
        dt = getattr(obs, "drawn_tile", None)
        if dt is None:
            return None
        try:
            dt = int(dt)
        except (TypeError, ValueError):
            return None
        if physical_to_slot(dt) != self.state.last_draw:
            return None
        return dt

    def act(self, obs, legal_actions):
        la = list(legal_actions or [])
        if not la:
            return None
        self.n_acts += 1
        try:
            self.state.sync_from_obs(obs)
            drawn_tid = self._drawn_tid(obs)
            mask = build_mask(self.state, la, drawn_tid)
            self.last_mask = mask
            if not mask.any():
                self.n_mask_empty += 1
                return None
            planes, scalars = self.state.observation()
            logits, _value = forward_np(self.model, planes, scalars, self.device)
            q = np.asarray(logits, dtype=np.float32).reshape(-1)[:SLOT_N]
            self.last_logits = q
            masked = np.where(mask, q, -np.inf)
            slot = int(np.argmax(masked))
            self.last_slot = slot
            if not mask[slot]:
                return None
            if slot == 84 and mask[74]:
                self.state.note_ron_passed()
            action = select_action(self.state, la, slot, drawn_tid)
            if action is None:
                self.n_map_fail += 1
                if mask[74] and any(_atype(a) == "PASS" for a in la):
                    self.state.note_ron_passed()
                return None
            return action
        except Exception as exc:  # noqa: BLE001
            self.n_errors += 1
            if self.n_errors <= 5:
                print(
                    f"[ext_tanyao] seat={self.seat} act error: "
                    f"{type(exc).__name__}: {exc}",
                    flush=True,
                )
            return None

    # optional hooks
    def end_game(self):
        return None

    def close(self):
        return None


def choose_device(spec):
    dev = None
    if isinstance(spec, dict):
        dev = spec.get("device")
    if not dev:
        dev = os.environ.get("TANYAO_DEVICE")
    if not dev:
        try:
            torch = _torch()
            dev = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:  # noqa: BLE001
            dev = "cpu"
    dev = str(dev)
    if dev.startswith("cuda"):
        torch = _torch()
        if not torch.cuda.is_available():
            raise RuntimeError(f"requested device {dev!r} but CUDA is unavailable")
    return dev


def create_agent(seat, spec):
    if not isinstance(spec, dict):
        spec = {"path": str(spec)}
    path = spec.get("path")
    if not path:
        raise ValueError("ext_tanyao spec needs a weights path")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"LeanACNet weights not found: {path}")
    device = choose_device(spec)
    model = get_model(path, device)
    return TanyaoAgent(
        seat, path, model, device=device, label=spec.get("label"),
    )
