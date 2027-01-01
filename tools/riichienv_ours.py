#!/usr/bin/env python3
"""把我们（mortal-c/ONNX）的模型当作 riichienv 的一个座位。

思路：riichienv 每步都会往 `env.mjai_log` 追加事件；把新事件逐条喂给
mortal-c 的 `rp_ps`（和 libriichi 的 PlayerState 语义一致），在轮到我们决策时
用 ONNX 打分、取 mask 内 argmax，再把 46 动作翻译成 mjai 事件，交给
`obs.select_action_from_mjai` 换成 riichienv 的 Action。

用法：
    ~/.venvs/riichienv/bin/python tools/riichienv_ours.py \
        --model build/models/student_v4.onnx --version 4 \
        --games 3 --out build/rh_ours_test [--opp riichippo|random]

注意：这只是一个对局桥，不是高性能路径；每步都做一次 Python + ONNX 推理。
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

import numpy as np
import onnxruntime as ort

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
from mortal_c import MortalC  # noqa: E402

SUITS = "mps"
HONORS = "ESWNPFC"


def tile_str(t: int) -> str:
    """0..33 普通牌 / 34..36 赤五 -> mjai 字符串。"""
    if t < 27:
        s = SUITS[t // 9]
        n = t % 9 + 1
        return f"{n}{s}"
    if 34 <= t <= 36:
        return f"5{SUITS[t - 34]}r"
    return HONORS[t - 27]


def tile_from_str(p: str) -> int:
    """mjai 字符串 -> 0..36（赤五 34..36）。"""
    if len(p) == 2 and p[0].isdigit():
        s = SUITS.index(p[1])
        return s * 9 + int(p[0]) - 1
    if len(p) == 3 and p[0] == "5" and p[2] == "r":
        return 34 + SUITS.index(p[1])
    return 27 + HONORS.index(p)


def tile_next(t: int) -> int:
    return t + 1 if t % 9 < 8 else t


def tile_prev(t: int) -> int:
    return t - 1 if t % 9 > 0 else t


def akaize(t: int) -> int:
    if t < 27 and t % 9 == 4:
        return 34 + t // 9
    return t


class Tracker:
    """从 mjai 事件维护：自己的手牌、赤五、最后一张河牌、副露。"""

    def __init__(self, seat: int):
        self.seat = seat
        self.hand = [0] * 34
        self.akas = [0, 0, 0]
        self.last_kawa = -1
        self.kawa_actor = -1
        self.last_tsumo = -1
        self.melds = []  # (kind, base_tile)  kind in chi/pon/kan

    def reset_hand(self, tehais):
        self.hand = [0] * 34
        self.akas = [0, 0, 0]
        self.melds = []
        self.last_kawa = -1
        self.kawa_actor = -1
        self.last_tsumo = -1
        for p in tehais[self.seat]:
            t = tile_from_str(p)
            self._add(t)

    def _add(self, t):
        if t >= 34:
            self.hand[(t - 34) * 9 + 4] += 1
            self.akas[t - 34] += 1
        else:
            self.hand[t] += 1

    def _remove(self, t):
        if t >= 34:
            base = (t - 34) * 9 + 4
            self.hand[base] -= 1
            self.akas[t - 34] -= 1
        else:
            self.hand[t] -= 1

    def feed(self, ev: dict):
        ty = ev.get("type")
        if ty == "start_kyoku":
            self.reset_hand(ev.get("tehais", []))
            return
        actor = ev.get("actor")
        if ty == "tsumo" and actor == self.seat:
            t = tile_from_str(ev["pai"])
            self._add(t)
            self.last_tsumo = t
        elif ty == "dahai":
            t = tile_from_str(ev["pai"])
            if actor == self.seat:
                # 立直宣言后的第一张必须从手牌出
                self._remove(t)
                self.last_tsumo = -1
            else:
                self.last_kawa = t if t < 34 else (t - 34) * 9 + 4
                self.kawa_actor = actor
        elif ty == "reach" and actor == self.seat:
            pass
        elif ty == "chi" and actor == self.seat:
            pai = tile_from_str(ev["pai"])
            for p in ev["consumed"]:
                self._remove(tile_from_str(p))
            self.melds.append(("chi", pai if pai < 34 else (pai - 34) * 9 + 4))
        elif ty in ("pon",) and actor == self.seat:
            pai = tile_from_str(ev["pai"])
            for p in ev["consumed"]:
                self._remove(tile_from_str(p))
            self.melds.append(("pon", pai if pai < 34 else (pai - 34) * 9 + 4))
        elif ty in ("daiminkan", "ankan", "kakan") and actor == self.seat:
            pai = ev.get("pai")
            for p in ev.get("consumed", []):
                self._remove(tile_from_str(p))
            if ty == "kakan" and pai:
                self._remove(tile_from_str(pai))
            self.melds.append(("kan", tile_from_str(pai) if pai else -1))


class OurAgent:
    def __init__(self, seat: int, model_path: str, version: int):
        self.seat = seat
        self.version = version
        self.env = MortalC(version=version)
        self.ps = self.env.player(seat)
        self.tr = Tracker(seat)
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(
            model_path, sess_options=so, providers=["CPUExecutionProvider"]
        )
        self.inp = self.sess.get_inputs()[0].name
        self.n_ev = 0
        self.n_unmatched = 0
        self.n_mask_bad = 0

    def close(self):
        self.ps.close()
        self.env.close()

    def feed(self, ev: dict):
        self.tr.feed(ev)
        self.n_ev += 1
        try:
            self.ps.update(json.dumps(ev, ensure_ascii=False))
        except Exception as e:  # noqa: BLE001
            print(f"[feed] {ev.get('type')} 失败: {e}", flush=True)
            raise

    def decide(self, obs_rh):
        obs, mask = self.ps.encode_obs()
        q = self.sess.run(None, {self.inp: obs[None].astype(np.float32)})[0][0]
        idx = int(np.argmax(np.where(mask, q, -1e9)))
        if not mask[idx]:
            self.n_mask_bad += 1
        return idx, q, mask, obs_rh

    # -- 动作翻译 ------------------------------------------------------
    def _chi_consumed(self, kind: int):
        pai = self.tr.last_kawa  # 0..33
        if pai < 0 or pai >= 27:
            return None
        s = pai // 9
        num = pai % 9
        if kind == 0:
            if num > 6:
                return None
            first = tile_next(pai)
            if num in (1, 2) and self.tr.akas[s]:
                return [akaize(first), akaize(tile_next(first))]
            return [first, tile_next(first)]
        if kind == 1:
            if num == 0 or num == 8:
                return None
            if num in (2, 4) and self.tr.akas[s]:
                return [akaize(tile_prev(pai)), akaize(tile_next(pai))]
            return [tile_prev(pai), tile_next(pai)]
        if num < 2:
            return None
        last = tile_prev(pai)
        if num in (4, 5) and self.tr.akas[s]:
            return [akaize(tile_prev(last)), akaize(last)]
        return [tile_prev(last), last]

    def to_event(self, idx: int, obs_rh=None):
        """46 动作 -> mjai dict。返回 None 表示 pass。"""
        s = self.seat
        if idx <= 36:
            return {
                "type": "dahai",
                "actor": s,
                "pai": tile_str(idx),
                "tsumogiri": idx == self.tr.last_tsumo,
            }
        if idx == 37:
            return {"type": "reach", "actor": s}
        if 38 <= idx <= 40:
            cons = self._chi_consumed(idx - 38)
            if cons is None:
                return None
            return {
                "type": "chi",
                "actor": s,
                "target": self.tr.kawa_actor if self.tr.kawa_actor >= 0 else (s + 3) % 4,
                "pai": tile_str(self.tr.last_kawa),
                "consumed": [tile_str(t) for t in cons],
            }
        if idx == 41:
            pai = self.tr.last_kawa
            cons = [pai, pai]
            if pai < 27 and pai % 9 == 4 and self.tr.akas[pai // 9]:
                cons = [akaize(pai), pai]
            return {
                "type": "pon",
                "actor": s,
                "target": self.tr.kawa_actor if self.tr.kawa_actor >= 0 else (s + 3) % 4,
                "pai": tile_str(pai),
                "consumed": [tile_str(t) for t in cons],
            }
        if idx == 42:
            # 优先大明杠；否则找 4 张在手的暗杠 / 碰过的加杠
            pai = self.tr.last_kawa
            if pai >= 0 and pai < 34:
                # 大明杠候选：手里 >=3 张（含赤）
                cnt = self.tr.hand[pai] + (1 if pai < 27 and pai % 9 == 4 and self.tr.akas[pai // 9] else 0)
                if cnt >= 3:
                    cons = [pai, pai, akaize(pai)] if (pai < 27 and pai % 9 == 4 and self.tr.akas[pai // 9]) else [pai, pai, pai]
                    return {
                        "type": "daiminkan",
                        "actor": s,
                        "target": self.tr.kawa_actor if self.tr.kawa_actor >= 0 else (s + 3) % 4,
                        "pai": tile_str(pai),
                        "consumed": [tile_str(t) for t in cons],
                    }
            for k in range(34):
                if self.tr.hand[k] == 4:
                    ts = [k] * 4
                    if k < 27 and k % 9 == 4 and self.tr.akas[k // 9]:
                        ts[0] = akaize(k)
                    return {
                        "type": "ankan",
                        "actor": s,
                        "consumed": [tile_str(t) for t in ts],
                    }
            for kind, base in self.tr.melds:
                if kind == "pon" and base >= 0 and self.tr.hand[base] > 0:
                    return {"type": "kakan", "actor": s, "pai": tile_str(base)}
            return None
        if idx == 43:
            if obs_rh is not None and self.tr.last_tsumo >= 0:
                return {"type": "hora", "actor": s, "pai": tile_str(self.tr.last_tsumo), "target": s}
            return {
                "type": "hora",
                "actor": s,
                "pai": tile_str(self.tr.last_kawa),
                "target": self.tr.kawa_actor if self.tr.kawa_actor >= 0 else (s + 3) % 4,
            }
        if idx == 44:
            return {"type": "ryukyoku", "actor": s}
        return None


def _base_mjai(s: str) -> str:
    return s[:-1] if s.endswith("r") else s


def make_rh_action(obs_rh, ev: dict):
    act = obs_rh.select_action_from_mjai(json.dumps(ev, ensure_ascii=False))
    if act is not None or not isinstance(ev, dict):
        return act
    # Mortal's 46-action encoding keeps only base tiles, so to_event guesses
    # red fives from the rule flag.  When that guess differs from the real
    # hand, exact mjai matching fails even though the call is legal; retry by
    # base tile (ignoring red five identity).
    ty = ev.get("type")
    if ty not in ("chi", "pon", "daiminkan", "kakan"):
        return act
    from riichienv.convert import tid_to_mjai
    legal = obs_rh.legal_actions()
    want_pai = _base_mjai(str(ev.get("pai", "")))
    want_cons = sorted(_base_mjai(str(t)) for t in (ev.get("consumed") or []))
    for a in legal:
        if not str(a.action_type).upper().endswith(ty.upper()):
            continue
        t = getattr(a, "tile", None)
        if want_pai and (t is None or _base_mjai(tid_to_mjai(t)) != want_pai):
            continue
        if want_cons:
            have = sorted(_base_mjai(tid_to_mjai(x)) for x in a.consume_tiles)
            if have != want_cons:
                continue
        return a
    return act


def load_opponent(path):
    """加载一个 riichippo 系权重，返回 (kind, net, label)。"""
    import torch
    from riichienv_ml.models.actor_critic import ActorCriticNetwork

    sd = torch.load(path, map_location="cpu", weights_only=True)
    for k in ("model_state_dict", "state_dict", "model"):
        if isinstance(sd, dict) and k in sd:
            sd = sd[k]
            break
    net = ActorCriticNetwork(in_channels=74, num_actions=82,
                             conv_channels=192, num_blocks=16,
                             fc_dim=512, tile_dim=34)
    if "actor_head.weight" in sd:
        kind = "actor"
    else:
        kind = "dueling"
        net.a_head = torch.nn.Linear(512, 82)
        net.v_head = torch.nn.Linear(512, 1)
        net.a_head.load_state_dict({k.split(".", 1)[1]: v for k, v in sd.items() if k.startswith("a_head.")})
        net.v_head.load_state_dict({k.split(".", 1)[1]: v for k, v in sd.items() if k.startswith("v_head.")})
    own = net.state_dict()
    filtered = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
    missing, unexpected = net.load_state_dict(filtered, strict=False)
    net.eval()
    print(f"[opp] {os.path.basename(path)} kind={kind} loaded={len(filtered)} "
          f"missing={len(missing)} dropped={len(sd)-len(filtered)}", flush=True)
    return kind, net, os.path.basename(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--version", type=int, default=4)
    ap.add_argument("--games", type=int, default=3)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="build/rh_ours")
    ap.add_argument("--opp", choices=["random", "riichippo"], default="random")
    ap.add_argument("--opp-model", default=None)
    ap.add_argument("--opp-models", default=None,
                    help="逗号分隔的 riichippo 权重；传多个时每局按座位轮换成异质牌桌")
    ap.add_argument("--seat", type=int, default=0)
    ap.add_argument("--seat-cycle", action="store_true", help="每局轮换英雄座位 0,1,2,3")
    ap.add_argument("--game-mode", type=int, default=2)
    args = ap.parse_args()

    from riichienv import RiichiEnv

    opp_models = []
    if args.opp == "riichippo":
        paths = [p for p in (args.opp_models or args.opp_model or "").split(",") if p]
        if not paths:
            raise SystemExit("--opp riichippo 需要 --opp-model 或 --opp-models")
        riichienv_src = os.environ.get(
            "RIICHIENV_SRC", os.path.join(os.path.expanduser("~"), "repo/RiichiEnv-PPO")
        )
        sys.path.insert(0, os.path.join(riichienv_src, "riichienv-ml/src"))
        import torch
        torch.set_num_threads(1)
        opp_models = [load_opponent(p) for p in paths]
        print(f"[opp] pool={[m[2] for m in opp_models]}", flush=True)

    os.makedirs(args.out, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    env = RiichiEnv(args.game_mode)
    agent = None
    total = []
    by_seat = {s: [] for s in range(4)}
    by_eng = {}
    unmatched = mask_bad = 0
    t0 = time.time()
    n_opp = len(opp_models)
    for gi in range(args.games):
        seat = gi % 4 if args.seat_cycle else args.seat
        # 异质牌桌：每个非英雄座位按局号轮换到不同的对手引擎。
        seat_eng = {s: opp_models[(gi + s) % n_opp] for s in range(4)
                    if s != seat} if n_opp else {}
        if agent is None or agent.seat != seat:
            if agent is not None:
                unmatched += agent.n_unmatched
                mask_bad += agent.n_mask_bad
                agent.close()
            agent = OurAgent(seat, args.model, args.version)
        obs_map = env.reset()
        log_path = os.path.join(args.out, f"{gi:04d}.jsonl")
        fed = 0
        step = 0
        while not env.done() and step < 20000:
            log = env.mjai_log
            while fed < len(log):
                agent.feed(log[fed])
                fed += 1
            acts = {}
            groups = {}
            for pid, o in obs_map.items():
                la = o.legal_actions()
                if not la:
                    continue
                if pid == seat:
                    idx, q, mask, _ = agent.decide(o)
                    ev = agent.to_event(idx, o)
                    act = make_rh_action(o, ev) if ev else None
                    if idx == 45 and ev is None:
                        act = next((a for a in la if str(a.action_type).endswith("PASS")), None)
                    if act is None:
                        agent.n_unmatched += 1
                        if agent.n_unmatched <= 12:
                            print('[unmatched] idx', idx, 'ev', ev, 'legal', [str(a.action_type) for a in la], flush=True)
                        act = next((a for a in la if str(a.action_type).endswith("PASS")), la[0])
                    acts[pid] = act
                elif n_opp:
                    eng = seat_eng[pid]
                    groups.setdefault(id(eng), ([], eng))[0].append((pid, o, la))
            for _, (items, eng) in groups.items():
                kind, net, _label = eng
                feats = np.stack([
                    np.frombuffer(o.encode(), dtype=np.float32).reshape(74, 34).copy()
                    for _, o, _ in items
                ])
                with torch.no_grad():
                    x = torch.from_numpy(feats)
                    if kind == "actor":
                        logits, _ = net(x)
                    else:
                        h = net.backbone(x)
                        if hasattr(net, "a_head"):
                            logits = net.a_head(h)
                        elif hasattr(net, "q_head"):
                            logits = net.q_head(h)
                        else:
                            logits = net.actor_head(h)
                lg = logits.cpu().numpy()
                for k, (pid, o, la) in enumerate(items):
                    m = np.frombuffer(bytes(o.mask()), dtype=np.uint8).astype(bool)
                    a = int(np.argmax(np.where(m, lg[k], -1e9)))
                    acts[pid] = o.find_action(a)
            if not groups and not n_opp:
                for pid, o in obs_map.items():
                    if pid in acts:
                        continue
                    la = o.legal_actions()
                    if la:
                        acts[pid] = random.choice(la)
            if not acts:
                break
            obs_map = env.step(acts)
            step += 1
        scores = env.scores()
        ranks = env.ranks()
        with open(log_path, "w") as f:
            for e in env.mjai_log:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
        total.append((ranks[seat], scores[seat]))
        by_seat[seat].append((ranks[seat], scores[seat]))
        for s, eng in seat_eng.items():
            by_eng.setdefault(eng[2], []).append((ranks[s], scores[s]))
        avg_rank = sum(r for r, _ in total) / len(total)
        avg_score = sum(s for _, s in total) / len(total)
        print(f"[game {gi+1}/{args.games}] seat={seat} rank={ranks[seat]} score={scores[seat]} "
              f"elapsed={time.time()-t0:.1f}s avg_rank={avg_rank:.3f} avg_score={avg_score:.1f}",
              flush=True)
    summary = {"games": len(total),
               "avg_rank": sum(r for r, _ in total) / len(total),
               "avg_score": sum(s for _, s in total) / len(total),
               "unmatched": agent.n_unmatched, "mask_bad": agent.n_mask_bad,
               "by_engine": {k: {"games": len(v),
                                 "avg_rank": sum(r for r, _ in v) / len(v),
                                 "avg_score": sum(s for _, s in v) / len(v)}
                             for k, v in by_eng.items()}}
    print(json.dumps(summary, ensure_ascii=False, indent=1), flush=True)
    agent.close()


if __name__ == "__main__":
    main()
