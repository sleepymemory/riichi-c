#!/usr/bin/env python3
"""异质牌桌：4 个座位各放不同引擎，按局轮换座位。

引擎规格（`--agents` 逗号分隔）：
    m:<onnx 路径>[:v3|v4]   我们的 Mortal 格式 ONNX（默认 v4）
    r:<pth 路径>            riichippo 系 ActorCritic / CQL dueling 权重
    x:<safetensors>[:bot]   MIAI / Mikiri 模型（bot 默认 B，可 A/B/C/H）
    p:<权重路径>            PXR（适配器 tools/ext_pxr.py）
    t:<权重路径>            TanyaoDojo LeanACNet（适配器 tools/ext_tanyao.py）
    e:<权重/zip 路径>       Epsilon Prism（适配器 tools/ext_epsilon.py）
    l:<权重路径>            RiichiLM（适配器 tools/ext_riichilm.py）
    g:<权重路径>            hongdp ConvFormer（适配器 tools/ext_hongdp.py）

外部适配器契约：`tools/ext_<name>.py` 提供 `create_agent(seat, spec) -> ag`；
`ag.feed(event)` 接收与 OurAgent 相同的 MJAI 事件；`ag.act(obs, legal_actions)`
返回 riichienv Action（失败返回 None）；可选 `end_game()`/`close()`。
适配器自己维护模型/会话状态，不修改 rh_table 的其余分支。

每局座位 s 使用 specs[(gi + s) % len(specs)]，因此 4 局一循环，
每个引擎会坐遍东南西北。这样可以对比“同质三拷贝”之外的混合牌桌强度。

示例：
    ~/.venvs/riichienv/bin/python tools/rh_table.py \
        --agents m:build/models/student_v4.onnx:v3,r:build/models/riichippo_2025.pth,m:build/models/m20240308_mortal_min.onnx:v4,r:build/models/riichippo/2025_cql.pth \
        --games 200 --out build/rh_table_test
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from riichienv_ours import OurAgent, make_rh_action  # noqa: E402


KINDS = ("m", "r", "x", "p", "t", "e", "l", "g")
EXT_MODULES = {
    "p": "ext_pxr",
    "t": "ext_tanyao",
    "e": "ext_epsilon",
    "l": "ext_riichilm",
    "g": "ext_hongdp",
}


def parse_spec(s: str):
    kind, _, rest = s.partition(":")
    if kind not in KINDS:
        raise ValueError(f"未知引擎规格: {s}")
    if kind in EXT_MODULES:
        if not rest:
            raise ValueError(f"缺少模型路径: {s}")
        return {"kind": kind, "path": rest,
                "label": f"{kind}:{os.path.basename(rest)}"}
    if kind == "x":
        parts = rest.rsplit(":", 1)
        if len(parts) == 2 and parts[1] in ("A", "B", "C", "H"):
            path, bot = parts[0], parts[1]
        else:
            path, bot = rest, "B"
        return {"kind": kind, "path": path, "bot": bot,
                "label": f"x:{os.path.basename(path)}:{bot}"}
    parts = rest.rsplit(":", 1)
    if kind == "m" and len(parts) == 2 and parts[1] in ("v3", "v4"):
        path, ver = parts[0], int(parts[1][1])
    else:
        path, ver = rest, 4
    return {"kind": kind, "path": path, "version": ver,
            "label": f"{kind}:{os.path.basename(path)}" + (f":v{ver}" if kind == "m" else "")}


def load_riichi_net(path):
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
    kind = "actor" if "actor_head.weight" in sd else "dueling"
    if kind == "dueling":
        net.a_head = torch.nn.Linear(512, 82)
        net.v_head = torch.nn.Linear(512, 1)
        net.a_head.load_state_dict({k.split(".", 1)[1]: v for k, v in sd.items() if k.startswith("a_head.")})
        net.v_head.load_state_dict({k.split(".", 1)[1]: v for k, v in sd.items() if k.startswith("v_head.")})
    own = net.state_dict()
    net.load_state_dict({k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}, strict=False)
    net.eval()
    return kind, net


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agents", required=True)
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="build/rh_table")
    ap.add_argument("--game-mode", type=int, default=2)
    ap.add_argument("--no-log", action="store_true")
    ap.add_argument(
        "--per-game-seed", action="store_true",
        help="每局新建 RiichiEnv(seed=--seed+局号)，使每局种子唯一且可追溯；"
             "默认保持旧行为（同一个 env 连续 reset，种子流由 --seed 决定）")
    args = ap.parse_args()

    from riichienv import RiichiEnv
    import torch
    torch.set_num_threads(1)

    specs = [parse_spec(s) for s in args.agents.split(",") if s]
    ext_mods = {}
    for sp in specs:
        if sp["kind"] in EXT_MODULES and sp["kind"] not in ext_mods:
            import importlib
            ext_mods[sp["kind"]] = importlib.import_module(EXT_MODULES[sp["kind"]])
            print(f"[load] external adapter {EXT_MODULES[sp['kind']]}", flush=True)
    rm = None
    miai_lib = None
    miai_models = {}
    if any(sp["kind"] == "x" for sp in specs):
        import riichienv_miai as rm  # noqa: E402
        miai_lib = rm.load_library()
        for sp in specs:
            if sp["kind"] == "x" and sp["label"] not in miai_models:
                miai_models[sp["label"]] = rm.load_model(miai_lib, sp["path"])
                print(f"[load] {sp['label']} bot={sp.get('bot')}", flush=True)
    riichienv_src = os.environ.get(
        "RIICHIENV_SRC", os.path.join(os.path.expanduser("~"), "repo/RiichiEnv-PPO")
    )
    sys.path.insert(0, os.path.join(riichienv_src, "riichienv-ml/src"))
    nets = {}
    for sp in specs:
        if sp["kind"] == "r":
            nets[sp["label"]] = load_riichi_net(sp["path"])
            print(f"[load] {sp['label']} kind={nets[sp['label']][0]}", flush=True)

    os.makedirs(args.out, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    env = None if args.per_game_seed else RiichiEnv(args.game_mode)
    games_path = os.path.join(args.out, "games.jsonl")
    # 一局一行的小结果文件（不含牌谱）：供 eval_stats/ext_tournament 按局配对。
    # 即使 --no-log 也写（只占几十字节/局）；牌谱 {gi}.jsonl 才受 --no-log 控制。
    with open(games_path, "w"):
        pass

    # (seat, spec_label) -> OurAgent，跨局复用；每局 start_kyoku 会重置状态。
    cache = {}
    ext_cache = {}
    by_spec = {}
    total = []
    t0 = time.time()

    def get_agent(seat, sp):
        if sp["kind"] == "x":
            # A MIAI session is per-game: create a fresh one each game.
            return rm.MiaiAgent(miai_lib, miai_models[sp["label"]], seat,
                                sp.get("bot", rm.DEFAULT_BOT))
        if sp["kind"] in EXT_MODULES:
            key = (seat, sp["label"])
            ag = ext_cache.get(key)
            if ag is None:
                ag = ext_mods[sp["kind"]].create_agent(seat, sp)
                ext_cache[key] = ag
                print(f"[load] {sp['label']} seat={seat}", flush=True)
            return ag
        key = (seat, sp["label"])
        ag = cache.get(key)
        if ag is None:
            ag = OurAgent(seat, sp["path"], sp["version"])
            cache[key] = ag
        return ag

    for gi in range(args.games):
        seat_spec = {s: specs[(gi + s) % len(specs)] for s in range(4)}
        seat_agent = {s: get_agent(s, sp) for s, sp in seat_spec.items()
                      if sp["kind"] in ("m", "x") or sp["kind"] in EXT_MODULES}
        if args.per_game_seed:
            game_seed = args.seed + gi
            random.seed(game_seed)
            np.random.seed(game_seed)
            env = RiichiEnv(args.game_mode, seed=game_seed)
        else:
            game_seed = args.seed
        obs_map = env.reset()
        log_path = os.path.join(args.out, f"{gi:04d}.jsonl")
        fed = {s: 0 for s in seat_agent}
        step = 0
        while not env.done() and step < 20000:
            log = env.mjai_log
            for s, ag in seat_agent.items():
                while fed[s] < len(log):
                    ag.feed(log[fed[s]])
                    fed[s] += 1
            acts = {}
            groups = {}
            for pid, o in obs_map.items():
                la = o.legal_actions()
                if not la:
                    continue
                ag = seat_agent.get(pid)
                if ag is not None:
                    if rm is not None and isinstance(ag, rm.MiaiAgent):
                        pass_act = next(
                            (a for a in la if str(a.action_type).endswith("PASS")), None)
                        act, ev = ag.take_action(o, pass_act)
                        if act is None:
                            if pass_act is not None:
                                act = pass_act
                            else:
                                if ag.n_unmatched <= 12:
                                    print(f"[mi-ai fallback] seat={ag.seat} reply={ev} "
                                          f"legal={[str(a.action_type) for a in la]}", flush=True)
                                act = la[0]
                        acts[pid] = act
                        continue
                    if hasattr(ag, "act") and not hasattr(ag, "decide"):
                        act = ag.act(o, la)
                        if act is None:
                            ag.n_unmatched = getattr(ag, "n_unmatched", 0) + 1
                            act = next((a for a in la
                                        if str(a.action_type).endswith("PASS")), la[0])
                        acts[pid] = act
                        continue
                    idx, q, mask, _ = ag.decide(o)
                    ev = ag.to_event(idx, o)
                    act = make_rh_action(o, ev) if ev else None
                    if idx == 45 and ev is None:
                        act = next((a for a in la if str(a.action_type).endswith("PASS")), None)
                    if act is None:
                        ag.n_unmatched += 1
                        if ag.n_unmatched <= 12:
                            print(f"[unmatched] {ag.seat} idx={idx} ev={ev} "
                                  f"legal={[str(a.action_type) for a in la]}", flush=True)
                        act = next((a for a in la if str(a.action_type).endswith("PASS")), la[0])
                    acts[pid] = act
                else:
                    sp = seat_spec[pid]
                    groups.setdefault(sp["label"], []).append((pid, o, la))
            for label, items in groups.items():
                kind, net = nets[label]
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
                        logits = net.a_head(h) if hasattr(net, "a_head") else net.q_head(h)
                lg = logits.cpu().numpy()
                for k, (pid, o, la) in enumerate(items):
                    m = np.frombuffer(bytes(o.mask()), dtype=np.uint8).astype(bool)
                    a = int(np.argmax(np.where(m, lg[k], -1e9)))
                    acts[pid] = o.find_action(a)
            if not acts:
                break
            obs_map = env.step(acts)
            step += 1
        for ag in ext_cache.values():
            if hasattr(ag, "end_game"):
                try:
                    ag.end_game()
                except Exception as exc:  # noqa: BLE001
                    print(f"[ext end_game error] {type(ag).__name__}: {exc}", flush=True)
        scores = env.scores()
        ranks = env.ranks()
        if not args.no_log:
            with open(log_path, "w") as f:
                for e in env.mjai_log:
                    f.write(json.dumps(e, ensure_ascii=False) + "\n")
        for s, sp in seat_spec.items():
            by_spec.setdefault(sp["label"], []).append((ranks[s], scores[s]))
        with open(games_path, "a") as f:
            f.write(json.dumps({
                "game": gi,
                "seed": game_seed,
                "per_game_seed": bool(args.per_game_seed),
                "players": [
                    {"seat": s, "engine": seat_spec[s]["label"],
                     "rank": int(ranks[s]), "score": int(scores[s])}
                    for s in range(4)
                ],
            }, ensure_ascii=False) + "\n")
        for ag in seat_agent.values():
            if rm is not None and isinstance(ag, rm.MiaiAgent):
                if ag.n_unmatched:
                    print(f"[mi-ai] seat={ag.seat} unmatched={ag.n_unmatched} "
                          f"replies={ag.n_replies}", flush=True)
                ag.close()
        # 每局打印一次：各座位引擎 + 名次
        print(f"[game {gi+1}/{args.games}] " + " ".join(
            f"seat{s}={seat_spec[s]['label']}#{ranks[s]}({scores[s]})" for s in range(4)
        ) + f" elapsed={time.time()-t0:.0f}s", flush=True)

    # 外部适配器的诊断计数器（unmatched/errors/mask_empty/...）：按 label 汇总，
    # 只放进 summary 的新字段 engines_debug，不改动既有字段。
    COUNTERS = {
        "unmatched": ("n_unmatched",),
        "errors": ("n_errors",),
        "act_fail": ("n_act_fail",),
        "mask_empty": ("n_mask_empty",),
        "map_fail": ("n_map_fail",),
        "acts": ("n_act", "n_acts"),
        "events": ("n_events",),
        "replies": ("n_replies",),
        "restarts": ("n_restarts",),
        "decisions": ("n_decisions",),
    }
    engines_debug = {}
    for (seat, label), ag in ext_cache.items():
        dbg = engines_debug.setdefault(label, {})
        for out_key, attrs in COUNTERS.items():
            for attr in attrs:
                val = getattr(ag, attr, None)
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    dbg[out_key] = dbg.get(out_key, 0) + val
                    break
    engines_debug = {k: v for k, v in engines_debug.items() if v}
    for label, dbg in engines_debug.items():
        print(f"[ext debug] {label} " + " ".join(f"{k}={v}" for k, v in dbg.items()),
              flush=True)

    for ag in ext_cache.values():
        if hasattr(ag, "close"):
            try:
                ag.close()
            except Exception as exc:  # noqa: BLE001
                print(f"[ext close error] {type(ag).__name__}: {exc}", flush=True)

    def agg(v):
        n = len(v)
        dist = {str(r): sum(1 for rr, _ in v if rr == r) for r in (1, 2, 3, 4)}
        return {"games": n,
                "avg_rank": round(sum(r for r, _ in v) / n, 3),
                "avg_score": round(sum(s for _, s in v) / n, 1),
                "ranks": dist,
                "rank_rate": {k: round(c / n, 4) for k, c in dist.items()}}

    summary = {"games": args.games, "seed": args.seed,
               "by_engine": {k: agg(v) for k, v in by_spec.items()}}
    if engines_debug:
        summary["engines_debug"] = engines_debug
    print(json.dumps(summary, ensure_ascii=False, indent=1), flush=True)
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
