"""实际自对弈对局上，量化“对手弃牌全部手切/摸切”对建议打牌的影响。

当前实时 OCR 单帧看不到对手摸切/手切，所以 live 把所有对手弃牌编码成
``tsumogiri=False``（手切）。本脚本只在**观测**上做反事实：对同一自对弈
对局、同一真实决策态，分别用三种事件流编码再比较学生模型的 greedy 动作：

  truth          真实弃牌 flags
  opp_tedashi    对手弃牌全部 tsumogiri=False（当前 live 口径）
  opp_tsumogiri  对手弃牌全部 tsumogiri=True

不改变对局本身的摸打，因此它衡量的是“同一局面下建议切牌变化量”，不是
重开整局后的得分变化。libriichi 的 obs 只编码别家河 / 别家最近手切，
所以“全体玩家全部手切/摸切”与两个对手口径完全等价，脚本不再重复统计。

用法（先由 build/selfplay 生成 .json.gz 对局日志）：

  PYTHONPATH=. python3 -m tools.advisor.mask_experiment \
      --logs /tmp/mask_games --limit 50 \
      --out tools/advisor/data/mask_experiment.json
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
import zlib
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from tools.advisor.model_state import load_libriichi
from tools.advisor.suggest import DEFAULT_MODEL, load_session

VARIANTS = ("truth", "opp_tedashi", "opp_tsumogiri")
FIELDS = (
    "can_discard", "can_chi_low", "can_chi_mid", "can_chi_high", "can_pon",
    "can_daiminkan", "can_kakan", "can_ankan", "can_riichi",
    "can_tsumo_agari", "can_ron_agari", "can_ryukyoku",
)


def cans_active(cans) -> bool:
    return any(bool(getattr(cans, f)) for f in FIELDS)


def event_for(ev: dict, variant: str, seat: int) -> dict:
    """返回该观测变体下的事件；只改对手 dahai 的 tsumogiri。"""
    if variant == "truth" or ev.get("type") != "dahai":
        return ev
    if ev.get("actor") == seat:
        return ev
    e = dict(ev)
    e["tsumogiri"] = variant == "opp_tsumogiri"
    return e


def argmax_action(q: np.ndarray, mask: np.ndarray) -> int:
    legal = np.flatnonzero(mask)
    return int(legal[int(np.argmax(q[legal]))]) if len(legal) else -1


def _new_stats() -> defaultdict:
    return defaultdict(int)


def _add_decision(s: defaultdict, base: int, action: int,
                  obs_diff: bool, mask_diff: bool) -> None:
    s["n"] += 1
    if 0 <= base < 37:
        s["discard"] += 1
        if action == base:
            s["same"] += 1
        else:
            s["changed_discard"] += 1
            if 0 <= action < 37:
                s["tile_changed"] += 1
            else:
                s["type_changed"] += 1
    elif action == base:
        s["same_special"] += 1
    if action != base:
        s["any_changed"] += 1
    if obs_diff:
        s["obs_diff"] += 1
        if 0 <= base < 37:
            s["obs_diff_discard"] += 1
            if action != base:
                s["obs_diff_changed_discard"] += 1
    if mask_diff:
        s["mask_diff"] += 1


def _read_events(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        events = [json.loads(line) for line in f if line.strip()]
    return [e for e in events if e.get("type") not in ("start_game", "end_game")]


def evaluate(files: list[Path], model: str | Path = DEFAULT_MODEL,
             batch: int = 64, version: int = 4, threads: int = 0) -> dict:
    lib = load_libriichi()
    if threads:
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(threads)
        opts.inter_op_num_threads = 1
        sess = ort.InferenceSession(str(model), sess_options=opts,
                                    providers=["CPUExecutionProvider"])
    else:
        sess = load_session(model)
    inp = sess.get_inputs()[0].name
    nv = len(VARIANTS)
    stats = {v: _new_stats() for v in VARIANTS}
    per_seat = {v: [_new_stats() for _ in range(4)] for v in VARIANTS}
    pair = _new_stats()
    used: list[str] = []
    n_games = 0
    n_decisions = 0
    t0 = time.time()

    for path in files:
        try:
            events = _read_events(path)
        except (OSError, EOFError, ValueError, zlib.error) as exc:
            print(f"skip {path}: {type(exc).__name__}: {exc}", file=sys.stderr)
            continue
        n_games += 1
        used.append(path.name)
        recs = []  # (seat, variant, obs, mask, obs_diff, mask_diff)
        game_decisions = 0

        for seat in range(4):
            states = {v: lib.state.PlayerState(seat) for v in VARIANTS}
            for ev in events:
                for v in VARIANTS:
                    states[v].update(json.dumps(event_for(ev, v, seat),
                                                ensure_ascii=False,
                                                separators=(",", ":")))
                if not cans_active(states["truth"].last_cans):
                    continue
                game_decisions += 1
                base_obs, base_mask = states["truth"].encode_obs(version, False)
                base_obs = np.asarray(base_obs, dtype=np.float32)
                base_mask = np.asarray(base_mask, dtype=bool)
                recs.append((seat, "truth", base_obs, base_mask, False, False))
                for v in VARIANTS[1:]:
                    obs, mask = states[v].encode_obs(version, False)
                    obs = np.asarray(obs, dtype=np.float32)
                    mask = np.asarray(mask, dtype=bool)
                    recs.append((seat, v, obs, mask,
                                 not np.array_equal(base_obs, obs),
                                 not np.array_equal(base_mask, mask)))
        if not recs:
            continue

        # 同一局的 obs 拼 batch 推理，比逐决策 run 快一个数量级。
        actions = [None] * len(recs)
        for start in range(0, len(recs), batch):
            chunk = recs[start:start + batch]
            x = np.stack([r[2] for r in chunk])
            qs = sess.run(None, {inp: x})[0]
            for k, (_, _, _, mask, _, _) in enumerate(chunk):
                actions[start + k] = argmax_action(
                    np.asarray(qs[k], dtype=np.float32), mask)

        for j in range(game_decisions):
            off = j * nv
            seat = recs[off][0]
            base = actions[off]
            stats["truth"]["n"] += 1
            if 0 <= base < 37:
                stats["truth"]["discard"] += 1
            else:
                stats["truth"]["special"] += 1
            per_seat["truth"][seat]["n"] += 1
            if 0 <= base < 37:
                per_seat["truth"][seat]["discard"] += 1
            for vi, v in enumerate(VARIANTS[1:], start=1):
                _, _, _, _, obs_diff, mask_diff = recs[off + vi]
                a = actions[off + vi]
                _add_decision(stats[v], base, a, obs_diff, mask_diff)
                _add_decision(per_seat[v][seat], base, a, obs_diff, mask_diff)

            a_t = actions[off + 1]
            a_s = actions[off + 2]
            pair["n"] += 1
            if 0 <= base < 37:
                pair["discard"] += 1
            if a_t != a_s:
                pair["variant_pair_changed"] += 1
                if 0 <= base < 37:
                    pair["variant_pair_changed_discard"] += 1

        n_decisions += game_decisions
        print(f"game {n_games:4d} {path.name} decisions={game_decisions}", flush=True)

    elapsed = time.time() - t0
    return {
        "model": str(model),
        "version": version,
        "variants": {
            "truth": "真实 tsumogiri 标签",
            "opp_tedashi": "对手弃牌全部 tsumogiri=False（当前 live 口径）",
            "opp_tsumogiri": "对手弃牌全部 tsumogiri=True",
        },
        "note": "libriichi obs 只编码别家河/最近手切；全体玩家口径与对手口径等价。",
        "games": n_games,
        "files": used,
        "decisions": n_decisions,
        "stats": {v: dict(s) for v, s in stats.items()},
        "per_seat": {v: [dict(x) for x in xs] for v, xs in per_seat.items()},
        "pair_tedashi_vs_tsumogiri": dict(pair),
        "elapsed_s": round(elapsed, 2),
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }


def _rate(s: dict, key: str, denom: str) -> float:
    d = s.get(denom, 0)
    return s.get(key, 0) / d if d else 0.0


def print_summary(result: dict) -> None:
    print(f"games={result['games']} decisions={result['decisions']} "
          f"elapsed={result['elapsed_s']}s")
    for v in VARIANTS:
        s = result["stats"][v]
        print(
            f"{v:14s} n={s.get('n', 0):6d} discard={s.get('discard', 0):6d} "
            f"obs_diff={s.get('obs_diff', 0):6d} "
            f"changed_discard={s.get('changed_discard', 0):5d}/"
            f"{s.get('discard', 0)} ({_rate(s, 'changed_discard', 'discard'):6.2%}) "
            f"diff_subset={s.get('obs_diff_changed_discard', 0)}/"
            f"{s.get('obs_diff_discard', 0)} "
            f"({_rate(s, 'obs_diff_changed_discard', 'obs_diff_discard'):6.2%}) "
            f"any={s.get('any_changed', 0)}/{s.get('n', 0)} "
            f"mask_diff={s.get('mask_diff', 0)}"
        )
    p = result["pair_tedashi_vs_tsumogiri"]
    print(f"tedashi vs tsumogiri: changed={p.get('variant_pair_changed', 0)}/"
          f"{p.get('n', 0)} "
          f"({p.get('variant_pair_changed', 0) / max(1, p.get('n', 0)):.2%}), "
          f"discard_changed={p.get('variant_pair_changed_discard', 0)}/"
          f"{p.get('discard', 0)} "
          f"({p.get('variant_pair_changed_discard', 0) / max(1, p.get('discard', 0)):.2%})")
    print("per_seat changed_discard / discard:")
    for v in VARIANTS[1:]:
        parts = []
        for seat, s in enumerate(result["per_seat"][v]):
            parts.append(f"{seat}:{s.get('changed_discard', 0)}/{s.get('discard', 0)}")
        print(f"  {v:14s} " + " ".join(parts))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", nargs="+", help="单个或多个 .json.gz 对局日志")
    ap.add_argument("--logs", help="目录，读取其中 *.json.gz（可和 --files 同用）")
    ap.add_argument("--limit", type=int, default=0, help="只取前 N 局（0=全部）")
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--version", type=int, default=4)
    ap.add_argument("--threads", type=int, default=0,
                    help="ONNX intra-op 线程数（默认交给 ORT；多进程分片时可设 2）")
    ap.add_argument("--out", help="结果 JSON 路径")
    a = ap.parse_args(argv)

    files: list[Path] = [Path(x) for x in (a.files or [])]
    if a.logs:
        files += sorted(Path(a.logs).glob("*.json.gz"))
    if a.limit:
        files = files[:a.limit]
    if not files:
        ap.error("需要 --files 或 --logs")

    result = evaluate(files, a.model, batch=a.batch, version=a.version,
                      threads=a.threads)
    print_summary(result)
    if a.out:
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
