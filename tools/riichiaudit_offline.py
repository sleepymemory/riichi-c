#!/usr/bin/env python3
"""RiichiAudit 离线读牌工具 —— 仅限“已结束”的牌谱 / 复盘，禁止用于进行中对局。

许可限制（weights/LICENSE-WEIGHTS 第 3–5 条，必须遵守）:
  * 权重/衍生模型不得用于**实时对局分析**（real-time match analysis），也不得向
    他人提供实时对局分析；即禁止 live / 在线实盘辅助 / 在线对手。
  * 只允许用于**已结束**牌谱的复盘、研究、离线统计。唯一例外是平台/赛事主办方
    对其自己赛事的转播用途（且结果在比赛结束前不得到达选手）；本项目不适用该例外。
  * 若再分发权重或其衍生模型，必须附带完整许可、注明来源与修改，并保留第 3/4 条。

本工具因此强制要求输入日志以 MJAI 事件 ``end_game`` 结束；任何未结束的日志都会
被拒绝（不会加载模型）。它不提供任何实时/在线接口，也不是 riichienv 的座位代理。

用法:
    ~/.venvs/riichienv/bin/python tools/riichiaudit_offline.py \
        --log build/research/p0_table/p0/0000.jsonl --seat 0 \
        [--room throne|jade] [--moments last|all] [--topk 3] [--json out.json]

    # 也可作为函数:
    from tools.riichiaudit_offline import analyze_finished_log, format_summary
    s = analyze_finished_log("build/research/p0_table/p0/0000.jsonl", seat=0)

输入是 MJAI 事件 JSONL（如 rh_table / riichienv 对局日志）：一局一文件，事件流含
start_game … start_kyoku … end_kyoku … end_game。对每个半局、目标 seat 的每个决策
时点（自席摸牌后，或自席吃/碰后），按 RiichiAudit ``view.look`` 的要求把其他家
配牌与摸牌写成 ``"?"``，调用 ``weights/our_reader.safetensors``（CPU）输出对三家
（下家/对家/上家）的：放铳（danger）概率、待牌（waits）概率、听牌（tenpai）概率。
默认每个半局只汇总目标 seat 最后一个决策时点；``--moments all`` 会跑全部时点并
汇总（平均听牌率等）。只打印摘要，不输出整局原始事件。

模型来源: /tmp/io_repos/RiichiAudit（可用 RIICHIAUDIT_ROOT 覆盖）。
权重: <root>/weights/our_reader.safetensors（83,233,560 B）;
默认依赖 torch + numpy，CPU 推理，单次约 20–30 ms（本机实测）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

DEFAULT_AUDIT_ROOT = Path(os.environ.get("RIICHIAUDIT_ROOT", "/tmp/io_repos/RiichiAudit"))
DEFAULT_WEIGHTS = DEFAULT_AUDIT_ROOT / "weights" / "our_reader.safetensors"
OPPONENTS = ("下家", "对家", "上家")


class UnfinishedLogError(ValueError):
    """输入不是已结束的对局（缺少/未以 end_game 结束）——许可不允许分析进行中对局。"""


class MissingModelError(RuntimeError):
    """RiichiAudit 源码或权重不可用。"""


def _ensure_audit_on_path(root: Path) -> None:
    src = str(root / "src")
    if src not in sys.path:
        sys.path.insert(0, src)


def load_events(path: str | os.PathLike) -> list[dict]:
    """读取 MJAI 事件 JSONL。"""
    events = []
    with open(path, "r", encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{ln}: 非法 JSON: {exc}") from exc
    return events


def require_finished(events: list[dict]) -> None:
    """硬性许可守卫：只接受以 ``end_game`` 结束的完整对局。"""
    if not events:
        raise UnfinishedLogError("日志为空")
    last = events[-1].get("type")
    if last != "end_game":
        raise UnfinishedLogError(
            "拒绝：日志未以 MJAI end_game 结束（最后事件为 %r）。"
            "RiichiAudit 权重许可禁止分析仍进行中的对局/live；只允许已结束牌谱的离线复盘。" % last
        )


def split_kyoku(events: list[dict]) -> list[list[dict]]:
    """把整局事件切成半局段（都从 start_kyoku 开始）。"""
    out = []
    cur = None
    for ev in events:
        ty = ev.get("type")
        if ty == "start_kyoku":
            if cur is not None:
                out.append(cur)
            cur = [ev]
        elif cur is not None:
            cur.append(ev)
            if ty in ("end_kyoku", "end_game"):
                out.append(cur)
                cur = None
    if cur is not None:
        out.append(cur)
    return out


def sanitize_for_seat(ev: dict, me: int) -> dict:
    """隐藏其他家的配牌和摸牌（``?``），只保留目标 seat 可见的公开信息。"""
    ty = ev.get("type")
    if ty == "start_kyoku":
        out = dict(ev)
        th = ev.get("tehais") or []
        out["tehais"] = [list(h) if i == me else ["?"] * len(h) for i, h in enumerate(th)]
        return out
    if ty == "tsumo" and ev.get("actor") != me:
        out = dict(ev)
        out["pai"] = "?"
        return out
    return ev


def moments_for_seat(seg: list[dict], me: int) -> list[int]:
    """目标 seat 需要打牌的时点：自席 tsumo、或自席 chi/pon 之后。"""
    out = []
    for i, ev in enumerate(seg):
        ty = ev.get("type")
        if ty == "tsumo" and ev.get("actor") == me:
            out.append(i)
        elif ty in ("chi", "pon") and ev.get("actor") == me:
            out.append(i)
    return out


def _load_reader(weights: str | os.PathLike):
    root = DEFAULT_AUDIT_ROOT
    _ensure_audit_on_path(root)
    try:
        from riichiaudit.reader.live import Reader  # noqa: PLC0415
    except Exception as exc:  # noqa: BLE001
        raise MissingModelError(
            f"无法导入 riichiaudit.reader（root={root}）: {exc}。"
            "需要 torch>=2.6、numpy>=2.0 与 RiichiAudit 源码。"
        ) from exc
    weights = Path(weights)
    if not weights.exists():
        raise MissingModelError(f"权重不存在: {weights}")
    t0 = time.perf_counter()
    reader = Reader(weights, "cpu")
    return reader, time.perf_counter() - t0


def _topk(scores, names, k: int):
    idx = sorted(range(len(scores)), key=lambda i: float(scores[i]), reverse=True)[:k]
    return [[names[i], round(float(scores[i]), 4)] for i in idx]


def summarize_view(danger, waits, tenpai, names, topk: int) -> dict:
    opps = []
    for r in range(3):
        opps.append({
            "tenpai": round(float(tenpai[r]), 4),
            "waits": _topk(waits[r], names, topk),
            "danger": _topk(danger[r], names, topk),
        })
    return {"opponents": opps}


def analyze_finished_log(log_path: str | os.PathLike, seat: int, room: str = "throne",
                         moments: str = "last", topk: int = 3,
                         weights: str | os.PathLike | None = None) -> dict:
    """离线分析一个**已结束** MJAI 日志，返回摘要 dict（不写盘）。

    seat: 0..3（自席）；room: "throne" 或 "jade"；
    moments: "last"（每半局只看最后一个决策时点）或 "all"（全部时点，摘要取末时点 +
    全部时点的聚合）。未以 end_game 结束的日志会抛 UnfinishedLogError。
    """
    if seat not in (0, 1, 2, 3):
        raise ValueError("seat 必须是 0..3")
    if moments not in ("last", "all"):
        raise ValueError("moments 必须是 'last' 或 'all'")
    events = load_events(log_path)
    require_finished(events)
    if not any(ev.get("type") == "start_kyoku" for ev in events):
        raise ValueError("日志中没有 start_kyoku")

    root = DEFAULT_AUDIT_ROOT
    _ensure_audit_on_path(root)
    from riichiaudit.reader import view  # noqa: PLC0415
    from riichiaudit.tiles.codes import TILES  # noqa: PLC0415

    reader, load_s = _load_reader(weights or DEFAULT_WEIGHTS)
    names = list(TILES[:34])
    room_id = view.ROOMS[room]

    segments = split_kyoku(events)
    kyoku_out = []
    all_tenpai = []
    all_danger = []
    n_views = 0
    n_skipped = 0
    infer_s = 0.0
    for ki, seg in enumerate(segments):
        ms = moments_for_seat(seg, seat)
        if not ms:
            continue
        picks = ms if moments == "all" else [ms[-1]]
        views = []
        meta = []
        for i in picks:
            ev = [sanitize_for_seat(x, seat) for x in seg[: i + 1]]
            try:
                views.append(view.look(ev, seat, room_id))
                meta.append({"i": i, "type": seg[i].get("type")})
            except Exception:  # noqa: BLE001 - 单时点异常不影响整局
                n_skipped += 1
        if not views:
            continue
        t0 = time.perf_counter()
        danger, waits, tenpai = reader.ask(view.pack(views))
        infer_s += time.perf_counter() - t0
        n_views += len(views)
        all_tenpai.append(tenpai)
        all_danger.append(danger)

        st = seg[0]
        last_view = summarize_view(danger[-1], waits[-1], tenpai[-1], names, topk)
        kyoku_out.append({
            "id": ki + 1,
            "bakaze": st.get("bakaze"),
            "kyoku": st.get("kyoku"),
            "honba": st.get("honba"),
            "moment": meta[-1]["type"],
            "n_moments": len(views),
            "total_moments": len(ms),
            **last_view,
        })
    if not kyoku_out:
        raise ValueError("日志中没有任何可分析的座位决策时点")

    import numpy as np  # noqa: PLC0415
    t_all = np.concatenate(all_tenpai, axis=0) if all_tenpai else np.zeros((0, 3))
    d_all = np.concatenate(all_danger, axis=0) if all_danger else np.zeros((0, 3, 34))
    agg = {
        "views": n_views,
        "skipped": n_skipped,
        "mean_tenpai_by_opp": [round(float(t_all[:, r].mean()), 4) if len(t_all) else None for r in range(3)],
        "max_danger_by_opp": [round(float(d_all[:, r, :].max()), 4) if len(d_all) else None for r in range(3)],
    }
    return {
        "log": str(log_path),
        "seat": seat,
        "room": room,
        "finished": True,
        "n_kyoku": len(kyoku_out),
        "views": n_views,
        "skipped": n_skipped,
        "load_s": round(load_s, 3),
        "infer_s": round(infer_s, 4),
        "ms_per_view": round(1000 * infer_s / n_views, 2) if n_views else None,
        "kyoku": kyoku_out,
        "aggregate": agg,
    }


def format_summary(s: dict, topk: int = 3) -> str:
    """把摘要格式化成紧凑文本（不打印整局原始事件）。"""
    lines = [
        f"RiichiAudit 离线读牌（已结束牌谱） seat={s['seat']} room={s['room']} "
        f"半局={s['n_kyoku']} 时点={s['views']} 跳过={s['skipped']} "
        f"加载={s['load_s']}s 推理={s['infer_s']}s ({s['ms_per_view']}ms/时点)"
    ]
    for k in s["kyoku"]:
        parts = [f"{OPPONENTS[r]} 听牌{k['opponents'][r]['tenpai']*100:.1f}% "
                 f"待牌[{_fmt_list(k['opponents'][r]['waits'], topk)}] "
                 f"危险[{_fmt_list(k['opponents'][r]['danger'], topk)}]" for r in range(3)]
        lines.append(f"局{k['id']} {k['bakaze']}{k['kyoku']} 本场{k['honba']} "
                     f"末时点={k['moment']}(已评{k['n_moments']}/共{k.get('total_moments', k['n_moments'])}时点): " + " | ".join(parts))
    a = s["aggregate"]
    mt = ", ".join("—" if v is None else f"{v*100:.1f}%" for v in a["mean_tenpai_by_opp"])
    md = ", ".join("—" if v is None else f"{v*100:.1f}%" for v in a["max_danger_by_opp"])
    lines.append(f"聚合: 平均听牌率(下/对/上)={mt} 最大危险(下/对/上)={md}")
    lines.append("许可提示: 仅限已结束牌谱的离线复盘/研究；禁止用于进行中对局、live 或在线实盘辅助。")
    return "\n".join(lines)


def _fmt_list(items, topk):
    return " ".join(f"{name}={p*100:.1f}%" for name, p in items[:topk])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", required=True, help="已结束的 MJAI 事件 JSONL（必须以 end_game 结束）")
    ap.add_argument("--seat", type=int, required=True, help="目标自席 0..3")
    ap.add_argument("--room", choices=sorted(["throne", "jade"]), default="throne", help="雀魂房间输入（默认 throne）")
    ap.add_argument("--moments", choices=["last", "all"], default="last",
                    help="last=每半局最后一个决策时点；all=全部时点（聚合用）")
    ap.add_argument("--topk", type=int, default=3, help="每类输出前 k 张牌")
    ap.add_argument("--weights", default=None, help="our_reader.safetensors 路径（默认 /tmp/io_repos/RiichiAudit/weights/）")
    ap.add_argument("--json", default=None, help="把摘要（非原始事件）写到 JSON 文件")
    args = ap.parse_args(argv)
    if args.topk < 1:
        ap.error("--topk 必须 >= 1")
    try:
        s = analyze_finished_log(args.log, args.seat, args.room, args.moments, args.topk, args.weights)
    except UnfinishedLogError as exc:
        print(f"[拒绝] {exc}", file=sys.stderr)
        return 2
    except MissingModelError as exc:
        print(f"[缺模型] {exc}", file=sys.stderr)
        return 3
    print(format_summary(s, args.topk))
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(s, f, ensure_ascii=False, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
