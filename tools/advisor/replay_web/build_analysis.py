#!/usr/bin/env python3
"""Generate one day's analysis summary for the replay web UI.

Reads the current (libriichi-aligned) advice JSON in ``data/paipu`` and the
previous-encoding snapshot in ``data/games/prev_<yymmdd>`` (created before the
advice files were rebuilt).  The output is written to
``data/games/analysis_<yymmdd>.json`` and served by ``/api/analysis``.

Usage:
  PYTHONPATH=. python3 tools/advisor/replay_web/build_analysis.py --date 2026-12-19
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
ADVISOR = ROOT / "tools" / "advisor"
DATA = ADVISOR / "data"
PAIPU_DIR = DATA / "paipu"
GAMES_DIR = DATA / "games"
CALL_KINDS = {"chi", "pon", "daiminkan"}


def _key(d: dict):
    return (int(d.get("kyoku", 0)), round(float(d.get("t", 0)), 3),
            str(d.get("kind", "")), str(d.get("mode", "")))


def _choice(d: dict) -> dict:
    out = {"mode": d.get("mode"), "ok": bool(d.get("ok"))}
    if d.get("mode") == "call":
        out.update({
            "q_call": d.get("q_call"),
            "q_pass": d.get("q_pass"),
            "delta": d.get("delta"),
        })
    else:
        out.update({
            "top": d.get("top") or [],
            "margin": d.get("margin"),
            "moqie": d.get("moqie"),
        })
    return out


def _example(old: dict, new: dict) -> dict:
    return {
        "kyoku": new.get("kyoku"),
        "t": round(float(new.get("t", 0)), 2),
        "kind": new.get("kind"),
        "actual": new.get("actual"),
        "old": _choice(old),
        "new": _choice(new),
        "old_ok": bool(old.get("ok")),
        "new_ok": bool(new.get("ok")),
    }


def _stats(decisions: list[dict]) -> dict:
    n = sum(1 for d in decisions if d.get("mode") != "call")
    hit = sum(1 for d in decisions if d.get("mode") != "call" and d.get("ok"))
    n_call = sum(1 for d in decisions if d.get("mode") == "call")
    hit_call = sum(1 for d in decisions if d.get("mode") == "call" and d.get("ok"))
    return {
        "n": n, "hit": hit, "rate": round(hit / n, 4) if n else 0.0,
        "n_call": n_call, "hit_call": hit_call,
    }


def _result(head: dict, me: int) -> dict:
    result = ((head.get("result") or {}).get("players") or [])
    for i, p in enumerate(result):
        if p.get("seat") == me and me is not None:
            return {"rank": i + 1, "points": p.get("total_point")}
    return {"rank": None, "points": None}


def _load(path: Path):
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def build(date: str, old_dir: str | None = None, notes_path: str | None = None) -> dict:
    src = datetime.strptime(date, "%Y-%m-%d")
    yymmdd = src.strftime("%y%m%d")
    old_dir_path = Path(old_dir) if old_dir else GAMES_DIR / ("prev_" + src.strftime("%Y%m%d"))
    if not old_dir and not old_dir_path.exists() and (GAMES_DIR / ("prev_" + yymmdd)).exists():
        old_dir_path = GAMES_DIR / ("prev_" + yymmdd)
    notes = _load(Path(notes_path)) if notes_path else _load(
        GAMES_DIR / ("analysis_notes_" + yymmdd + ".json"))

    index = _load(GAMES_DIR / "index.json") or {}
    games = []
    for uuid, meta in index.items():
        if not str(uuid).startswith(yymmdd + "-"):
            continue
        paipu = _load(PAIPU_DIR / (uuid + ".json"))
        if not paipu:
            continue
        new_doc = _load(PAIPU_DIR / (uuid + ".advice.json")) or {}
        old_doc = _load(old_dir_path / (uuid + ".advice.json")) or {}
        new = new_doc.get("decisions") or {}
        old = old_doc.get("decisions") or {}
        new_by_key = {_key(d): d for d in new.values()}
        old_by_key = {_key(d): d for d in old.values()}
        common_keys = [k for k in old_by_key if k in new_by_key]
        common_new = [new_by_key[k] for k in common_keys]
        common_old = [old_by_key[k] for k in common_keys]

        fixed = [new_by_key[k] for k in common_keys
                 if not old_by_key[k].get("ok") and new_by_key[k].get("ok")]
        broken = [new_by_key[k] for k in common_keys
                  if old_by_key[k].get("ok") and not new_by_key[k].get("ok")]
        top_changed = 0
        for k in common_keys:
            o, n = old_by_key[k], new_by_key[k]
            if o.get("mode") == "call" or n.get("mode") == "call":
                if bool(o.get("ok")) != bool(n.get("ok")):
                    top_changed += 1
            elif (o.get("top") or [[None]])[0][0] != (n.get("top") or [[None]])[0][0]:
                top_changed += 1
        new_extra = [new_by_key[k] for k in new_by_key if k not in old_by_key]
        old_extra = [old_by_key[k] for k in old_by_key if k not in new_by_key]

        head = paipu.get("head") or {}
        me = int(meta.get("me", 0))
        game = {
            "uuid": uuid,
            "title": meta.get("title") or "",
            "me": me,
            "imported_at": meta.get("imported_at"),
            "steps": meta.get("steps"),
            "players": meta.get("players") or [],
            "result": _result(head, me),
            "new": _stats(list(new.values())),
            "old": _stats(list(old.values())),
            "common": {
                "n": len(common_keys),
                "old_hit": sum(1 for d in common_old if d.get("ok")),
                "new_hit": sum(1 for d in common_new if d.get("ok")),
                "fixed": len(fixed),
                "broken": len(broken),
                "top_changed": top_changed,
            },
            "new_decisions": len(new),
            "old_decisions": len(old),
            "new_extra": len(new_extra),
            "old_extra": len(old_extra),
            "fixed_examples": [
                _example(old_by_key[_key(d)], d) for d in fixed[:8]],
            "broken_examples": [
                _example(old_by_key[_key(d)], d) for d in broken[:8]],
        }
        games.append(game)

    games.sort(key=lambda g: g.get("imported_at") or "")
    ranks = [g["result"]["rank"] for g in games if g["result"]["rank"]]
    points = [g["result"]["points"] for g in games if g["result"]["points"] is not None]
    new_tot = {"n": sum(g["new"]["n"] for g in games),
               "hit": sum(g["new"]["hit"] for g in games),
               "n_call": sum(g["new"]["n_call"] for g in games),
               "hit_call": sum(g["new"]["hit_call"] for g in games)}
    old_tot = {"n": sum(g["old"]["n"] for g in games),
               "hit": sum(g["old"]["hit"] for g in games),
               "n_call": sum(g["old"]["n_call"] for g in games),
               "hit_call": sum(g["old"]["hit_call"] for g in games)}
    new_tot["rate"] = round(new_tot["hit"] / new_tot["n"], 4) if new_tot["n"] else 0.0
    old_tot["rate"] = round(old_tot["hit"] / old_tot["n"], 4) if old_tot["n"] else 0.0
    common_tot = {
        "n": sum(g["common"]["n"] for g in games),
        "old_hit": sum(g["common"]["old_hit"] for g in games),
        "new_hit": sum(g["common"]["new_hit"] for g in games),
        "fixed": sum(g["common"]["fixed"] for g in games),
        "broken": sum(g["common"]["broken"] for g in games),
        "top_changed": sum(g["common"]["top_changed"] for g in games),
    }
    return {
        "date": date,
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "summary": {
            "games": len(games),
            "top3": sum(1 for r in ranks if r <= 3),
            "total_points": sum(points),
            "steps": sum(g["steps"] or 0 for g in games),
            "new": new_tot,
            "old": old_tot,
            "common": common_tot,
            "new_decisions": sum(g["new_decisions"] for g in games),
            "old_decisions": sum(g["old_decisions"] for g in games),
            "new_extra": sum(g["new_extra"] for g in games),
            "old_extra": sum(g["old_extra"] for g in games),
        },
        "games": games,
        "notes": notes or {},
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True, help="YYYY-MM-DD")
    ap.add_argument("--old-dir", default=None)
    ap.add_argument("--notes", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    out = build(a.date, a.old_dir, a.notes)
    yymmdd = datetime.strptime(a.date, "%Y-%m-%d").strftime("%y%m%d")
    path = Path(a.out) if a.out else GAMES_DIR / ("analysis_" + yymmdd + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)
    print(f"[analysis] {a.date}: {out['summary']['games']} 局 -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
