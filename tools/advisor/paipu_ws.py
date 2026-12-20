#!/usr/bin/env python3
"""对局 WS 帧 -> paipu JSON（与浏览器导出同构：head + data.actions）。

输入是 win_ws3.ps1 / win_cdp_ws.ps1 抓的帧 JSON 列表（每项 {opcode,len,data(base64)}），
取最大的一帧（GameDetailRecords），用仓库内 `tools/advisor/proto/protocol_pb2.py`
（源自 ms_api 0.11.252，见 proto/README.md）解码成 actions。

不依赖 `/tmp`，也不需要旧版 `liqi_pb2.py`。
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.advisor.proto import protocol_pb2 as pb  # noqa: E402
from google.protobuf.json_format import MessageToDict  # noqa: E402


def _obj(msg) -> dict:
    return MessageToDict(msg, preserving_proto_field_name=True)


def decode_frame(b64: str) -> dict:
    b = base64.b64decode(b64)
    w = pb.Wrapper()
    w.ParseFromString(b[3:])
    r = pb.ResGameRecord()
    r.ParseFromString(w.data)
    inner = pb.Wrapper()
    inner.ParseFromString(r.data)
    g = pb.GameDetailRecords()
    g.ParseFromString(inner.data)

    actions = []
    for a in g.actions:
        e = {"passed": int(a.passed), "type": int(a.type)}
        if a.type == 1:
            rw = pb.Wrapper()
            rw.ParseFromString(a.result)
            name = rw.name.rsplit(".", 1)[-1]
            cls = getattr(pb, name)
            m = cls()
            m.ParseFromString(rw.data)
            e["result"] = {"name": name, "data": _obj(m)}
        elif a.type == 2:
            e["user_input"] = _obj(a.user_input)
        elif a.type == 3:
            e["user_event"] = _obj(a.user_event)
        elif a.type == 4:
            e["game_event"] = int(a.game_event)
        actions.append(e)

    return {
        "head": _obj(r.head),
        "data": {"name": "GameDetailRecords",
                 "data": {"version": g.version, "records": [], "actions": actions}},
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("frames_json")
    ap.add_argument("--frame-index", type=int, default=-1)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    d = json.load(open(args.frames_json, encoding="utf-8-sig"))
    f = d[args.frame_index] if args.frame_index >= 0 else max(d, key=lambda x: int(x["len"]))
    doc = decode_frame(f["data"])
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, ensure_ascii=False, indent=1)
    acts = doc["data"]["data"]["actions"]
    print(f"uuid={doc['head']['uuid']} actions={len(acts)} -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
