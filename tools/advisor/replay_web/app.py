#!/usr/bin/env python3
"""Serve the replay viewer for a paipu JSON.

用法：
  python3 tools/advisor/replay_web/app.py tools/advisor/data/paipu/game1.json --me 3 --port 8765
然后浏览器打开 http://localhost:8765
"""
import argparse
import http.server
import json
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(ROOT))))  # 项目根 mortal-c
sys.path.insert(0, os.path.dirname(ROOT))  # tools/advisor

from replay import build  # noqa: E402


class Handler(http.server.SimpleHTTPRequestHandler):
    game = None

    def __init__(self, *a, **kw):
        super().__init__(*a, directory=ROOT, **kw)

    def do_GET(self):
        if self.path.startswith("/api/game"):
            body = json.dumps(self.game, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
            return
        super().do_GET()

    def log_message(self, fmt, *args):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paipu")
    ap.add_argument("--me", type=int, required=True, help="自己座次 0=起家")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--advice", default=None, help="advice.json（advice.py 产出）")
    args = ap.parse_args()

    advice = None
    if args.advice:
        advice = json.loads(open(args.advice, encoding="utf-8").read())
    game = build(args.paipu, args.me, advice)
    Handler.game = game
    srv = http.server.ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"serving {args.paipu} ({len(game['steps'])} steps) on http://{args.host}:{args.port}")
    srv.serve_forever()


if __name__ == "__main__":
    main()
