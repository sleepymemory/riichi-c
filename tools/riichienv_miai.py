#!/usr/bin/env python3
"""MIAI / Mikiri (v2613) as a riichienv seat.

MIAI reads one seat's private hand and the public MJAI events; hidden tiles
are `?`.  The riichienv log is omniscient, so :func:`sanitize_event` masks the
other seats' hands and draws before feeding each event to the session.

Layout (gitignored, under build/miai/):
    native/libmikiri_c.so, native/mikiri.json      built from the mikiri
                                                    source (the GitHub release
                                                    binary needs GLIBC >= 2.32)
    bindings/python/mikiri/                        Python ctypes binding
    riichi-4p-2613.safetensors                     model package

Env overrides: MIAI_DIR, MIAI_LIB, MIAI_MODEL.
"""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MIAI_DIR = os.environ.get("MIAI_DIR", os.path.join(ROOT, "build", "miai"))
DEFAULT_BOT = "B"


def load_library(lib_path: str | None = None):
    """Load MikiriLibrary from the prebuilt shared library."""
    binding = os.path.join(MIAI_DIR, "bindings", "python")
    if binding not in sys.path:
        sys.path.insert(0, binding)
    from mikiri import MikiriLibrary  # noqa: PLC0415

    lib_path = lib_path or os.environ.get(
        "MIAI_LIB", os.path.join(MIAI_DIR, "native", "libmikiri_c.so")
    )
    return MikiriLibrary(lib_path)


def load_model(lib, model_path: str | None = None):
    """Load a .safetensors model package.  The library is shared by all seats."""
    model_path = model_path or os.environ.get(
        "MIAI_MODEL", os.path.join(MIAI_DIR, "riichi-4p-2613.safetensors")
    )
    return lib.load_file(model_path)


def sanitize_event(ev: dict, seat: int) -> dict:
    """Hide private tiles of the other seats for a single-seat MIAI session."""
    t = ev.get("type")
    if t == "start_kyoku":
        th = ev.get("tehais")
        if isinstance(th, list):
            out = dict(ev)
            out["tehais"] = [
                list(h) if i == seat else ["?"] * len(h) for i, h in enumerate(th)
            ]
            return out
    elif t == "tsumo":
        if ev.get("actor") != seat:
            out = dict(ev)
            out["pai"] = "?"
            return out
    # Calls reveal their consumed tiles to everyone (chi/pon/daiminkan/kakan),
    # and Mikiri requires them to be known; nothing to mask there.
    return ev


class MiaiAgent:
    """Stateful MIAI session for one seat (one game; create a new one per game)."""

    def __init__(self, lib, model, seat: int, bot: str = DEFAULT_BOT):
        self.lib = lib
        self.model = model
        self.seat = seat
        self.bot = bot
        self.session = model.new_mjai_session(seat=seat, bot=bot)
        self.pending = None
        self.n_events = 0
        self.n_replies = 0
        self.n_unmatched = 0

    def close(self):
        if self.session is not None:
            self.session.close()
            self.session = None

    def feed(self, ev: dict):
        """Feed one (sanitized) mjai event; store a non-idle reply for take_action."""
        self.n_events += 1
        res = self.session.feed(sanitize_event(ev, self.seat))
        reply = res.get("reply")
        if reply is not None:
            self.pending = reply
            self.n_replies += 1
        return res

    def take_action(self, obs, pass_action=None):
        """Convert the pending reply to a riichienv Action (None -> pass if available)."""
        reply = self.pending
        self.pending = None
        if reply is None or reply.get("type") == "none":
            return pass_action, reply
        act = obs.select_action_from_mjai(json.dumps(reply, ensure_ascii=False))
        if act is None:
            self.n_unmatched += 1
            return pass_action, reply
        return act, reply
