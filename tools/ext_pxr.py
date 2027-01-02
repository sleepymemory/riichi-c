#!/usr/bin/env python3
"""PXR (pxr-mahjong) as an external seat for the heterogeneous table `tools/rh_table.py`.

Adapter contract (see the docstring of `tools/rh_table.py`): `create_agent(seat, spec)`
returns an agent with `feed(event)`, `act(obs, legal_actions) -> riichienv Action | None`
and optional `end_game()` / `close()`.  `spec` is `{"kind": "p", "path": <weights>,
"label": "p:<basename>"}`.

Upstream: <https://github.com/ShintaroMinami/pxr-mahjong> (MIT License,
Copyright (c) 2026 Shintaro Minami).  The code is MIT; the model weights from
`pxr_7M_v1.3` on are MIT (`LICENSE`), while v1.0-v1.2 weights are CC BY-NC 4.0
(`LICENSE-WEIGHTS`) and must not be used with this adapter.  The upstream code is
not vendored here: `pxr-mahjong` is a separate package and its weights are loaded
from a local `.pt` file, not distributed with this repository.

PXR already speaks RiichiEnv's observation lane: `PxrPlayer.act(obs)` reads the
seat's own masked MJAI events from `obs.new_events()`, keeps the game state from
them, and returns one of `obs.legal_actions()` - a real riichienv `Action`, so no
121-index / mjai translation is needed here (PXR does it internally).  The
upstream loop (README) uses one `PxrPlayer` per seat and calls `act` for every
observation of that seat; each `PxrAgent` here owns one such player, keyed to
game 0 of the single RiichiEnv loop, and `end_game()` drops that carried state.
`feed()` therefore only counts events: PXR pulls its own event stream from the
Observation.  A PXR exception or an action outside `legal_actions` yields `None`,
which `rh_table` turns into a PASS / `legal_actions[0]` fallback (counted in
`n_unmatched` only for illegal actions; errors are counted in `n_errors`).

Dependencies / environment
--------------------------
Upstream pins `riichienv==0.4.8`, `yamawake==0.21.1`, `torch>=2.15`; the wheels
tried here (cp313) were run with torch 2.12.1+cu130 and with both riichienv
0.4.8 and 0.4.11 without observable difference.  The wheels are not installed in
`~/.venvs/riichienv`; point `PXR_SITE` (os.pathsep separated) at a site directory
holding `pxr_mahjong` + `yamawake` (and optionally riichienv 0.4.8), or use the
default fallbacks `/tmp/pxr_ext_site`, `/tmp/pxr_env`.  Such a directory is
appended to `sys.path` so it never shadows an already imported riichienv.
Alternatively pre-set `PYTHONPATH` to that directory.

Env vars (read here or by `PxrPlayer` itself):
  PXR_DEVICE  torch device ("cpu", "cuda", "mps"); unset = PXR's default: CUDA if
              available, else MPS, else CPU.
  PXR_SAMPLE  "deterministic" (default) or "stochastic".
  PXR_SEED    seed for stochastic sampling.
  PXR_THREADS CPU torch threads for PXR (0 = chosen per batch).
"""
from __future__ import annotations

import gc
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

# Site directories tried when `pxr_mahjong` is not already importable.  The ones
# from PXR_SITE (os.pathsep separated) come first.  They are appended, not
# prepended, so a riichienv already imported by rh_table (e.g. 0.4.11) stays.
DEFAULT_SITE_DIRS = ("/tmp/pxr_ext_site", "/tmp/pxr_env")


def _site_dirs() -> list[str]:
    env = os.environ.get("PXR_SITE", "")
    dirs = [p for p in env.split(os.pathsep) if p]
    for d in DEFAULT_SITE_DIRS:
        if d not in dirs:
            dirs.append(d)
    return dirs


def import_pxr():
    """Return the `pxr_mahjong` module, adding a site directory to `sys.path` if needed."""
    try:
        import pxr_mahjong  # noqa: PLC0415
        return pxr_mahjong
    except ImportError:
        pass
    added = []
    for d in _site_dirs():
        if os.path.isdir(d) and d not in sys.path:
            sys.path.append(d)
            added.append(d)
    try:
        import pxr_mahjong  # noqa: PLC0415
        return pxr_mahjong
    except ImportError as exc:
        raise RuntimeError(
            "pxr-mahjong is not importable (install the cp313 wheels into a site "
            f"directory and set PXR_SITE; appended now: {added}): {exc}"
        ) from exc


def action_key(a):
    """Comparable identity of a riichienv Action.

    riichienv creates fresh Action objects per `legal_actions()` call and has no
    cross-object equality usable here, so compare (action type, tile, consumed
    tiles).  `consume_tiles` is sorted because its order is not meaningful for
    matching a call.
    """
    tile = getattr(a, "tile", None)
    try:
        tile = int(tile) if tile is not None else None
    except (TypeError, ValueError):
        tile = None
    cons = tuple(sorted(int(t) for t in (getattr(a, "consume_tiles", None) or ())))
    atype = getattr(a, "action_type", None)
    return (str(atype), tile, cons)


def _cuda_available() -> bool:
    try:
        import torch  # noqa: PLC0415
        return bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001
        return False


class PxrAgent:
    """One seat's PXR player, cached across games by `rh_table` like `OurAgent`."""

    def __init__(self, seat: int, spec: dict, player):
        self.seat = int(seat)
        self.spec = dict(spec)
        self.player = player
        self.n_events = 0          # events seen via feed() (PXR itself reads obs.new_events())
        self.n_act = 0             # legal actions returned
        self.n_unmatched = 0       # PXR action outside legal_actions -> None
        self.n_errors = 0          # PXR / conversion errors -> None

    def describe(self) -> dict:
        try:
            d = self.player.describe()
        except Exception:  # noqa: BLE001
            d = {}
        return {"seat": self.seat, "kind": "pxr", **d,
                "n_events": self.n_events, "n_act": self.n_act,
                "n_unmatched": self.n_unmatched, "n_errors": self.n_errors}

    def _error(self, where: str, exc: BaseException) -> None:
        self.n_errors += 1
        if self.n_errors <= 8:
            print(f"[pxr] seat={self.seat} {where} error ({self.n_errors}): "
                  f"{type(exc).__name__}: {exc}", flush=True)

    def feed(self, ev: dict) -> None:
        """Count one MJAI event.  PXR consumes the same stream from obs.new_events()."""
        self.n_events += 1

    def act(self, obs, legal_actions):
        """PXR's move for one riichienv Observation, or None on any failure."""
        if self.player is None:
            self._error("act", RuntimeError("agent is closed"))
            return None
        pid = getattr(obs, "player_id", None)
        if pid is not None and int(pid) != self.seat:
            self._error("act", ValueError(f"observation seat {pid} != agent seat {self.seat}"))
            return None
        try:
            act = self.player.act(obs)
        except Exception as exc:  # noqa: BLE001
            self._error("act", exc)
            return None
        if act is None:
            self._error("act", RuntimeError("PxrPlayer returned None"))
            return None
        legal = {action_key(a) for a in legal_actions}
        if action_key(act) not in legal:
            self.n_unmatched += 1
            if self.n_unmatched <= 8:
                print(f"[pxr] seat={self.seat} illegal action {act} "
                      f"legal={[str(a.action_type) for a in legal_actions]}", flush=True)
            return None
        self.n_act += 1
        return act

    def end_game(self) -> None:
        """Drop the finished game's carried state (PXR keeps it by game index)."""
        if self.player is None:
            return
        try:
            self.player.end_game(0)
        except Exception as exc:  # noqa: BLE001
            self._error("end_game", exc)

    def close(self) -> None:
        if self.player is None:
            return
        try:
            self.player.end_game(0)
        except Exception:  # noqa: BLE001
            pass
        self.player = None
        gc.collect()


def _load_player(pxr, path: str, device):
    """Load one PxrPlayer; on an auto device failure retry on the CPU and say so."""
    try:
        return pxr.load(path, device=device)
    except Exception as exc:  # noqa: BLE001
        if device is None and _cuda_available():
            print(f"[pxr] CUDA load failed ({type(exc).__name__}: {exc}); retrying on cpu",
                  flush=True)
            return pxr.load(path, device="cpu")
        raise


def create_agent(seat: int, spec: dict) -> PxrAgent:
    """Build one PXR seat from an rh_table spec `{"kind": "p", "path": ...}`."""
    if not isinstance(spec, dict) or spec.get("kind") != "p":
        raise ValueError(f"ext_pxr: expected a kind 'p' spec, got {spec!r}")
    path = spec.get("path")
    if not path:
        raise ValueError(f"ext_pxr: spec has no weights path: {spec!r}")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"ext_pxr: PXR weights not found: {path}")
    pxr = import_pxr()
    device = os.environ.get("PXR_DEVICE") or None
    player = _load_player(pxr, path, device)
    ag = PxrAgent(seat, spec, player)
    d = ag.describe()
    print(f"[pxr] seat={seat} path={os.path.basename(path)} device={d.get('device')} "
          f"kernels={d.get('kernels')} dtype={d.get('dtype')} sample={d.get('sample')} "
          f"step={d.get('step')}", flush=True)
    return ag
