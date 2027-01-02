#!/usr/bin/env python3
"""Epsilon Prism v4.0 external adapter for ``tools/rh_table.py``.

The official Epsilon engine is Java 21 + DJL/PyTorch.  To keep the GPL-3.0
Epsilon code out of this repository, this adapter runs the release jar as a
separate JVM process and speaks a tiny line-delimited JSON protocol with
``tools/ext_epsilon_bridge/EpsilonBridge.java`` (compiled on demand against
the jar, cached under ``~/.cache/ext_epsilon``).

``ag.act(obs, legal_actions)`` maps Epsilon's chosen ``Action`` (value-argmax
over the engine's candidate transitions) back to an MJAI event and then to a
``riichienv`` action via ``riichienv_ours.make_rh_action``.

Setup (see ``tools/ext_epsilon_bridge/README.md`` for the full story):

* Java 21: ``EPSILON_JAVA`` or ``JAVA_HOME`` or ``java`` on PATH.
* ``EPSILON_JAR``: ``epsilon-prism-linux.jar`` (the v4.0 release jar with
  ``jnilib/linux-x86_64/cpu/libdjl_torch.so`` added; the stock release jar
  only ships the Windows JNI).
* Model: pass ``e:<checkpoint dir|zip>`` to rh_table / ``spec["path"]``.  A
  ``.zip`` is extracted once under ``~/.cache/ext_epsilon/weights``.  When no
  path is given, ``EPSILON_MODEL`` is used.

Environment knobs:
    EPSILON_JAR, EPSILON_JAVA, EPSILON_MODEL, EPSILON_CACHE_DIR,
    EPSILON_BRIDGE_CP (optional extra classpath entry instead of compiling),
    EPSILON_LD_PRELOAD / EPSILON_LIBSTDCXX, EPSILON_LIBSTDCXX_SEARCH,
    EPSILON_STATS=1 (print per-seat decision timing on close),
    EPSILON_KEEP_LOG=1 (keep the bridge stderr log).
"""
from __future__ import annotations

import atexit
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

_HONORS = ("E", "S", "W", "N", "P", "F", "C")
_SUITS = "mps"


def _cache_root() -> Path:
    return Path(os.environ.get("EPSILON_CACHE_DIR", "~/.cache/ext_epsilon")).expanduser()


def _tile_to_mjai(kind: int, red: bool = False) -> str:
    """Epsilon tile kind (0..33) -> MJAI notation (e.g. 5m / 5mr / P)."""
    if kind < 0 or kind >= 34:
        raise ValueError(f"bad tile kind: {kind}")
    if kind < 27:
        text = f"{kind % 9 + 1}{_SUITS[kind // 9]}"
        return text + "r" if red and kind % 9 == 4 else text
    return _HONORS[kind - 27]


def _find_java() -> str:
    cand = os.environ.get("EPSILON_JAVA")
    if cand:
        return cand
    home = os.environ.get("JAVA_HOME")
    if home:
        p = Path(home) / "bin" / "java"
        if p.exists():
            return str(p)
    found = shutil.which("java")
    if found:
        return found
    raise RuntimeError(
        "Epsilon adapter needs Java 21: set EPSILON_JAVA or JAVA_HOME "
        "(see tools/ext_epsilon_bridge/README.md)"
    )


def _find_javac(java: str) -> str | None:
    cand = os.environ.get("EPSILON_JAVAC")
    if cand:
        return cand
    sibling = Path(java).with_name("javac")
    if sibling.exists():
        return str(sibling)
    home = os.environ.get("JAVA_HOME")
    if home:
        p = Path(home) / "bin" / "javac"
        if p.exists():
            return str(p)
    return shutil.which("javac")


def _find_jar() -> str:
    cand = os.environ.get("EPSILON_JAR")
    if cand:
        if not Path(cand).is_file():
            raise RuntimeError(f"EPSILON_JAR does not exist: {cand}")
        return cand
    for p in (
        HERE.parent / "build" / "ext_epsilon" / "epsilon-prism-linux.jar",
        HERE / "ext_epsilon_bridge" / "epsilon-prism-linux.jar",
    ):
        if p.is_file():
            return str(p)
    raise RuntimeError(
        "Epsilon jar not found. Download the v4.0 release jar and add the Linux "
        "DJL JNI (see tools/ext_epsilon_bridge/README.md), then set EPSILON_JAR "
        "or place it at build/ext_epsilon/epsilon-prism-linux.jar"
    )


def _resolve_model_dir(path: str) -> str:
    """Resolve a checkpoint directory or extract a weights zip into the cache."""
    raw = path or os.environ.get("EPSILON_MODEL", "")
    if not raw:
        raise RuntimeError("Epsilon model path is empty; pass e:<dir|zip> or set EPSILON_MODEL")
    p = Path(raw).expanduser()
    if p.is_dir():
        cand = p.resolve()
    elif p.is_file() and p.suffix.lower() == ".zip":
        st = p.stat()
        tag = hashlib.sha1(f"{p.resolve()}:{st.st_size}:{st.st_mtime_ns}".encode()).hexdigest()[:12]
        cand = _cache_root() / "weights" / f"{p.stem}-{tag}"
        marker = cand / ".extracted"
        if not marker.exists():
            cand.parent.mkdir(parents=True, exist_ok=True)
            tmp = cand.with_name(cand.name + ".tmp")
            shutil.rmtree(tmp, ignore_errors=True)
            tmp.mkdir(parents=True)
            with zipfile.ZipFile(p) as zf:
                for info in zf.infolist():
                    # Reject absolute / parent-relative members.
                    name = Path(info.filename)
                    if name.is_absolute() or ".." in name.parts:
                        raise RuntimeError(f"unsafe zip member: {info.filename}")
                zf.extractall(tmp)
            tmp.rename(cand)
            marker.write_text("ok\n")
        cand = cand.resolve()
    else:
        raise RuntimeError(f"Epsilon model path not found: {raw}")

    if (cand / "policy.json").is_file():
        return str(cand)
    # A single wrapper directory (zip layout) -> descend into it.
    subdirs = [d for d in cand.iterdir() if d.is_dir() and not d.name.startswith(".")]
    if len(subdirs) == 1 and any(subdirs[0].glob("**/policy.json")):
        inner = subdirs[0]
        if (inner / "policy.json").is_file():
            return str(inner)
        hits = sorted(inner.glob("**/policy.json"))
        if hits:
            return str(hits[0].parent)
    # A run directory (m0/policy.json, m1/policy.json, ...): let Epsilon pick latest.
    if any(cand.glob("*/policy.json")):
        return str(cand)
    raise RuntimeError(f"no policy.json under Epsilon model dir: {cand}")


def _bridge_classes(jar: str) -> str:
    env = os.environ.get("EPSILON_BRIDGE_CP")
    if env:
        return env
    src = HERE / "ext_epsilon_bridge" / "EpsilonBridge.java"
    if not src.is_file():
        raise RuntimeError(f"Epsilon bridge source not found: {src}")
    digest = hashlib.sha256(src.read_bytes()).hexdigest()[:16]
    out = _cache_root() / f"bridge-{digest}"
    if (out / "EpsilonBridge.class").is_file():
        return str(out)
    javac = _find_javac(_find_java())
    if not javac:
        raise RuntimeError(
            "Epsilon bridge is not compiled and no javac is available; install a JDK 21 "
            "or set EPSILON_BRIDGE_CP to a directory/jar containing EpsilonBridge.class"
        )
    out.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [javac, "-cp", jar, "-d", str(out), str(src)],
        capture_output=True, text=True, timeout=180,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"failed to compile EpsilonBridge.java:\n{proc.stderr[-2000:]}")
    return str(out)


def _candidate_libstdcxx() -> str | None:
    """Find a libstdc++ new enough for a conda-gcc-built libdjl_torch.so."""
    dirs: list[Path] = []
    if os.environ.get("CONDA_PREFIX"):
        dirs.append(Path(os.environ["CONDA_PREFIX"]) / "lib")
    for extra in os.environ.get("EPSILON_LIBSTDCXX_SEARCH", "").split(os.pathsep):
        if extra:
            dirs.append(Path(extra))
    dirs += [Path.home() / "miniconda3" / "lib", Path.home() / "anaconda3" / "lib",
             Path("/opt/conda/lib")]
    for d in dirs:
        f = d / "libstdc++.so.6"
        try:
            data = f.read_bytes()
        except OSError:
            continue
        if b"GLIBCXX_3.4.29" in data:
            return str(f)
    return None


class _BridgeStartError(RuntimeError):
    pass


class _Hub:
    """One JVM process serving all seats of one model."""

    def __init__(self, model_dir: str, preload: str | None = None):
        jar = _find_jar()
        java = _find_java()
        classes = _bridge_classes(jar)
        cmd = [java, "-cp", f"{jar}{os.pathsep}{classes}", "EpsilonBridge",
               "--model", model_dir]
        env = os.environ.copy()
        env.setdefault("OMP_NUM_THREADS", "2")
        env.setdefault("DJL_CACHE_DIR", str(_cache_root() / "djl"))
        if preload:
            env["LD_PRELOAD"] = preload
        self.jar = jar
        self.model_dir = model_dir
        self.preload = preload
        self.lock = threading.Lock()
        self.agents: list = []
        self.log = tempfile.NamedTemporaryFile(
            prefix="epsbridge-", suffix=".log", delete=False)
        self.log_path = self.log.name
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=self.log.file, text=True, encoding="utf-8", bufsize=1, env=env)
        self.log.close()
        try:
            self.info = self.rpc({"cmd": "info"})
        except Exception as exc:
            tail = self._log_tail()
            self.kill()
            raise _BridgeStartError(
                f"Epsilon bridge failed to start: {exc}\n--- bridge log tail ---\n{tail}"
            ) from exc

    def _log_tail(self, n: int = 800) -> str:
        try:
            data = Path(self.log_path).read_text(errors="replace")
        except OSError:
            return ""
        return data[-n:]

    def rpc(self, obj: dict) -> dict:
        with self.lock:
            if self.proc.poll() is not None:
                raise RuntimeError(f"Epsilon bridge is not running (exit {self.proc.returncode})")
            try:
                self.proc.stdin.write(json.dumps(obj, ensure_ascii=False) + "\n")
                self.proc.stdin.flush()
                line = self.proc.stdout.readline()
            except (BrokenPipeError, OSError) as exc:
                raise RuntimeError(f"Epsilon bridge pipe error: {exc}") from exc
            if not line:
                raise RuntimeError(
                    f"Epsilon bridge closed its stdout (exit {self.proc.poll()})")
            resp = json.loads(line)
            if not resp.get("ok"):
                raise RuntimeError(f"Epsilon bridge error: {resp.get('error')}")
            return resp

    def kill(self) -> None:
        try:
            if self.proc.poll() is None:
                self.proc.kill()
            self.proc.wait(timeout=5)
        except Exception:
            pass
        if not os.environ.get("EPSILON_KEEP_LOG"):
            try:
                Path(self.log_path).unlink()
            except OSError:
                pass

    def close(self) -> None:
        try:
            if self.proc.poll() is None:
                self.rpc({"cmd": "close"})
                self.proc.wait(timeout=5)
        except Exception:
            self.kill()
            return
        if not os.environ.get("EPSILON_KEEP_LOG"):
            try:
                Path(self.log_path).unlink()
            except OSError:
                pass


_HUBS: dict[str, _Hub] = {}
_HUBS_LOCK = threading.Lock()


def _get_hub(model_dir: str) -> _Hub:
    key = model_dir
    with _HUBS_LOCK:
        hub = _HUBS.get(key)
        if hub is not None:
            return hub
        preload = os.environ.get("EPSILON_LD_PRELOAD") or os.environ.get("EPSILON_LIBSTDCXX") or None
        try:
            hub = _Hub(model_dir, preload=preload)
        except _BridgeStartError as exc:
            # A JNI built with conda's gcc may need a newer libstdc++ than the system
            # one.  Retry once with a candidate if we can find one.
            if preload is None and "GLIBCXX_" in str(exc):
                cand = _candidate_libstdcxx()
                if cand:
                    hub = _Hub(model_dir, preload=cand)
                else:
                    raise
            else:
                raise
        _HUBS[key] = hub
        return hub


@atexit.register
def _shutdown_hubs() -> None:
    for hub in list(_HUBS.values()):
        try:
            hub.close()
        except Exception:
            pass
    _HUBS.clear()


def _find_pass(legal_actions):
    for a in legal_actions:
        if str(getattr(a, "action_type", "")).upper().split(".")[-1] == "PASS":
            return a
    return None


class EpsilonAgent:
    """One seat of one Epsilon model; shares the JVM with other seats."""

    def __init__(self, hub: _Hub | None, seat: int, label: str = ""):
        self.hub = hub
        self.seat = int(seat)
        self.label = label
        self.last_discard: tuple[int, str] | None = None
        self.last_draw: str | None = None
        self._awaiting_reach_discard = False
        self.n_unmatched = 0
        self.n_decisions = 0
        self.total_decide_s = 0.0
        self.n_act = 0
        self._warned = 0
        if hub is not None:
            hub.agents.append(self)

    # -- events ---------------------------------------------------------
    def feed(self, event: dict) -> None:
        if not isinstance(event, dict):
            return
        t = event.get("type")
        if t == "start_game":
            self.last_discard = None
            self.last_draw = None
            self._awaiting_reach_discard = False
        elif t == "dahai":
            self.last_discard = (int(event.get("actor", -1)), str(event.get("pai", "")))
        elif t == "tsumo" and event.get("actor") == self.seat:
            self.last_draw = str(event.get("pai", ""))
        self.hub.rpc({"cmd": "event", "seat": self.seat, "ev": event})

    def end_game(self) -> None:
        # Every round is reset by the next start_kyoku event; nothing to flush.
        return None

    # -- action conversion ---------------------------------------------
    def _to_mjai(self, action: dict) -> dict | None:
        """Bridge action -> MJAI event understood by riichienv (None = PASS)."""
        ty = str(action.get("type", ""))
        faces = [str(x) for x in (action.get("faces") or [])]
        tile = action.get("tile", -1)
        if ty in ("DAHAI", "RIICHI_DAHAI"):
            if ty == "RIICHI_DAHAI" and not self._awaiting_reach_discard:
                # riichienv declares riichi first and asks for the discard in a
                # second decision; Epsilon chooses both at once.
                return {"type": "reach", "actor": self.seat}
            pai = faces[0] if faces else _tile_to_mjai(int(tile), bool(action.get("red")))
            return {"type": "dahai", "actor": self.seat, "pai": pai,
                    "tsumogiri": bool(action.get("tsumogiri"))}
        if ty in ("CHI", "PON", "DAIMINKAN"):
            if not self.last_discard or not faces:
                return None
            target, pai = self.last_discard
            return {"type": ty.lower(), "actor": self.seat, "target": target,
                    "pai": pai, "consumed": faces}
        if ty == "ANKAN":
            if len(faces) < 4:
                return None
            return {"type": "ankan", "actor": self.seat, "consumed": faces[:4]}
        if ty == "KAKAN":
            if not faces:
                return None
            return {"type": "kakan", "actor": self.seat, "pai": faces[0]}
        if ty == "TSUMO_AGARI":
            if not self.last_draw:
                return None
            return {"type": "hora", "actor": self.seat, "pai": self.last_draw,
                    "target": self.seat}
        if ty == "RON_AGARI":
            if not self.last_discard:
                return None
            target, pai = self.last_discard
            return {"type": "hora", "actor": self.seat, "pai": pai, "target": target}
        if ty == "NUKI":
            if not faces:
                return None
            return {"type": "nuki", "actor": self.seat, "pai": faces[0]}
        if ty == "KYUSHU_KYUHAI":
            return {"type": "ryukyoku", "actor": self.seat}
        if ty == "PASS":
            return None
        return None

    def _fallback(self, legal_actions):
        a = _find_pass(legal_actions)
        if a is not None:
            return a
        return legal_actions[0] if len(legal_actions) else None

    def _warn(self, msg: str) -> None:
        self._warned += 1
        if self._warned <= 8:
            print(f"[ext_epsilon] seat={self.seat} {msg}", file=sys.stderr, flush=True)

    def act(self, obs, legal_actions):
        from riichienv_ours import make_rh_action

        if legal_actions is None or len(legal_actions) == 0:
            return None
        action = None
        try:
            from bridge_metrics import mark  # pragma: no cover - optional instrumentation
            mark("decide_start", self.seat)
        except Exception:
            pass
        t0 = time.perf_counter()
        self.n_act += 1
        try:
            resp = self.hub.rpc({"cmd": "decide", "seat": self.seat})
        except Exception as exc:
            self._warn(f"bridge decide failed: {exc}; falling back")
            self._awaiting_reach_discard = False
            self.n_unmatched += 1
            return self._fallback(legal_actions)
        self.total_decide_s += time.perf_counter() - t0
        self.n_decisions += 1
        a = resp.get("action")
        if not a:
            self._warn("no Epsilon decision at this step; falling back")
            self._awaiting_reach_discard = False
            self.n_unmatched += 1
            return self._fallback(legal_actions)
        ty = str(a.get("type", ""))
        ev = self._to_mjai(a)
        try:
            if ty == "PASS":
                action = _find_pass(legal_actions)
            elif ev is not None:
                action = make_rh_action(obs, ev)
        except Exception as exc:
            self._warn(f"action conversion failed for {ty}: {exc}")
            action = None
        if action is None:
            self._warn(f"Epsilon {ty} could not be mapped to a legal riichienv action; falling back")
            self.n_unmatched += 1
            self._awaiting_reach_discard = False
            return self._fallback(legal_actions)

        # Track the two-phase reach handshake.
        if ty == "RIICHI_DAHAI" and not self._awaiting_reach_discard:
            self._awaiting_reach_discard = True
        elif ty in ("DAHAI", "RIICHI_DAHAI"):
            self._awaiting_reach_discard = False
        return action

    def stats(self) -> str:
        avg = (self.total_decide_s / self.n_decisions * 1000.0) if self.n_decisions else 0.0
        return (f"seat={self.seat} calls={self.n_act} decisions={self.n_decisions} "
                f"avg_rpc_ms={avg:.2f} fallbacks={self.n_unmatched}")

    def close(self) -> None:
        if os.environ.get("EPSILON_STATS"):
            print(f"[ext_epsilon] {self.stats()}", file=sys.stderr, flush=True)
        hub = self.hub
        if hub is None:
            return
        with _HUBS_LOCK:
            if self in hub.agents:
                hub.agents.remove(self)
            if not hub.agents:
                key = getattr(hub, "model_dir", None)
                if key is not None and _HUBS.get(key) is hub:
                    del _HUBS[key]
                hub.close()


def create_agent(seat: int, spec: dict) -> EpsilonAgent:
    """rh_table external-adapter hook: spec={"kind":"e","path":...,"label":"e:..."}."""
    path = str((spec or {}).get("path") or "")
    model_dir = _resolve_model_dir(path)
    hub = _get_hub(model_dir)
    label = str((spec or {}).get("label") or "")
    return EpsilonAgent(hub, seat, label=label)
