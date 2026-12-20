"""Training-consistent model input: libriichi incremental PlayerState.

训练（train/data.py）用 Mortal 的 libriichi.state.PlayerState 生成 obs/mask；
实时与复盘此前走 C 引擎的 bridge.encode_state，二者的特征实现并不等价。
这里把 libriichi 的增量回放封装成公共入口，供 advice / student_engine / live
共用，避免继续维护两套 observation。

libriichi 的 .so 来自 Mortal 的 Rust 构建（target/release/libriichi.so）。
优先使用已可导入的模块；否则按 MORTAL_SRC、$HOME/repo/Mortal/Mortal 查找。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Iterable

import numpy as np


class LibriichiUnavailable(RuntimeError):
    """找不到或无法导入 libriichi。"""


def _candidate_dirs() -> list[Path]:
    out: list[Path] = []
    env = os.environ.get("MORTAL_SRC")
    if env:
        out.append(Path(env) / "target" / "release")
        out.append(Path(env))
    out.extend([
        Path.home() / "repo" / "Mortal" / "Mortal" / "target" / "release",
        Path("/home/process/repo/Mortal/Mortal/target/release"),
    ])
    return out


def load_libriichi():
    """导入 libriichi；找不到时抛出带路径说明的异常。"""
    try:
        import libriichi  # type: ignore

        return libriichi
    except Exception:
        pass
    errors: list[str] = []
    for d in _candidate_dirs():
        so = d / "libriichi.so"
        if not d.is_dir() or not so.is_file():
            continue
        if str(d) not in sys.path:
            sys.path.insert(0, str(d))
        try:
            import libriichi  # type: ignore

            return libriichi
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{so}: {type(exc).__name__}: {exc}")
    detail = "; ".join(errors) if errors else "not found under MORTAL_SRC / ~/repo/Mortal/Mortal"
    raise LibriichiUnavailable(
        "无法导入 libriichi（训练态观察编码）；设置 MORTAL_SRC 指向 Mortal 仓库后重试: "
        + detail
    )


class ModelState:
    """维护一个座位的 libriichi PlayerState，并输出与训练一致的 (obs, mask)。"""

    def __init__(self, me: int = 0, version: int = 4):
        libriichi = load_libriichi()
        self.me = int(me)
        self.version = int(version)
        self.ps = libriichi.state.PlayerState(self.me)
        self.n_events = 0

    def update(self, event: dict[str, Any]) -> Any:
        """喂入一条 mjai 事件，返回该事件后的 ActionCandidate。"""
        self.ps.update(json.dumps(event, ensure_ascii=False, separators=(",", ":")))
        self.n_events += 1
        return self.ps.last_cans

    def encode(self, kan_select: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """返回 (obs[1012,34] float32, mask[46] bool)。

        ``kan_select=True`` 是 libriichi 的杠牌选择观察（at_kan_select）；
        它与普通决策共享模型，mask 的 0..33 是可选杠牌。
        """
        obs, mask = self.ps.encode_obs(self.version, bool(kan_select))
        return np.asarray(obs, dtype=np.float32), np.asarray(mask, dtype=bool)

    @property
    def cans(self):
        return self.ps.last_cans

    @property
    def riichi_accepted(self) -> bool:
        return bool(self.ps.self_riichi_accepted)

    @property
    def riichi_declared(self) -> bool:
        return bool(self.ps.self_riichi_declared)

    def close(self) -> None:
        # PlayerState 本身没有 close；保留方法便于调用方统一清理。
        pass


def replay(events: Iterable[dict[str, Any]], me: int, version: int = 4) -> ModelState:
    """用一个事件序列重放到当前状态。"""
    st = ModelState(me, version)
    for ev in events:
        st.update(ev)
    return st
