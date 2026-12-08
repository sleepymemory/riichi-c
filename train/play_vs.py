"""用上游 libriichi.arena 做 1v3：学生 ONNX vs 教师 pth。

教师的推理走 torch（CUDA），学生走 onnxruntime（CPU），arena 的状态机用
Rust 侧（和 Mortal 官方评测同一套规则/日志）。

用法（在 projects/game/mortal-c 下）：
  python3 -m train.play_vs --student build/models/student_v3.onnx \
      --teacher build/models/mortal_v3.pth --version 3 --games 100 \
      --log-dir build/vs_logs
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from train.data import OBS_H  # noqa: E402  (顺便把 target/release 加进 sys.path)

MORTAL_SRC = os.environ.get("MORTAL_SRC", "")

if not MORTAL_SRC or not os.path.isdir(os.path.join(MORTAL_SRC, "libriichi")):
    raise SystemExit(
        "MORTAL_SRC is not set to a Mortal checkout; "
        "export MORTAL_SRC=/path/to/Mortal (see README)"
    )
sys.path.insert(0, MORTAL_SRC)

from libriichi.arena import OneVsThree  # noqa: E402
from mortal.engine import MortalEngine  # noqa: E402
from mortal.model import Brain, DQN  # noqa: E402


class OnnxEngine:
    """和 MortalEngine 同接口，但用 ONNX Runtime 推理（CPU）。"""

    def __init__(self, path: str, version: int, name: str):
        import onnxruntime as ort

        self.engine_type = "mortal"
        self.name = name
        self.version = version
        self.is_oracle = False
        self.enable_quick_eval = False
        self.enable_rule_based_agari_guard = True
        self.sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        inputs = self.sess.get_inputs()
        self._in = inputs[0].name
        self._mask_in = inputs[1].name if len(inputs) > 1 else None
        self._out = self.sess.get_outputs()[0].name

    def react_batch(self, obs, masks, invisible_obs):
        x = np.stack(obs, axis=0).astype(np.float32)
        m = np.stack(masks, axis=0).astype(bool)
        feeds = {self._in: x}
        if self._mask_in is not None:
            feeds[self._mask_in] = m
        q = self.sess.run([self._out], feeds)[0]
        qm = np.where(m, q, -np.inf)
        actions = qm.argmax(-1)
        return actions.tolist(), qm.tolist(), m.tolist(), [True] * len(x)


class EnsembleOnnxEngine:
    """多个 ONNX 模型的概率集成：各模型在合法动作上做 softmax，再平均。

    概率平均对 q 的绝对尺度不敏感，适合把不同来源的 Mortal 权重混在一起。
    """

    def __init__(self, paths, version: int, name: str):
        import onnxruntime as ort

        self.engine_type = "mortal"
        self.name = name
        self.version = version
        self.is_oracle = False
        self.enable_quick_eval = False
        self.enable_rule_based_agari_guard = True
        self.sess = [ort.InferenceSession(p, providers=["CPUExecutionProvider"]) for p in paths]
        self._in = [s.get_inputs()[0].name for s in self.sess]
        self._mask_in = [s.get_inputs()[1].name if len(s.get_inputs()) > 1 else None
                         for s in self.sess]
        self._out = [s.get_outputs()[0].name for s in self.sess]

    def react_batch(self, obs, masks, invisible_obs):
        x = np.stack(obs, axis=0).astype(np.float32)
        m = np.stack(masks, axis=0).astype(bool)
        prob = np.zeros((len(x), 46), dtype=np.float64)
        for i, s in enumerate(self.sess):
            feeds = {self._in[i]: x}
            if self._mask_in[i] is not None:
                feeds[self._mask_in[i]] = m
            q = s.run([self._out[i]], feeds)[0]
            qm = np.where(m, q, -np.inf)
            qm = qm - qm.max(-1, keepdims=True)
            p = np.exp(qm)
            p /= np.maximum(p.sum(-1, keepdims=True), 1e-30)
            prob += p
        prob /= len(self.sess)
        actions = prob.argmax(-1)
        return actions.tolist(), prob.tolist(), m.tolist(), [True] * len(x)


def load_teacher_engine(path: str, version: int, device: str):
    sd = torch.load(path, map_location="cpu", weights_only=False)
    cfg = sd["config"]
    # 检查点自带版本号（env 的 obs 维度由它决定）；允许学生与教师版本不同
    version = cfg.get("control", {}).get("version", version)
    brain = Brain(conv_channels=cfg["resnet"]["conv_channels"],
                  num_blocks=cfg["resnet"]["num_blocks"], version=version)
    dqn = DQN(version=version)
    brain.load_state_dict(sd["mortal"])
    dqn.load_state_dict(sd["current_dqn"])
    return MortalEngine(
        brain, dqn, is_oracle=False, version=version,
        device=torch.device(device), enable_rule_based_agari_guard=True,
        name="teacher", enable_quick_eval=False,
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", default="")
    ap.add_argument("--ensemble", default="", help="逗号分隔的 ONNX 列表，做概率平均集成")
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--version", type=int, default=3)
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--log-dir", default="build/vs_logs")
    ap.add_argument("--seed", type=int, default=10000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--student-first", action="store_true", help="学生当 challenger（默认是）")
    a = ap.parse_args()
    if not a.student and not a.ensemble:
        ap.error("需要 --student 或 --ensemble")

    os.makedirs(a.log_dir, exist_ok=True)
    if a.ensemble:
        paths = [p.strip() for p in a.ensemble.split(",") if p.strip()]
        student = EnsembleOnnxEngine(paths, a.version, "student")
        student_id = a.ensemble
    else:
        student = OnnxEngine(a.student, a.version, "student")
        student_id = a.student
    teacher = load_teacher_engine(a.teacher, a.version, a.device)

    seeds = a.games // 4
    env = OneVsThree(disable_progress_bar=False, log_dir=a.log_dir)
    rankings = env.py_vs_py(
        challenger=student,
        champion=teacher,
        seed_start=(a.seed, 0),
        seed_count=seeds,
    )
    r = np.array(rankings)
    total = r.sum()
    avg_rank = r @ np.arange(1, 5) / total
    avg_pt = r @ np.array([90, 45, 0, -135]) / total
    import json as _json
    with open(os.path.join(a.log_dir, "result.json"), "w") as f:
        _json.dump({"rankings": list(map(int, rankings)),
                    "avg_rank": float(avg_rank), "avg_pt": float(avg_pt),
                    "games": a.games, "student": student_id, "teacher": a.teacher}, f, indent=2)
    print(f"challenger=student rankings={list(map(int, rankings))} avg_rank={avg_rank:.3f} avg_pt={avg_pt:.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
