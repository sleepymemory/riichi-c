#!/usr/bin/env python3
"""hongdp/LLM_Mahjong 外部适配器（骨架）——权重不可得，暂不可用于 rh_table。

结论（2027-01-02 复查）：本适配器目前只有规格骨架，create_agent() 会抛出
HongdpUnavailableError。原因：
  1. 权重不可得：GitHub hongdp/LLM_Mahjong（commit 55835d4）不含任何 checkpoint
     （experiments/ 被 gitignore，仓库内 0 个 *.pt/*.pth/*.ckpt/*.safetensors）；
     权重只在作者私有 GCS 桶 gs://llm-mahjong-experiments。2027-01-02 08:10 UTC
     复查：docs 中给出的 bc49 / exp124 公开 URL 匿名访问均 HTTP 403
     （AccessDenied: Anonymous caller does not have storage.objects.get access），
     bucket 列表 API 401；GitHub Releases 为空；Hugging Face 无相关模型。
     现役冠军 exp136_B2@288M（2,004,591 参数，convformer_m_v3r_m83_b21）的 24MB
     checkpoint 只在作者本地 /data/LLM_Mahjong/experiments/exp136_B2/games_288000000.pt
     （文档写明“待传 GCS”）；历史最强 bc49（2,004,239 参数，convformer_m_v3r_m46，
     8.05MB）也不在 git。公开 URL 常量见 PUBLIC_CHECKPOINT_URLS。
  2. 许可未澄清：仓库没有 LICENSE/COPYING 文件 → 默认“保留所有权利”。不得复制其
     代码、不得再分发权重，只能做研究性接入；取得作者明确授权（含权重使用范围）
     之前不发布任何产物。

接入规格（rh_table 外部适配器契约）:
  * 入口：create_agent(seat, spec) -> HongdpAgent
    spec = {"kind": "g", "path": "<checkpoint .pt>", "label": "g:<name>"}
    （rh_table.py --agents g:/path/to/ckpt.pt[:...]；checkpoint 自描述 arch 与
    encoder_variant，可决定 46 头或 83 头，不需要手写架构名）。
  * 事件：ag.feed(event) 接收与 OurAgent.feed 相同的 MJAI dict（整局事件流，
    以 start_game 开始；每局 end_game 后 rh_table 调用 ag.end_game()）。
  * 动作：ag.act(obs, legal_actions) -> riichienv Action | None
    （rh_table 仅在 ag 有 act 且没有 decide 时走 act）。
  * 可选：ag.end_game() 每局重置状态；ag.close() 释放子进程/连接。

输入/输出:
  * 观测：v3r 编码 56 平面 × 34 张 + 29 标量（N_PLANES_V3R=56, N_SCALARS_V3=29；
    src/agents/dnn/encoder.py）；含赤宝牌平面与完整公开记录，自席视角。29 标量含
    点数、立直、牌山、手牌数、副露数、场风、自风、巡目、最后打牌者、立直巡、
    舍牌计数、总舍牌等（对应我们 MH/Mortal 的 56 平面输入无直接复用，需独立实现
    编码器，或走 HTTP 桥）。
  * 动作空间：
    - mortal46（bc49 / exp124）：与我们 riichienv 的 Mortal46 槽一致（34 打牌 +
      3 赤五 + 立直/吃×3/碰/杠/和/流局/pass），可直接映射。立直/杠是 46 槽内的
      一步声明，后续舍牌/加杠由下一次决策处理。
    - mortal83（exp136_B2，convformer_m_v3r_m83_b21）：前 46 槽同 mortal46，
      46..82 是独立“立直舍牌”二步子空间（46..79 普通牌，80..82 赤五）。接入时
      需把 83 头选出的立直舍牌拆成 46 契约的两次决策（先动作 37 立直，下一
      决策打该牌），或直接使用其 mjai_bridge 已解析的二步反应。
  * 桥（可选实现路径）：子进程 `scripts/serve_mjai_bot.py --ckpt <path> --temperature 0`
    监听 127.0.0.1:8765（无鉴权、localhost）：
      GET  /health, GET /state
      POST /start       {"seat": 0..3}
      POST /react       {"msg": <mjai event>} -> {"reaction": <mjai event>|null}
      POST /react_batch {"msgs": [<mjai events>]}（只有最后一条需要动作）
    内部由 src/agents/dnn/mjai_bridge.py 的 ShadowTable 驱动 PyMahjongTable；
    推理约 4.6ms/决策（CPU，torch+numpy+mahjong）。注意 ShadowTable 缺口：单半局
    引擎、无连庄/本场/半庄顺位压力，honba 不进入观测，西场在场风标量里被编码成
    南（s[12]=s[13]=1），不支持三麻；用我们的西场/连庄/3p 日志评测会有偏差。
    另外 HTTP 桥返回 reaction 事件，需转成 riichienv 动作，并且不接收我们的
    legal mask（可能给出不合法/越权动作，需要 adapter 侧校验并回退）。

接入计划（权重 + 许可一旦可用，约 1–2 天）:
  D1: (a) 取得作者授权/权重，按 docs/champion_model.md 核对 md5（exp124
      c7d993be883ae0b8b4f11508d385c3fb；bc49/exp136_B2 见该文档）；
      (b) 在 /tmp 建隔离环境（torch+numpy+mahjong），先把 serve_mjai_bot.py 当
      黑盒，用 MJAI 事件验证它能给出动作（不要复制其代码到本仓库——无 LICENSE）；
      (c) 编码对齐：按 56×34+29 规格独立实现特征（或直接走 HTTP 桥，避免自写
      编码器），并在同一组 MJAI 事件上验证返回值一致；(d) 46/83 映射：46 头直用；
      83 头把 slot>=46 的立直舍牌拆成两步；(e) 冒烟：1 局 4 人 rh_table
      （g:bc49.pt 与 3 个锚点），核对 legal mask、无非法动作、立直/和牌统计。
  D2: (f) 跑完整 rh_table 评测（≥50–100 局，与 Mortal46 基线比较顺位/打点），
      记录西场/连庄编码偏差的 caveat；(g) 代码审查：不把其源码拷进主分支，独立
      重写或只经 HTTP 桥接线；(h) 把本报告与 docstring 更新为“已取得 + 授权范围”。

许可提示：本仓库在 LLM_Mahjong 的 LICENSE 澄清前后都不得复制其代码/权重；仅
研究性接入。禁止把权重/派生模型/代码用于发布或再分发，也禁止在雀魂等在线平台
实时对局使用（平台 ToS + 本项目离线评测目的）。权重取证与细节见
build/research/ext_hongdp_feasibility.md。
"""
from __future__ import annotations

import os
from pathlib import Path

KIND = "g"
REPO_URL = "https://github.com/hongdp/LLM_Mahjong"
UPSTREAM_COMMIT = "55835d4f58ef042d5e1eb7b832f0a4bc027203b7"
WEIGHTS_CHECKED_UTC = "2027-01-02T08:10:44Z"
DEFAULT_REPO = Path(os.environ.get("LLM_MAHJONG_ROOT", "/tmp/io_repos/LLM_Mahjong"))
# 两个公开 URL 在 WEIGHTS_CHECKED_UTC 匿名 GET 均返回 HTTP 403（私有 GCS 桶）。
PUBLIC_CHECKPOINT_URLS = (
    "https://storage.googleapis.com/llm-mahjong-experiments/checkpoints/"
    "human_lineage/bc_convformer_m_v3r_m46_best.pt",
    "https://storage.googleapis.com/llm-mahjong-experiments/checkpoints/"
    "pure_lineage/exp124_convformer_m_v3r_m46_games_256000000.pt",
)
# bc49 fp32 8.05MB / exp124 24.2MB；低于 1 MiB 不可能是有效 checkpoint。
MIN_CHECKPOINT_BYTES = 1 << 20


class HongdpUnavailableError(RuntimeError):
    """权重不可得 / 许可未澄清：hongdp 适配器不可用（骨架）。"""


def parse_hongdp_spec(spec) -> dict:
    """校验并规范化 rh_table 的 hongdp spec（kind='g'）。

    返回 {"kind": "g", "path": str, "label": str, "repo": str}。
    不访问网络/文件系统（仅路径字符串处理）。
    """
    if not isinstance(spec, dict):
        raise ValueError(f"hongdp spec 必须是 dict，收到 {type(spec).__name__}")
    if spec.get("kind") != KIND:
        raise ValueError(f"hongdp 适配器只接受 kind='g' 的 spec，收到 {spec.get('kind')!r}")
    raw = spec.get("path")
    if raw is None or raw == "":
        raise ValueError("hongdp spec 缺少 path（checkpoint 路径）")
    if not isinstance(raw, (str, os.PathLike)):
        raise ValueError(f"hongdp spec.path 必须是路径字符串，收到 {type(raw).__name__}")
    path = str(raw)
    label = spec.get("label") or f"g:{os.path.basename(path)}"
    repo = spec.get("repo") or os.environ.get("LLM_MAHJONG_ROOT") or str(DEFAULT_REPO)
    return {"kind": KIND, "path": path, "label": str(label), "repo": str(repo)}


def _weights_unavailable_message(sp: dict, detail: str = "") -> str:
    return (
        "hongdp/LLM_Mahjong 权重不可得，适配器不可用（当前为骨架）。"
        f"{detail}"
        f"已核实（{WEIGHTS_CHECKED_UTC}）：{REPO_URL}@{UPSTREAM_COMMIT[:7]} 无 checkpoint"
        "（权重不入 git），文档给出的 GCS 公开 URL 匿名访问 HTTP 403（私有桶"
        " llm-mahjong-experiments），GitHub Releases 为空，Hugging Face 无相关模型；"
        "且仓库无 LICENSE（默认保留所有权利，不得复制代码或再分发权重）。"
        "若已取得 checkpoint：用 spec {'kind':'g','path':'<checkpoint.pt>'}（命令行"
        " g:<checkpoint.pt>）明确传入，并先取得作者授权；接入计划见"
        " build/research/ext_hongdp_feasibility.md。"
    )


def create_agent(seat: int, spec):
    """按 rh_table 契约创建 hongdp 代理——骨架阶段恒不可用。

    - 权重文件缺失/过小 → HongdpUnavailableError（含取证与许可说明）；
    - 权重文件看似有效 → NotImplementedError（说明仍需作者授权与 D1 接入步骤）。
    """
    if not isinstance(seat, int) or isinstance(seat, bool) or seat not in (0, 1, 2, 3):
        raise ValueError(f"seat 必须是 0..3 的 int，收到 {seat!r}")
    sp = parse_hongdp_spec(spec)
    path = Path(sp["path"])
    if not path.exists():
        raise HongdpUnavailableError(
            _weights_unavailable_message(sp, f"spec {sp['label']} 的 checkpoint 不存在：{path}。")
        )
    if not path.is_file():
        raise HongdpUnavailableError(f"checkpoint 不是普通文件：{path}")
    size = path.stat().st_size
    if size < MIN_CHECKPOINT_BYTES:
        raise HongdpUnavailableError(
            _weights_unavailable_message(
                sp, f"checkpoint 可疑：{path} 只有 {size} 字节（< {MIN_CHECKPOINT_BYTES} B）。"
            )
        )
    raise NotImplementedError(
        f"hongdp 适配器仍是骨架：checkpoint {path} 存在（{size} 字节），但尚未实现"
        " v3r 56×34+29 编码 / 46 与 83 槽映射 / serve_mjai 桥。请先取得作者授权，"
        "并按 build/research/ext_hongdp_feasibility.md 的 D1 步骤接入。"
    )
