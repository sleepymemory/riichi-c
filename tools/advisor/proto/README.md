# tools/advisor/proto

本目录是雀魂协议解码的自包含副本，运行 `paipu_ws.py` / `fetch_paipu_edge.py` 不再依赖 `/tmp`。

- `protocol_pb2.py`：逐字节拷自 `ms_api` 0.11.252 的 `ms/protocol_pb2.py`（源文件 `protocol.proto`），
  未做修改。该文件只依赖 `google.protobuf` 运行时；本仓库使用的
  `/home/process/repo/Mortal/miniconda3/bin/python3`（protobuf 7.35.0）已实测可完整解码抓包
  （`ws_import.json`，1149 actions），**不需要**额外的 protobuf 7.35.1 与旧的 `/tmp/liqi_pb2.py`。
- 上游：<https://github.com/MahjongRepository/mahjong_soul_api>，`pyproject.toml` 版本 `0.11.252`，
  license MIT，作者 Nihisil。2026-12-20 从本机 `/tmp/ms_api` 复制。
- 更新方式：拿到新版 `ms_api` 源码后，覆盖 `ms/protocol_pb2.py` 到本目录，运行
  `python3 -m py_compile tools/advisor/proto/protocol_pb2.py`，再用
  `python3 tools/advisor/paipu_ws.py <frames.json> --out /tmp/test.json` 验证可解码；同时更新本文件版本号。
- 命名：模块名是 `protocol_pb2`，从 `tools.advisor.proto` 导入。**不要**在同一进程里再导入
  `liqi_pb2`（两者都是 `lq.*` 消息，descriptor pool 会冲突）；本仓库已统一用这一份。
