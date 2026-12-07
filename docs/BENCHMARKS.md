# Benchmarks

测试机：Ryzen 7 7700X（8C/16T），`/usr/bin/cc` gcc 9.4，`-O2`，
`-ffp-contract=off -mfpmath=sse -fno-fast-math`。数字为 2026-12-07 实测。

## 状态机

384 局 / 98.5 MB 日志 / 98,479 个决策点（每事件喂 4 个座位），`tools/bench.c`：

| 模式 | 1 线程 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| 逐个 `rp_ps_update` | 1.31 | 2.60 | 4.82 | 7.72 | 10.51 M updates/s |
| `rp_ps_update_n`（一次解析、4 座位共享） | 3.42 | 6.34 | 12.29 | 18.46 | 26.92 M updates/s |

- 单线程 1.31 M updates/s（763 ns/update），JSON 解析约占 **69%**（528 ns/行），
  所以批量入口直接快 **2.6×**。
- **不要跨线程共享 ctx**：全局锁下 2/4/8 线程降到 0.94/0.65/0.50 M/s。
  正确用法是「每线程一个 ctx，线程内 `rp_ps_update_n` 喂 4 个座位」。

## 观测编码

`tools/obs_bench.c`，不含 SHA-256 / 读盘：

| 编码 | 单线程 | 8 线程 |
|---|---|---|
| v3 全部事件 | 3.9 µs（258,928 obs/s） | — |
| v3 仅决策点 | 11.3 µs | — |
| v4 全部事件 | 846 µs（1,182 obs/s） | 154.7 µs（6,462 obs/s） |
| v4 仅决策点 | 1,623.9 µs（616 obs/s） | 290.5 µs（3,442 obs/s） |

v4 的成本几乎都在 SP 表（约 1.6 ms/决策点/线程）。训练用 v4 时按
「每 worker 独占 ctx」配置；v3 的编码开销可以忽略。

## 自对弈（同口径对比）

都不写 gzip，同 script 策略、同 v1 观测、每决策编码一次：

| 策略 | 观测 | C games/s | C decisions/s | Rust games/s |
|---|---|---|---|---|
| script | v1 | **293.5** | 274,420 | 274.0 |
| tsumogiri | v1 | 509.1 | 526,899 | 612.1 |
| script | v3 | 245.4 | 229,430 | — |
| tsumogiri | v3 | 517.6 | 535,690 | — |

C 的 script 路径比 Rust 快约 **7%**。tsumogiri 行不完全同口径：C 仍计算 46 位掩码，
Rust 只读 `can_discard`。

## gzip 日志

`--gzip-level`（**selfplay 默认 1**）：

| 策略 | 观测 | 级别 | games/s | 单局日志 |
|---|---|---|---|---|
| script | v1 | 1 | **252.1** | 12.1 KB |
| script | v1 | 3 | 240.5 | 9.5 KB |
| script | v1 | 6 | 229.9 | 7.4 KB |
| script | v1 | 9 | 158.8 | 6.7 KB |
| script | v3 | 1 | 208.9 | — |
| onnx（合成） | v3 | 9 | 25.5 | — |
| onnx（合成） | v4 | 9 | 0.5 | — |

gzip 9 是单核最大开销；级别 1 只比不压缩慢 14%。100 万局约 12 GB（v1），
训练生成一律建议 level 1。

## 多进程扩展

| 进程 | 策略 | 局数 | 墙钟 | 聚合吞吐 | 相对单进程 |
|---|---|---|---|---|---|
| 1 | script v3 | 400 | 2.63 s | 152 games/s | 1.0× |
| 8 | script v3 | 400 | 0.399 s | 1,003 games/s（0.93 M 决策/s） | 6.6× |
| 16 | script v3 | 800 | 0.553 s | 1,447 games/s | 9.5× |
| 8 | onnx 合成 v3 | 80 | 0.495 s | 162 games/s | 6.3× |

部署建议：**每进程一个 `rp_ctx` + 一个 ORT session**，进程内 4 座位批量推理，
不要跨线程共享 ctx。

## 构建与依赖

- `make clean && make -j8`：0.38 s
- `ldd build/selfplay`：仅 libc / libm / libz / libdl / libpthread
- `nm build/librp.a`：无 pyo3 / Rust 符号
- C 源码：9,153 行（含头文件）
