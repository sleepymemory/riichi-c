# golden 向量格式（MCGV v1）

所有整数/浮点均为 **little-endian**。C 侧直接 `fread` 定长记录即可，无需解析
JSON（`deals.json` 仅为人读/发牌校验用）。

## 1. `hashes.bin` —— 常规记录（每事件×每座位一条）

```
header:  "MCGV" u32 version=1  u32 obs_len=34408  u32 action_space=46
record:  u32 game
         u32 ev_idx            # 该局 mjai 日志里的行号（0 起，含 start_game）
         u8  seat              # 0..3
         u8  flags             # bit0: at_kan_select=true（杠选择视角）
         u8  cans[12]          # 见下 can_* 顺序
         u8  target_actor
         u8  mask[46]          # 1=合法动作
         u8  sha256_obs[32]    # sha256(obs bytes)，obs 为 f32[1012*34] 行主序
```

`cans[12]` 顺序（与 `ActionCandidate` 的 12 个 can_* 一致）：

```
0 can_discard   1 can_chi_low   2 can_chi_mid   3 can_chi_high
4 can_pon       5 can_daiminkan 6 can_kakan     7 can_ankan
8 can_riichi    9 can_tsumo_agari 10 can_ron_agari 11 can_ryukyoku
```

`target_actor` 紧跟其后**单独一个字节**（不塞进 cans 数组）。

## 2. `walls.bin` —— 每 kyoku 的完整牌山（init_from_seed 校验）

```
header:  "MCWA" u32 version=1  u32 count
record:  u64 nonce
         u64 key
         u8  kyoku          # 内部计数，0 起；E1=0..E4=3, S1=4..
         u8  honba
         u8  pad[2]
         u8  wall[136]      # 见下布局
```

`wall` 布局 = `Board::init_from_seed` 里 shuffle 后的整条序列：

```
[0..52)    haipai，4 家 × 13，座位 0 起
[52..56)   rinshan（岭上），**从尾部 pop**：第 1 张 = wall[55]
[56..61)   dora indicators，**从尾部 pop**：首张 = wall[60]，之后 59、58...
[61..66)   ura indicators
[66..136)  yama（自摸牌），**从尾部 pop**：第 1 张 = wall[135]
```

已用 `verify_walls.py` 对真实日志逐张核验（起手 / 每次自摸 / 岭上 / 每张宝牌）。

## 3. `obs_debug.bin` —— 前 N 条记录的完整 obs（用于定位差异）

```
header:  "MCDB" u32 version=1  u32 count
record:  u32 rec_index         # hashes.bin 里第几条记录（0 起）
         f32 obs[1012*34]
```

## 4. `index.txt` —— 人读索引

```
HASH game=0 ev=25 seat=1 flags=0 type=dahai cans=100000000000 target=0
GAME 0 nonce=0 key=0 log=0_0_a.json.gz
```

`type` 是该事件在 mjai 日志里的 type，`cans` 是 12 个 can_* 的 0/1 串。

## 5. `deals.json` —— 发牌校验素材

```json
[{"game":0, "log":"0_0_a.json.gz", "nonce":0, "key":0,
  "kyokus":[{"bakaze":"E","kyoku":1,"honba":0,"oya":0,
             "dora_marker":"3m",
             "tehais":[["8m","8p","C",...], ...4 组 13 张],
             "tsumos":[{"actor":0,"pai":"5p"}, ...],
             "doras":["..."]}]}]
```

用途：C 的 `init_from_seed(nonce,key,kyoku,honba)` 必须先复现出 4 家起手牌与
首张宝牌；随后每次自摸的牌必须与 `tsumos` 顺序一致（含杠后岭上），
`doras` 为后续翻出的宝牌指示牌顺序。

## 6. 校验语义

对一条记录，C 侧应：

1. 用同一份 mjai 事件重放到第 `ev_idx` 行；
2. `encode_obs(4, flags&1)` 得到 `obs`(f32 1012×34)、`mask`(46)；
3. `init_from_seed(nonce,key,kyoku,honba)` 产出的 136 张与 `walls.bin` 逐字节相等；
4. 断言 `sha256(obs bytes) == sha256_obs`、`mask` 逐字节相等、`cans` 12 字段相等。

浮点必须逐位相等：编码里存在 `f32` 运算（v4 的 sp 特征），编译时加
`-ffp-contract=off`，且不要用 x87（`-mfpmath=sse`）。
