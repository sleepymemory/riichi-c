/* agari.h —— 和牌分解与役种判定（libriichi/src/algo/agari.rs 的 C11 移植）。
 *
 * 算法来源：山岡忠夫 Java 版 → EndlessCheng 的 Go 版 → Mortal 的 Rust 版。
 * 分解表 agari.bin.gz 由 scripts/prep_tables.py 解压并按 key 排序成定长数组，
 * 构建时用 ld -b binary 嵌入（不依赖 zlib）。
 *
 * 语义与 Rust 版严格一致：
 *   - `rp_agari_has_yaku` 只回答「有没有役」（对应 has_yaku，可提前返回）；
 *   - `rp_agari_search` 返回点数最高的拆解（先比 han，再比 fu）；
 *   - `rp_agari_with_bonus` 额外加立直/自摸/宝牌等 han 数（对应 agari()）。
 */
#ifndef RP_AGARI_H
#define RP_AGARI_H

#include <stdint.h>

/* 34 张计数手牌，必须包含和牌张（3n+2 张）。 */
typedef struct {
    const uint8_t *tehai;
    int is_menzen;              /* chis/pons/minkans 全空 */
    const uint8_t *chis;   int n_chis;
    const uint8_t *pons;   int n_pons;
    const uint8_t *minkans; int n_minkans;
    const uint8_t *ankans; int n_ankans;
    uint8_t bakaze;             /* 场风，牌 id 27..30 */
    uint8_t jikaze;             /* 自风，牌 id 27..30 */
    uint8_t winning_tile;       /* 和牌张（已 deaka） */
    int is_ron;                 /* 只影响符与暗刻/暗杠类役 */
} rp_agari_calc;

typedef struct {
    int is_yakuman;             /* 1=役满，0=普通 */
    uint8_t fu;                 /* han>=5 或役满时为 0（与 Rust 一致） */
    uint8_t han;
    uint8_t yakuman;            /* 役满倍数 */
} rp_agari;

/* 只看有没有役（荣和/自摸能否成立）。 */
int rp_agari_has_yaku(const rp_agari_calc *c);

/* 返回最高得点的拆解；无役返回 0（out 不写）。 */
int rp_agari_search(const rp_agari_calc *c, rp_agari *out);

/* 额外 han（立直/自摸/一发/海底/岭上/枪杠/宝牌）叠加。
 * 无役且 additional_hans+doras == 0 时返回 0。 */
int rp_agari_with_bonus(const rp_agari_calc *c, int additional_hans, int doras,
                        rp_agari *out);

/* 立直后暗杠是否合法（Tenhou 规则；strict 额外比较分解数）。 */
int rp_agari_check_ankan_after_riichi(const uint8_t tehai[34], uint8_t len_div3,
                                      uint8_t tile, int strict);

/* 表自检。 */
int rp_agari_tables_ok(void);

#endif /* RP_AGARI_H */
