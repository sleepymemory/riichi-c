/* shanten.c —— 向听数计算。
 *
 * 原理：把每种花色的 9 张牌计数看成 5 进制数，直接查「该花色贡献的
 * 面子/搭子分解表」，再按桌数的组合方式做一次 min-plus 合并。三组数牌
 * 合完之后合并字牌，最后按 5+len_div3 取结果。
 *
 * 表的存储格式（Rust read_table 的去 gzip 版本）：
 *   每个条目 5 字节，每字节拆成两个 4-bit 数，低 4 位在前；
 *   5 字节 = 10 个 0..15 的数，前 5 个是「不做将」的分解，后 5 个是
 *   「做将」的分解。
 */
#include "shanten.h"

#include <stddef.h>

/* 由 Makefile 用 `ld -r -b binary` 生成，符号来自文件名。 */
extern const unsigned char _binary_shanten_suhai_raw_start[];
extern const unsigned char _binary_shanten_suhai_raw_end[];
extern const unsigned char _binary_shanten_jihai_raw_start[];
extern const unsigned char _binary_shanten_jihai_raw_end[];

static inline unsigned tab_at(const unsigned char *base, unsigned count,
                              unsigned index, unsigned j)
{
    if (index >= count) {
        return 0; /* Rust 的 .get(..).unwrap_or_default() */
    }
    unsigned char byte = base[(size_t)index * 5u + j / 2u];
    return (j & 1u) ? (unsigned)(byte >> 4) : (unsigned)(byte & 0x0Fu);
}

int rp_shanten_tables_ok(void)
{
    size_t suhai = (size_t)(_binary_shanten_suhai_raw_end -
                            _binary_shanten_suhai_raw_start);
    size_t jihai = (size_t)(_binary_shanten_jihai_raw_end -
                            _binary_shanten_jihai_raw_start);
    return suhai == (size_t)RP_SHANTEN_SUHAI_COUNT * 5u &&
           jihai == (size_t)RP_SHANTEN_JIHAI_COUNT * 5u;
}

/* 把 9 个计数打包成 5 进制（第一张是最高位），与 Rust sum_tiles 相同。 */
static unsigned sum_tiles(const uint8_t *tiles, size_t n)
{
    unsigned acc = 0;
    for (size_t i = 0; i < n; i++) {
        acc = acc * 5u + (unsigned)tiles[i];
    }
    return acc;
}

/* 合并一组数牌。lhs 是已累积的 10 个值；index 是该花色的查表下标。 */
static void add_suhai(unsigned lhs[10], unsigned index, unsigned m)
{
    int j;
    int k;
    for (j = (int)m + 5; j >= 5; j--) {
        unsigned sht = lhs[j] + tab_at(_binary_shanten_suhai_raw_start,
                                       RP_SHANTEN_SUHAI_COUNT, index, 0);
        unsigned alt = lhs[0] + tab_at(_binary_shanten_suhai_raw_start,
                                       RP_SHANTEN_SUHAI_COUNT, index, (unsigned)j);
        if (alt < sht) {
            sht = alt;
        }
        for (k = 5; k < j; k++) {
            unsigned a = lhs[k] + tab_at(_binary_shanten_suhai_raw_start,
                                         RP_SHANTEN_SUHAI_COUNT, index,
                                         (unsigned)(j - k));
            unsigned b = lhs[j - k] + tab_at(_binary_shanten_suhai_raw_start,
                                             RP_SHANTEN_SUHAI_COUNT, index,
                                             (unsigned)k);
            if (a < sht) {
                sht = a;
            }
            if (b < sht) {
                sht = b;
            }
        }
        lhs[j] = sht;
    }
    for (j = (int)m; j >= 0; j--) {
        unsigned sht = lhs[j] + tab_at(_binary_shanten_suhai_raw_start,
                                       RP_SHANTEN_SUHAI_COUNT, index, 0);
        for (k = 0; k < j; k++) {
            unsigned a = lhs[k] + tab_at(_binary_shanten_suhai_raw_start,
                                         RP_SHANTEN_SUHAI_COUNT, index,
                                         (unsigned)(j - k));
            if (a < sht) {
                sht = a;
            }
        }
        lhs[j] = sht;
    }
}

static void add_jihai(unsigned lhs[10], unsigned index, unsigned m)
{
    unsigned j = m + 5;
    unsigned sht = lhs[j] + tab_at(_binary_shanten_jihai_raw_start,
                                   RP_SHANTEN_JIHAI_COUNT, index, 0);
    unsigned alt = lhs[0] + tab_at(_binary_shanten_jihai_raw_start,
                                   RP_SHANTEN_JIHAI_COUNT, index, j);
    if (alt < sht) {
        sht = alt;
    }
    for (unsigned k = 5; k < j; k++) {
        unsigned a = lhs[k] + tab_at(_binary_shanten_jihai_raw_start,
                                     RP_SHANTEN_JIHAI_COUNT, index, j - k);
        unsigned b = lhs[j - k] + tab_at(_binary_shanten_jihai_raw_start,
                                         RP_SHANTEN_JIHAI_COUNT, index, k);
        if (a < sht) {
            sht = a;
        }
        if (b < sht) {
            sht = b;
        }
    }
    lhs[j] = sht;
}

int8_t rp_shanten_calc_normal(const uint8_t tiles[34], uint8_t len_div3)
{
    unsigned m = len_div3;
    unsigned lhs[10] = {0};
    const unsigned char *st = _binary_shanten_suhai_raw_start;

    unsigned idx = sum_tiles(tiles, 9);
    for (int j = 0; j < 10; j++) {
        lhs[j] = tab_at(st, RP_SHANTEN_SUHAI_COUNT, idx, (unsigned)j);
    }
    add_suhai(lhs, sum_tiles(tiles + 9, 9), m);
    add_suhai(lhs, sum_tiles(tiles + 18, 9), m);
    add_jihai(lhs, sum_tiles(tiles + 27, 7), m);

    return (int8_t)((int)lhs[5 + m] - 1);
}

int8_t rp_shanten_calc_chitoi(const uint8_t tiles[34])
{
    unsigned pairs = 0;
    unsigned kinds = 0;
    for (int i = 0; i < 34; i++) {
        if (tiles[i] > 0) {
            kinds++;
            if (tiles[i] >= 2) {
                pairs++;
            }
        }
    }
    unsigned redunct = (kinds < 7) ? (7u - kinds) : 0u;
    return (int8_t)((int)(7u - pairs + redunct) - 1);
}

int8_t rp_shanten_calc_kokushi(const uint8_t tiles[34])
{
    static const uint8_t yaochuu[13] = {
        0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33
    };
    unsigned pairs = 0;
    unsigned kinds = 0;
    for (int i = 0; i < 13; i++) {
        uint8_t c = tiles[yaochuu[i]];
        if (c > 0) {
            kinds++;
            if (c >= 2) {
                pairs++;
            }
        }
    }
    unsigned redunct = (pairs > 0) ? 1u : 0u;
    return (int8_t)((int)(14u - kinds - redunct) - 1);
}

int8_t rp_shanten_calc_all(const uint8_t tiles[34], uint8_t len_div3)
{
    int8_t shanten = rp_shanten_calc_normal(tiles, len_div3);
    if (shanten <= 0 || len_div3 < 4) {
        return shanten;
    }
    int8_t chitoi = rp_shanten_calc_chitoi(tiles);
    if (chitoi < shanten) {
        shanten = chitoi;
    }
    if (shanten > 0) {
        int8_t kokushi = rp_shanten_calc_kokushi(tiles);
        if (kokushi < shanten) {
            shanten = kokushi;
        }
    }
    return shanten;
}
