/* tile.c —— 牌编号与 mjai 字符串之间的转换。
 *
 * 编号沿用 libriichi/src/tile.rs：
 *   0..8   1m..9m
 *   9..17  1p..9p
 *   18..26 1s..9s
 *   27..33 E S W N P F C
 *   34..36 5mr 5pr 5sr（赤五）
 *   37     ?（未知）
 *
 * 赤五只影响「是否宝牌/是否门前清」等少数判断，所有手牌计数一律用
 * deaka() 之后的 0..33。
 */
#include "internal.h"

static const char *const TILE_NAMES[38] = {
    "1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m",
    "1p", "2p", "3p", "4p", "5p", "6p", "7p", "8p", "9p",
    "1s", "2s", "3s", "4s", "5s", "6s", "7s", "8s", "9s",
    "E",  "S",  "W",  "N",  "P",  "F",  "C",
    "5mr", "5pr", "5sr", "?",
};

rp_tile rp_tile_from_str(const char *s)
{
    if (s == NULL) {
        return RP_TILE_UNKNOWN;
    }
    /* 线性扫 38 个名字，比 hash 简单；事件解析里调用量不大。 */
    for (int i = 0; i < 38; i++) {
        const char *p = TILE_NAMES[i];
        const char *q = s;
        while (*p != '\0' && *p == *q) {
            p++;
            q++;
        }
        if (*p == '\0' && *q == '\0') {
            return (rp_tile)i;
        }
    }
    return RP_TILE_UNKNOWN;
}

const char *rp_tile_to_str(rp_tile t)
{
    return (t < 38) ? TILE_NAMES[t] : "?";
}

uint8_t rp_tile_deaka(uint8_t t)
{
    switch (t) {
    case RP_TILE_AKA_M: return 4;  /* 5m */
    case RP_TILE_AKA_P: return 13; /* 5p */
    case RP_TILE_AKA_S: return 22; /* 5s */
    default: return t;
    }
}

int rp_tile_is_aka(uint8_t t)
{
    return t == RP_TILE_AKA_M || t == RP_TILE_AKA_P || t == RP_TILE_AKA_S;
}

int rp_tile_is_jihai(uint8_t t)
{
    return t >= 27 && t <= 33;
}

int rp_tile_is_yaokyuu(uint8_t t)
{
    /* 1/9 的数牌 + 全部字牌。赤五不是幺九。 */
    if (t >= 27 && t <= 33) {
        return 1;
    }
    if (t < 27) {
        uint8_t num = (uint8_t)(t % 9);
        return num == 0 || num == 8;
    }
    return 0;
}

uint8_t rp_tile_next(uint8_t t)
{
    if (t >= RP_TILE_UNKNOWN) {
        return t;
    }
    uint8_t d = rp_tile_deaka(t);
    uint8_t kind = (uint8_t)(d / 9);
    uint8_t num = (uint8_t)(d % 9);
    if (kind < 3) {
        return (uint8_t)(kind * 9 + (num + 1) % 9); /* 9m -> 1m */
    }
    if (num < 4) {
        return (uint8_t)(27 + (num + 1) % 4); /* E S W N 循环 */
    }
    return (uint8_t)(31 + (num - 4 + 1) % 3); /* P F C 循环 */
}

uint8_t rp_tile_prev(uint8_t t)
{
    if (t >= RP_TILE_UNKNOWN) {
        return t;
    }
    uint8_t d = rp_tile_deaka(t);
    uint8_t kind = (uint8_t)(d / 9);
    uint8_t num = (uint8_t)(d % 9);
    if (kind < 3) {
        return (uint8_t)(kind * 9 + (num + 8) % 9);
    }
    if (num < 4) {
        return (uint8_t)(27 + (num + 3) % 4);
    }
    return (uint8_t)(31 + (num - 4 + 2) % 3);
}
