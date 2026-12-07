/* agari.c —— 和牌分解 / 役种 / 符（libriichi/src/algo/agari.rs 的 C11 移植）。
 *
 * 移植要求：结果必须与 Rust 版**逐位一致**（同一手牌、同一和牌张、同一规则）。
 * 因此这里几乎逐行照抄 Rust 的分支顺序；不要「顺手优化」，顺序会影响
 * fu/han 相同但拆解不同时的比较结果。
 *
 * 表：data/agari.raw 由 scripts/prep_tables.py 生成
 *     [u32 count][count × { u32 key, u8 n, u8 pad[3], u32 div[4] }]
 *     按 key 升序，二分查找。
 */
#include "agari.h"
#include "shanten.h"

#include <string.h>

extern const unsigned char _binary_agari_raw_start[];
extern const unsigned char _binary_agari_raw_end[];

#define AGARI_ENTRY_SIZE 24u
#define AGARI_MAX_DIVS 4

/* ------------------------------------------------------------------ */
/* 表访问                                                              */
/* ------------------------------------------------------------------ */

typedef struct {
    uint8_t pair_idx;
    uint8_t kotsu[4];
    uint8_t n_kotsu;
    uint8_t shuntsu[4];
    uint8_t n_shuntsu;
    uint8_t has_chitoi;
    uint8_t has_chuuren;
    uint8_t has_ittsuu;
    uint8_t has_ryanpeikou;
    uint8_t has_ipeikou;
} rp_div;

static uint32_t rd_u32(const unsigned char *p)
{
    uint32_t v;
    memcpy(&v, p, sizeof v);
    return v;
}

static uint32_t table_count(void)
{
    size_t bytes = (size_t)(_binary_agari_raw_end - _binary_agari_raw_start);
    uint32_t count;

    if (bytes < 4) {
        return 0;
    }
    count = rd_u32(_binary_agari_raw_start);
    if (bytes != 4 + (size_t)count * AGARI_ENTRY_SIZE) {
        return 0;
    }
    return count;
}

/* 取 key 对应的所有拆解，返回条数（0 表示表里没有这个 key）。 */
static int table_lookup(uint32_t key, rp_div out[AGARI_MAX_DIVS])
{
    uint32_t lo = 0;
    uint32_t hi = table_count();
    const unsigned char *base = _binary_agari_raw_start + 4;

    while (lo < hi) {
        uint32_t mid = lo + (hi - lo) / 2;
        const unsigned char *e = base + (size_t)mid * AGARI_ENTRY_SIZE;
        uint32_t k = rd_u32(e);

        if (k == key) {
            uint32_t n = e[4];
            uint32_t i;

            if (n > AGARI_MAX_DIVS) {
                return 0;
            }
            for (i = 0; i < n; i++) {
                uint32_t v = rd_u32(e + 8 + i * 4);
                rp_div *d = &out[i];

                memset(d, 0, sizeof *d);
                d->pair_idx = (uint8_t)((v >> 6) & 0xF);
                d->n_kotsu = (uint8_t)(v & 0x7);
                d->n_shuntsu = (uint8_t)((v >> 3) & 0x7);
                for (uint32_t j = 0; j < d->n_kotsu; j++) {
                    d->kotsu[j] = (uint8_t)((v >> (10 + j * 4)) & 0xF);
                }
                for (uint32_t j = 0; j < d->n_shuntsu; j++) {
                    d->shuntsu[j] = (uint8_t)(
                        (v >> (10 + (d->n_kotsu + j) * 4)) & 0xF);
                }
                d->has_chitoi = (uint8_t)((v >> 26) & 1);
                d->has_chuuren = (uint8_t)((v >> 27) & 1);
                d->has_ittsuu = (uint8_t)((v >> 28) & 1);
                d->has_ryanpeikou = (uint8_t)((v >> 29) & 1);
                d->has_ipeikou = (uint8_t)((v >> 30) & 1);
            }
            return (int)n;
        }
        if (k < key) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return 0;
}

/* ------------------------------------------------------------------ */
/* 手牌 -> tile14 + 压缩 key（逐位照抄 Rust get_tile14_and_key）        */
/* ------------------------------------------------------------------ */

static void tile14_and_key(const uint8_t tiles[34], uint8_t tile14[14],
                           uint32_t *out_key)
{
    uint32_t key = 0;
    int bit_idx = -1;
    int have_prev = 0;
    int ti = 0;

    for (int kind = 0; kind < 3; kind++) {
        for (int num = 0; num < 9; num++) {
            uint8_t c = tiles[kind * 9 + num];

            if (c > 0) {
                have_prev = 1;
                tile14[ti++] = (uint8_t)(kind * 9 + num);
                bit_idx += 1;
                if (c == 2) {
                    key |= 0x3u << bit_idx;
                    bit_idx += 2;
                } else if (c == 3) {
                    key |= 0xFu << bit_idx;
                    bit_idx += 4;
                } else if (c == 4) {
                    key |= 0x3Fu << bit_idx;
                    bit_idx += 6;
                }
            } else if (have_prev) {
                have_prev = 0;
                key |= 1u << bit_idx;
                bit_idx += 1;
            }
        }
        if (have_prev) {
            have_prev = 0;
            key |= 1u << bit_idx;
            bit_idx += 1;
        }
    }

    for (int t = 27; t < 34; t++) {
        uint8_t c = tiles[t];

        if (c == 0) {
            continue;
        }
        tile14[ti++] = (uint8_t)t;
        bit_idx += 1;
        if (c == 2) {
            key |= 0x3u << bit_idx;
            bit_idx += 2;
        } else if (c == 3) {
            key |= 0xFu << bit_idx;
            bit_idx += 4;
        } else if (c == 4) {
            key |= 0x3Fu << bit_idx;
            bit_idx += 6;
        }
        key |= 1u << bit_idx;
        bit_idx += 1;
    }

    *out_key = key;
}

/* ------------------------------------------------------------------ */
/* DivWorker                                                           */
/* ------------------------------------------------------------------ */

typedef struct {
    const rp_agari_calc *sup;
    const uint8_t *tile14;
    rp_div div;
    uint8_t pair_tile;
    uint8_t menzen_kotsu[4];
    int n_mk;
    uint8_t menzen_shuntsu[4];
    int n_ms;
    int win_minkou;
} worker;

static int is_yaokyuu(uint8_t t)
{
    return t >= 27 || (t % 9) == 0 || (t % 9) == 8;
}

static int is_jihai(uint8_t t)
{
    return t >= 27;
}

static int is_dragon(uint8_t t)
{
    return t >= 31 && t <= 33;
}

static int is_wind(uint8_t t)
{
    return t >= 27 && t <= 30;
}

/* 荣和牌是否被迫组成明刻（只在「暗刻里含和牌张」且没有顺子能覆盖它时）。 */
static int winning_tile_makes_minkou(const worker *w)
{
    const rp_agari_calc *s = w->sup;

    if (!s->is_ron) {
        return 0;
    }
    int found = 0;
    for (int i = 0; i < w->n_mk; i++) {
        if (w->menzen_kotsu[i] == s->winning_tile) {
            found = 1;
        }
    }
    if (!found) {
        return 0;
    }
    if (s->winning_tile >= 27) {
        return 1;
    }
    int kind = s->winning_tile / 9;
    int num = s->winning_tile % 9;
    int low_num = num > 2 ? num - 2 : 0;
    int high_num = num < 6 ? num : 6;
    for (int t = kind * 9 + low_num; t <= kind * 9 + high_num; t++) {
        for (int i = 0; i < w->n_ms; i++) {
            if (w->menzen_shuntsu[i] == (uint8_t)t) {
                return 0;
            }
        }
    }
    return 1;
}

static void worker_init(worker *w, const rp_agari_calc *calc,
                        const uint8_t tile14[14], const rp_div *div)
{
    memset(w, 0, sizeof *w);
    w->sup = calc;
    w->tile14 = tile14;
    w->div = *div;
    w->pair_tile = tile14[div->pair_idx];
    for (int i = 0; i < div->n_kotsu; i++) {
        w->menzen_kotsu[i] = tile14[div->kotsu[i]];
    }
    w->n_mk = div->n_kotsu;
    for (int i = 0; i < div->n_shuntsu; i++) {
        w->menzen_shuntsu[i] = tile14[div->shuntsu[i]];
    }
    w->n_ms = div->n_shuntsu;
    w->win_minkou = winning_tile_makes_minkou(w);
}

static uint8_t calc_fu(const worker *w, int has_pinfu)
{
    const rp_agari_calc *s = w->sup;

    if (w->div.has_chitoi) {
        return 25;
    }

    int fu = 20;

    for (int i = 0; i < w->n_mk; i++) {
        uint8_t t = w->menzen_kotsu[i];
        int minkou = w->win_minkou && t == s->winning_tile;

        if (!minkou && is_yaokyuu(t)) {
            fu += 8;
        } else if (!minkou && !is_yaokyuu(t)) {
            fu += 4;
        } else if (minkou && is_yaokyuu(t)) {
            fu += 4;
        } else {
            fu += 2;
        }
    }
    for (int i = 0; i < s->n_pons; i++) {
        fu += is_yaokyuu(s->pons[i]) ? 4 : 2;
    }
    for (int i = 0; i < s->n_ankans; i++) {
        fu += is_yaokyuu(s->ankans[i]) ? 32 : 16;
    }
    for (int i = 0; i < s->n_minkans; i++) {
        fu += is_yaokyuu(s->minkans[i]) ? 16 : 8;
    }

    if (is_dragon(w->pair_tile)) {
        fu += 2;
    } else {
        /* 连风牌算 4 符（Tenhou 规则） */
        if (w->pair_tile == s->bakaze) {
            fu += 2;
        }
        if (w->pair_tile == s->jikaze) {
            fu += 2;
        }
    }

    if (fu == 20) {
        if (!s->is_menzen) {
            return 30;
        }
        if (has_pinfu) {
            return (uint8_t)(s->is_ron ? 30 : 20);
        }
        return (uint8_t)(s->is_ron ? 40 : 30);
    }

    if (!s->is_ron) {
        fu += 2;
    } else if (s->is_menzen) {
        fu += 10;
    }

    if (!w->win_minkou) {
        if (w->pair_tile == s->winning_tile) {
            fu += 2; /* 单骑 */
        } else {
            int kanchan_penchan = 0;
            for (int i = 0; i < w->n_ms; i++) {
                uint8_t sh = w->menzen_shuntsu[i];

                if ((uint8_t)(sh + 1) == s->winning_tile
                    || (sh % 9 == 0 && (uint8_t)(sh + 2) == s->winning_tile)
                    || (sh % 9 == 6 && sh == s->winning_tile)) {
                    kanchan_penchan = 1;
                    break;
                }
            }
            if (kanchan_penchan) {
                fu += 2;
            }
        }
    }

    return (uint8_t)(((fu - 1) / 10 + 1) * 10);
}

/* 组装返回值；没役返回 0。 */
static int make_result(const worker *w, int han, int yakuman, int has_pinfu,
                       int early, rp_agari *out)
{
    if (yakuman > 0) {
        out->is_yakuman = 1;
        out->yakuman = (uint8_t)yakuman;
        out->fu = 0;
        out->han = 0;
        return 1;
    }
    if (han > 0) {
        out->is_yakuman = 0;
        out->yakuman = 0;
        out->han = (uint8_t)han;
        out->fu = (uint8_t)((early || han >= 5) ? 0 : calc_fu(w, has_pinfu));
        return 1;
    }
    return 0;
}

/* 遍历一个拆解的所有役。early=1 时命中第一个役立即返回（has_yaku 用）。 */
static int search_yakus(const worker *w, int early, rp_agari *out)
{
    const rp_agari_calc *s = w->sup;
    int han = 0;
    int yakuman = 0;

    int has_pinfu = w->n_ms == 4
        && !is_dragon(w->pair_tile)
        && w->pair_tile != s->bakaze
        && w->pair_tile != s->jikaze;

    if (has_pinfu) {
        int ok = 0;

        for (int i = 0; i < w->n_ms; i++) {
            uint8_t sh = w->menzen_shuntsu[i];
            int num = sh % 9 + 1;

            if ((num <= 6 && sh == s->winning_tile)
                || (num >= 2 && (uint8_t)(sh + 2) == s->winning_tile)) {
                ok = 1;
                break;
            }
        }
        has_pinfu = ok;
    }

#define EARLY() do { if (early) return make_result(w, han, yakuman, has_pinfu, 1, out); } while (0)

    if (has_pinfu) {
        han += 1; /* 平和 */
        EARLY();
    }
    if (w->div.has_chitoi) {
        han += 2; /* 七对子 */
        EARLY();
    }
    if (w->div.has_ryanpeikou) {
        han += 3; /* 二盃口 */
        EARLY();
    }
    if (w->div.has_chuuren) {
        yakuman += 1;
        EARLY();
    }

    int has_tanyao;
    if (w->div.has_chitoi) {
        has_tanyao = 1;
        for (int i = 0; i < 7; i++) {
            uint8_t t = w->tile14[i];
            int kind = t / 9;
            int num = t % 9;

            if (!(kind < 3 && num > 0 && num < 8)) {
                has_tanyao = 0;
                break;
            }
        }
    } else {
        has_tanyao = 1;
        for (int i = 0; i < w->n_ms; i++) {
            int num = w->menzen_shuntsu[i] % 9;

            if (!(num > 0 && num < 6)) {
                has_tanyao = 0;
            }
        }
        for (int i = 0; i < s->n_chis; i++) {
            int num = s->chis[i] % 9;

            if (!(num > 0 && num < 6)) {
                has_tanyao = 0;
            }
        }
        for (int i = 0; i < w->n_mk; i++) {
            uint8_t k = w->menzen_kotsu[i];
            int kind = k / 9;
            int num = k % 9;

            if (!(kind < 3 && num > 0 && num < 8)) {
                has_tanyao = 0;
            }
        }
        for (int i = 0; i < s->n_pons; i++) {
            uint8_t k = s->pons[i];
            int kind = k / 9;
            int num = k % 9;

            if (!(kind < 3 && num > 0 && num < 8)) {
                has_tanyao = 0;
            }
        }
        for (int i = 0; i < s->n_minkans; i++) {
            uint8_t k = s->minkans[i];
            int kind = k / 9;
            int num = k % 9;

            if (!(kind < 3 && num > 0 && num < 8)) {
                has_tanyao = 0;
            }
        }
        for (int i = 0; i < s->n_ankans; i++) {
            uint8_t k = s->ankans[i];
            int kind = k / 9;
            int num = k % 9;

            if (!(kind < 3 && num > 0 && num < 8)) {
                has_tanyao = 0;
            }
        }
        {
            uint8_t k = w->pair_tile;
            int kind = k / 9;
            int num = k % 9;

            if (!(kind < 3 && num > 0 && num < 8)) {
                has_tanyao = 0;
            }
        }
    }
    if (has_tanyao) {
        han += 1; /* 断幺九 */
        EARLY();
    }

    int has_toitoi = !w->div.has_chitoi && w->n_ms == 0 && s->n_chis == 0;
    if (has_toitoi) {
        han += 2; /* 对对和 */
        EARLY();
    }

    /* 一色：第一个非字牌的 kind，遇到不同 kind 立刻停。
     * 七对子从 7 对里取，其余从所有面子 + 雀头里取（与 Rust 一致）。 */
    int isou_kind = -1;
    int has_jihai_flag = 0;
    int is_chinitsu_or_honitsu = 1;
    {
        uint8_t seq[16];
        int n = 0;
        int ii;

        if (w->div.has_chitoi) {
            for (ii = 0; ii < 7; ii++) {
                seq[n++] = w->tile14[ii];
            }
        } else {
            for (ii = 0; ii < w->n_mk; ii++) seq[n++] = w->menzen_kotsu[ii];
            for (ii = 0; ii < s->n_pons; ii++) seq[n++] = s->pons[ii];
            for (ii = 0; ii < s->n_minkans; ii++) seq[n++] = s->minkans[ii];
            for (ii = 0; ii < s->n_ankans; ii++) seq[n++] = s->ankans[ii];
            for (ii = 0; ii < w->n_ms; ii++) seq[n++] = w->menzen_shuntsu[ii];
            for (ii = 0; ii < s->n_chis; ii++) seq[n++] = s->chis[ii];
            seq[n++] = w->pair_tile;
        }

        for (ii = 0; ii < n; ii++) {
            uint8_t m = seq[ii];
            int kind = m / 9;

            if (kind >= 3) {
                has_jihai_flag = 1;
                continue;
            }
            if (isou_kind >= 0 && isou_kind != kind) {
                is_chinitsu_or_honitsu = 0;
                break;
            }
            if (isou_kind < 0) {
                isou_kind = kind;
            }
        }
    }
    if (isou_kind < 0) {
        yakuman += 1;
    } else if (is_chinitsu_or_honitsu) {
        han += (has_jihai_flag ? 2 : 5) + (s->is_menzen ? 1 : 0); /* 混/清一色 */
        EARLY();
    }

    if (!w->div.has_chitoi) {
        /* 一盃口 */
        if (w->div.has_ipeikou) {
            han += 1;
            EARLY();
        } else if (s->n_ankans > 0 && s->is_menzen && w->n_ms >= 2) {
            uint8_t marks[3] = {0, 0, 0};
            int has_ipeikou = 0;

            for (int i = 0; i < w->n_ms; i++) {
                uint8_t t = w->menzen_shuntsu[i];
                int kind = t / 9;
                int num = t % 9;

                if ((marks[kind] >> num) & 1) {
                    has_ipeikou = 1;
                    break;
                }
                marks[kind] |= (uint8_t)(1u << num);
            }
            if (has_ipeikou) {
                han += 1;
                EARLY();
            }
        }

        /* 一气通贯 */
        if (s->is_menzen && w->div.has_ittsuu) {
            han += 2;
            EARLY();
        } else if (s->n_chis == 0 && w->div.has_ittsuu) {
            han += 1;
            EARLY();
        } else if (w->n_ms + s->n_chis >= 3) {
            int kinds[3] = {0, 0, 0};
            int has_ittsuu = 0;

            for (int i = 0; i < w->n_ms; i++) {
                uint8_t sh = w->menzen_shuntsu[i];
                int kind = sh / 9;
                int num = sh % 9;

                if (num == 0) kinds[kind] |= 1;
                else if (num == 3) kinds[kind] |= 2;
                else if (num == 6) kinds[kind] |= 4;
            }
            for (int i = 0; i < s->n_chis; i++) {
                uint8_t sh = s->chis[i];
                int kind = sh / 9;
                int num = sh % 9;

                if (num == 0) kinds[kind] |= 1;
                else if (num == 3) kinds[kind] |= 2;
                else if (num == 6) kinds[kind] |= 4;
            }
            for (int k = 0; k < 3; k++) {
                if (kinds[k] == 7) has_ittsuu = 1;
            }
            if (has_ittsuu) {
                han += 1;
                EARLY();
            }
        }

        /* 三色同顺 / 三色同刻 */
        {
            uint8_t s_counter[9] = {0};
            int sanshoku = 0;

            for (int i = 0; i < w->n_ms; i++) {
                uint8_t sh = w->menzen_shuntsu[i];
                s_counter[sh % 9] |= (uint8_t)(1u << (sh / 9));
            }
            for (int i = 0; i < s->n_chis; i++) {
                uint8_t sh = s->chis[i];
                s_counter[sh % 9] |= (uint8_t)(1u << (sh / 9));
            }
            for (int i = 0; i < 9; i++) {
                if (s_counter[i] == 7) sanshoku = 1;
            }
            if (sanshoku) {
                han += s->is_menzen ? 2 : 1; /* 三色同顺 */
                EARLY();
            } else {
                uint8_t k_counter[9] = {0};
                int doukou = 0;

                for (int i = 0; i < w->n_mk; i++) {
                    uint8_t k = w->menzen_kotsu[i];
                    if (k / 9 < 3) k_counter[k % 9] |= (uint8_t)(1u << (k / 9));
                }
                for (int i = 0; i < s->n_pons; i++) {
                    uint8_t k = s->pons[i];
                    if (k / 9 < 3) k_counter[k % 9] |= (uint8_t)(1u << (k / 9));
                }
                for (int i = 0; i < s->n_minkans; i++) {
                    uint8_t k = s->minkans[i];
                    if (k / 9 < 3) k_counter[k % 9] |= (uint8_t)(1u << (k / 9));
                }
                for (int i = 0; i < s->n_ankans; i++) {
                    uint8_t k = s->ankans[i];
                    if (k / 9 < 3) k_counter[k % 9] |= (uint8_t)(1u << (k / 9));
                }
                for (int i = 0; i < 9; i++) {
                    if (k_counter[i] == 7) doukou = 1;
                }
                if (doukou) {
                    han += 2; /* 三色同刻 */
                    EARLY();
                }
            }
        }

        int ankous = s->n_ankans + w->n_mk - (w->win_minkou ? 1 : 0);
        if (ankous == 4) {
            yakuman += 1;
            EARLY();
        } else if (ankous == 3) {
            han += 2; /* 三暗刻 */
            EARLY();
        }

        int kans = s->n_ankans + s->n_minkans;
        if (kans == 4) {
            yakuman += 1;
            EARLY();
        } else if (kans == 3) {
            han += 2; /* 三杠子 */
            EARLY();
        }

        /* 绿一色 */
        {
            int has_ryuisou = 1;

            for (int i = 0; i < w->n_mk; i++) {
                uint8_t k = w->menzen_kotsu[i];

                if (!(k == 19 || k == 20 || k == 21 || k == 23 || k == 25 || k == 32)) {
                    has_ryuisou = 0;
                }
            }
            for (int i = 0; i < s->n_pons; i++) {
                uint8_t k = s->pons[i];

                if (!(k == 19 || k == 20 || k == 21 || k == 23 || k == 25 || k == 32)) {
                    has_ryuisou = 0;
                }
            }
            for (int i = 0; i < s->n_minkans; i++) {
                uint8_t k = s->minkans[i];

                if (!(k == 19 || k == 20 || k == 21 || k == 23 || k == 25 || k == 32)) {
                    has_ryuisou = 0;
                }
            }
            for (int i = 0; i < s->n_ankans; i++) {
                uint8_t k = s->ankans[i];

                if (!(k == 19 || k == 20 || k == 21 || k == 23 || k == 25 || k == 32)) {
                    has_ryuisou = 0;
                }
            }
            {
                uint8_t p = w->pair_tile;

                if (!(p == 19 || p == 20 || p == 21 || p == 23 || p == 25 || p == 32)) {
                    has_ryuisou = 0;
                }
            }
            for (int i = 0; i < w->n_ms; i++) {
                if (w->menzen_shuntsu[i] != 19) has_ryuisou = 0;
            }
            for (int i = 0; i < s->n_chis; i++) {
                if (s->chis[i] != 19) has_ryuisou = 0;
            }
            if (has_ryuisou) {
                yakuman += 1;
                EARLY();
            }
        }

        if (!has_tanyao) {
            uint8_t jihai[7] = {0};

            for (int i = 0; i < w->n_mk; i++) {
                uint8_t k = w->menzen_kotsu[i];
                if (k >= 27) jihai[k - 27] = 1;
            }
            for (int i = 0; i < s->n_pons; i++) {
                uint8_t k = s->pons[i];
                if (k >= 27) jihai[k - 27] = 1;
            }
            for (int i = 0; i < s->n_minkans; i++) {
                uint8_t k = s->minkans[i];
                if (k >= 27) jihai[k - 27] = 1;
            }
            for (int i = 0; i < s->n_ankans; i++) {
                uint8_t k = s->ankans[i];
                if (k >= 27) jihai[k - 27] = 1;
            }

            if (jihai[s->bakaze - 27]) {
                han += 1; /* 场风 */
                EARLY();
            }
            if (jihai[s->jikaze - 27]) {
                han += 1; /* 自风 */
                EARLY();
            }

            int saneins = (jihai[4] ? 1 : 0) + (jihai[5] ? 1 : 0) + (jihai[6] ? 1 : 0);
            if (saneins > 0) {
                han += saneins; /* 三元牌 */
                EARLY();
                if (saneins == 3) {
                    yakuman += 1;
                    EARLY();
                } else if (saneins == 2 && is_dragon(w->pair_tile)) {
                    han += 2; /* 小三元 */
                    EARLY();
                }
            }

            int winds = jihai[0] + jihai[1] + jihai[2] + jihai[3];
            if (winds == 4) {
                yakuman += 1;
                EARLY();
            } else if (winds == 3 && is_wind(w->pair_tile)) {
                yakuman += 1;
                EARLY();
            }
        }
    }

    if (!has_tanyao) {
        int has_jihai2 = 0;
        int all_yaokyuu = 1;

        /* 七对子只看前 7 张 */
        int n_chk = w->div.has_chitoi ? 7 : 0;
        if (w->div.has_chitoi) {
            for (int i = 0; i < n_chk; i++) {
                uint8_t t = w->tile14[i];

                if (is_jihai(t)) {
                    has_jihai2 = 1;
                } else if (!is_yaokyuu(t)) {
                    all_yaokyuu = 0;
                }
            }
        } else {
            for (int i = 0; i < w->n_mk; i++) {
                uint8_t t = w->menzen_kotsu[i];

                if (is_jihai(t)) {
                    has_jihai2 = 1;
                } else if (!is_yaokyuu(t)) {
                    all_yaokyuu = 0;
                }
            }
            for (int i = 0; i < s->n_pons; i++) {
                uint8_t t = s->pons[i];

                if (is_jihai(t)) {
                    has_jihai2 = 1;
                } else if (!is_yaokyuu(t)) {
                    all_yaokyuu = 0;
                }
            }
            for (int i = 0; i < s->n_minkans; i++) {
                uint8_t t = s->minkans[i];

                if (is_jihai(t)) {
                    has_jihai2 = 1;
                } else if (!is_yaokyuu(t)) {
                    all_yaokyuu = 0;
                }
            }
            for (int i = 0; i < s->n_ankans; i++) {
                uint8_t t = s->ankans[i];

                if (is_jihai(t)) {
                    has_jihai2 = 1;
                } else if (!is_yaokyuu(t)) {
                    all_yaokyuu = 0;
                }
            }
            if (is_jihai(w->pair_tile)) {
                has_jihai2 = 1;
            } else if (!is_yaokyuu(w->pair_tile)) {
                all_yaokyuu = 0;
            }
        }

        if (all_yaokyuu) {
            if (w->div.has_chitoi || has_toitoi) {
                if (has_jihai2) {
                    han += 2; /* 混老头 */
                    EARLY();
                } else {
                    yakuman += 1;
                    EARLY();
                }
            } else {
                int junchan = 1;

                for (int i = 0; i < w->n_ms; i++) {
                    int num = w->menzen_shuntsu[i] % 9;

                    if (!(num == 0 || num == 6)) junchan = 0;
                }
                for (int i = 0; i < s->n_chis; i++) {
                    int num = s->chis[i] % 9;

                    if (!(num == 0 || num == 6)) junchan = 0;
                }
                if (junchan) {
                    han += (has_jihai2 ? 1 : 2) + (s->is_menzen ? 1 : 0);
                    EARLY(); /* 混全带幺九 / 纯全带幺九 */
                }
            }
        }
    }

    return make_result(w, han, yakuman, has_pinfu, 0, out);
#undef EARLY
}

/* ------------------------------------------------------------------ */
/* 对外：搜索                                                          */
/* ------------------------------------------------------------------ */

static int better(const rp_agari *a, const rp_agari *b)
{
    if (a->is_yakuman != b->is_yakuman) {
        return a->is_yakuman > b->is_yakuman;
    }
    if (a->is_yakuman) {
        return a->yakuman > b->yakuman;
    }
    if (a->han != b->han) {
        return a->han > b->han;
    }
    return a->fu > b->fu;
}

static int search_impl(const rp_agari_calc *c, int return_if_any, rp_agari *out)
{
    uint8_t tile14[14] = {0};
    uint32_t key;
    rp_div divs[AGARI_MAX_DIVS];
    int n_divs;
    int found = 0;
    rp_agari best;

    memset(&best, 0, sizeof best);

    if (c->is_menzen && rp_shanten_calc_kokushi(c->tehai) == -1) {
        if (return_if_any) {
            out->is_yakuman = 1;
            out->yakuman = 1;
            out->fu = 0;
            out->han = 0;
            return 1;
        }
        best.is_yakuman = 1;
        best.yakuman = 1;
        found = 1;
    }

    tile14_and_key(c->tehai, tile14, &key);
    n_divs = table_lookup(key, divs);
    if (n_divs == 0) {
        if (found) {
            *out = best;
            return 1;
        }
        return 0;
    }

    for (int i = 0; i < n_divs; i++) {
        worker w;
        rp_agari cur;

        worker_init(&w, c, tile14, &divs[i]);
        if (search_yakus(&w, return_if_any, &cur)) {
            if (return_if_any) {
                *out = cur;
                return 1;
            }
            if (!found || better(&cur, &best)) {
                best = cur;
                found = 1;
            }
        }
    }

    if (found) {
        *out = best;
    }
    return found;
}

int rp_agari_has_yaku(const rp_agari_calc *c)
{
    rp_agari tmp;

    return search_impl(c, 1, &tmp);
}

int rp_agari_search(const rp_agari_calc *c, rp_agari *out)
{
    return search_impl(c, 0, out);
}

int rp_agari_with_bonus(const rp_agari_calc *c, int additional_hans, int doras,
                        rp_agari *out)
{
    rp_agari agari;

    if (search_impl(c, 0, &agari)) {
        if (!agari.is_yakuman) {
            agari.han = (uint8_t)(agari.han + additional_hans + doras);
        }
        *out = agari;
        return 1;
    }
    if (additional_hans == 0) {
        return 0;
    }
    if (additional_hans + doras >= 5) {
        out->is_yakuman = 0;
        out->yakuman = 0;
        out->fu = 0;
        out->han = (uint8_t)(additional_hans + doras);
        return 1;
    }

    /* 无役但有立直/宝牌：符取所有拆解里的最大值（Rust 的 agari()） */
    {
        uint8_t tile14[14] = {0};
        uint32_t key;
        rp_div divs[AGARI_MAX_DIVS];
        int n_divs;
        int best_fu = -1;

        tile14_and_key(c->tehai, tile14, &key);
        n_divs = table_lookup(key, divs);
        for (int i = 0; i < n_divs; i++) {
            worker w;
            uint8_t fu;

            worker_init(&w, c, tile14, &divs[i]);
            fu = calc_fu(&w, 0);
            if ((int)fu > best_fu) {
                best_fu = (int)fu;
            }
        }
        if (best_fu < 0) {
            return 0;
        }
        out->is_yakuman = 0;
        out->yakuman = 0;
        out->fu = (uint8_t)best_fu;
        out->han = (uint8_t)(additional_hans + doras);
        return 1;
    }
}

int rp_agari_check_ankan_after_riichi(const uint8_t tehai[34], uint8_t len_div3,
                                      uint8_t tile, int strict)
{
    uint8_t before[34];
    uint8_t tmp[34];

    if (tehai[tile] != 4) {
        return 0;
    }
    if (tile >= 27) {
        return 1;
    }

    memcpy(before, tehai, sizeof before);
    before[tile] = (uint8_t)(before[tile] - 1); /* 暗杠前先当作已经摸到这张牌 */

    for (int wait = 0; wait < 34; wait++) {
        uint8_t tile14[14];
        uint32_t key;
        rp_div divs[AGARI_MAX_DIVS];
        int n_after;
        int n_before;

        if (before[wait] == 4) {
            continue;
        }
        memcpy(tmp, before, sizeof tmp);
        tmp[wait] = (uint8_t)(tmp[wait] + 1);
        if (rp_shanten_calc_all(tmp, len_div3) != -1) {
            continue;
        }

        if (wait == tile) {
            return 0;
        }

        /* 杠完之后仍然能用 wait 和牌 */
        memcpy(tmp, tehai, sizeof tmp);
        tmp[tile] = 0;
        tmp[wait] = (uint8_t)(tmp[wait] + 1);
        tile14_and_key(tmp, tile14, &key);
        n_after = table_lookup(key, divs);
        if (n_after == 0) {
            return 0;
        }

        if (strict) {
            memcpy(tmp, before, sizeof tmp);
            tmp[wait] = (uint8_t)(tmp[wait] + 1);
            tile14_and_key(tmp, tile14, &key);
            n_before = table_lookup(key, divs);
            if (n_before != n_after) {
                return 0;
            }
        }
    }
    return 1;
}

int rp_agari_tables_ok(void)
{
    return table_count() != 0;
}
