/* sp.c —— 单机期望值计算器，见 sp.h。
 *
 * 与 Rust 版逐项对应：
 *   - State / InitState 在 state.rs；
 *   - Candidate 的字段与排序键在 candidate.rs；
 *   - build_*_prob_table / draw_* / discard_* / get_score 在 calc.rs。
 *
 * 上游 `single_player_tables()` 固定 calc_tegawari=false、calc_shanten_down=false，
 * 所以这里没有手变（tegawari）与向听落し分支——少了这两条路径，代码量大约
 * 只有 Rust 版的一半，且结果与上游一致。
 *
 * 缓存：Rust 用 AHashMap<State, Rc<Values>>，这里用开放寻址哈希表，
 * 键是 75 字节的 State、值是 3×17 个 f32。命中与否只影响速度，不影响结果。
 */
#include "sp.h"

#include "agari.h"
#include "internal.h"
#include "point.h"
#include "shanten.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* libriichi/src/algo/data/uradora_prob_table.txt，由 prep_tables.py 转成
 * 65 个 little-endian f32，用 ld -b binary 嵌入。 */
extern const unsigned char _binary_uradora_prob_raw_start[];
extern const unsigned char _binary_uradora_prob_raw_end[];

/* 打牌优先级：越靠中间越先打，字牌最后，赤五最先（0 未知牌垫底）。 */
static const uint8_t discard_priority[38] = {
    6, 5, 4, 3, 2, 3, 4, 5, 6, /* m */
    6, 5, 4, 3, 2, 3, 4, 5, 6, /* p */
    6, 5, 4, 3, 2, 3, 4, 5, 6, /* s */
    7, 7, 7, 7, 7, 7, 7,       /* z */
    1, 1, 1,                   /* aka */
    0                          /* unknown */
};

/* ---- 值 / 状态 ------------------------------------------------------ */

typedef struct {
    float tenpai[RP_SP_MAX_TSUMO];
    float win[RP_SP_MAX_TSUMO];
    float exp[RP_SP_MAX_TSUMO];
} sp_values;

/* 与 state.rs 的 State 完全一致（全 u8，75 字节，无填充）。 */
typedef struct {
    uint8_t tehai[34];
    uint8_t akas_in_hand[3];
    uint8_t tiles_in_wall[34];
    uint8_t akas_in_wall[3];
    uint8_t n_extra_tsumo;
} sp_state;

typedef struct {
    uint8_t tile;
    int8_t shanten_diff;
} sp_discard;

typedef struct {
    uint8_t tile;
    uint8_t count;
    int8_t shanten_diff;
} sp_draw;

typedef struct {
    uint8_t used;
    sp_state st;
    sp_values v;
} sp_cache_slot;

typedef struct {
    sp_cache_slot *slots;
    uint32_t cap;
    uint32_t len;
} sp_cache;

/* 单次计算的全部上下文；只分配一次，递归里传指针。 */
typedef struct {
    const rp_ps *ps;
    int max_tsumo;
    int tsumos_left;
    int is_oya;
    uint8_t prefer_riichi;
    uint8_t calc_double_riichi;
    uint8_t calc_haitei;
    uint8_t num_doras_in_fuuro;
    float tsumo_prob[4][RP_SP_MAX_TSUMO];
    float not_tsumo[RP_SP_MAX_TILES_LEFT + 1][RP_SP_MAX_TSUMO];
    sp_cache discard_cache[4]; /* 下标 = 向听数 0..3 */
    sp_cache draw_cache[4];
    int oom;
} sp_ctx;

/* ---- 哈希缓存 ------------------------------------------------------- */

static uint64_t hash_state(const sp_state *st)
{
    const uint8_t *p = (const uint8_t *)st;
    uint64_t h = 1469598103934665603ULL; /* FNV-1a offset basis */
    size_t i;

    for (i = 0; i < sizeof(*st); i++) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static int cache_lookup(sp_cache *c, const sp_state *st, sp_values *out)
{
    uint32_t mask, i;

    if (c->cap == 0) {
        return 0;
    }
    mask = c->cap - 1;
    i = (uint32_t)hash_state(st) & mask;
    for (;;) {
        sp_cache_slot *s = &c->slots[i];

        if (!s->used) {
            return 0;
        }
        if (memcmp(&s->st, st, sizeof(*st)) == 0) {
            *out = s->v;
            return 1;
        }
        i = (i + 1) & mask;
    }
}

static int cache_grow(sp_cache *c)
{
    uint32_t new_cap = c->cap ? c->cap * 2 : 64;
    sp_cache_slot *slots;
    uint32_t i;

    /* 上限 2^20 个状态（约 300MB/表）：超过就只算不缓存，结果不变。 */
    if (new_cap > (1u << 20)) {
        return 0;
    }
    slots = (sp_cache_slot *)calloc(new_cap, sizeof(*slots));
    if (slots == NULL) {
        return 0;
    }
    for (i = 0; i < c->cap; i++) {
        sp_cache_slot *old = &c->slots[i];
        uint32_t j;

        if (!old->used) {
            continue;
        }
        j = (uint32_t)hash_state(&old->st) & (new_cap - 1);
        while (slots[j].used) {
            j = (j + 1) & (new_cap - 1);
        }
        slots[j] = *old;
    }
    free(c->slots);
    c->slots = slots;
    c->cap = new_cap;
    return 1;
}

static void cache_insert(sp_cache *c, const sp_state *st, const sp_values *v)
{
    uint32_t mask, i;

    if ((c->len + 1) * 2 >= c->cap && !cache_grow(c)) {
        return; /* 缓存满/分配失败：放弃缓存，仍然正确 */
    }
    mask = c->cap - 1;
    i = (uint32_t)hash_state(st) & mask;
    while (c->slots[i].used) {
        if (memcmp(&c->slots[i].st, st, sizeof(*st)) == 0) {
            c->slots[i].v = *v;
            return;
        }
        i = (i + 1) & mask;
    }
    c->slots[i].used = 1;
    c->slots[i].st = *st;
    c->slots[i].v = *v;
    c->len++;
}

static void cache_destroy(sp_cache *c)
{
    free(c->slots);
    c->slots = NULL;
    c->cap = 0;
    c->len = 0;
}

/* ---- State 上的基本操作（state.rs） --------------------------------- */

static void st_discard(sp_state *st, uint8_t tile)
{
    uint8_t t = rp_tile_deaka(tile);

    st->tehai[t]--;
    if (tile == 34) {
        st->akas_in_hand[0] = 0;
    } else if (tile == 35) {
        st->akas_in_hand[1] = 0;
    } else if (tile == 36) {
        st->akas_in_hand[2] = 0;
    }
}

static void st_undo_discard(sp_state *st, uint8_t tile)
{
    uint8_t t = rp_tile_deaka(tile);

    st->tehai[t]++;
    if (tile == 34) {
        st->akas_in_hand[0] = 1;
    } else if (tile == 35) {
        st->akas_in_hand[1] = 1;
    } else if (tile == 36) {
        st->akas_in_hand[2] = 1;
    }
}

static void st_deal(sp_state *st, uint8_t tile)
{
    uint8_t t = rp_tile_deaka(tile);

    st->tiles_in_wall[t]--;
    if (tile == 34) {
        st->akas_in_wall[0] = 0;
    } else if (tile == 35) {
        st->akas_in_wall[1] = 0;
    } else if (tile == 36) {
        st->akas_in_wall[2] = 0;
    }
    st_undo_discard(st, tile);
}

static void st_undo_deal(sp_state *st, uint8_t tile)
{
    uint8_t t = rp_tile_deaka(tile);

    st_discard(st, tile);
    st->tiles_in_wall[t]++;
    if (tile == 34) {
        st->akas_in_wall[0] = 1;
    } else if (tile == 35) {
        st->akas_in_wall[1] = 1;
    } else if (tile == 36) {
        st->akas_in_wall[2] = 1;
    }
}

static uint8_t st_sum_left_tiles(const sp_state *st)
{
    uint8_t sum = 0;
    int i;

    for (i = 0; i < 34; i++) {
        sum = (uint8_t)(sum + st->tiles_in_wall[i]);
    }
    return sum;
}

static int st_discard_tiles(const sp_state *st, int8_t shanten,
                            uint8_t len_div3, sp_discard *out)
{
    uint8_t tehai[34];
    int n = 0;
    int tid;

    memcpy(tehai, st->tehai, sizeof(tehai));
    for (tid = 0; tid < 34; tid++) {
        uint8_t tile;
        int8_t after;

        if (tehai[tid] == 0) {
            continue;
        }
        tehai[tid]--;
        after = rp_shanten_calc_all(tehai, len_div3);
        tehai[tid]++;

        if (tid == 4 && st->akas_in_hand[0] && tehai[tid] == 1) {
            tile = 34;
        } else if (tid == 13 && st->akas_in_hand[1] && tehai[tid] == 1) {
            tile = 35;
        } else if (tid == 22 && st->akas_in_hand[2] && tehai[tid] == 1) {
            tile = 36;
        } else {
            tile = (uint8_t)tid;
        }
        out[n].tile = tile;
        out[n].shanten_diff = (int8_t)(after - shanten);
        n++;
    }
    return n;
}

static int st_draw_tiles(const sp_state *st, int8_t shanten,
                         uint8_t len_div3, sp_draw *out)
{
    uint8_t tehai[34];
    int n = 0;
    int tid;

    memcpy(tehai, st->tehai, sizeof(tehai));
    for (tid = 0; tid < 34; tid++) {
        uint8_t count = st->tiles_in_wall[tid];
        int8_t after;
        uint8_t tile;

        if (count == 0) {
            continue;
        }
        tehai[tid]++;
        after = rp_shanten_calc_all(tehai, len_div3);
        tehai[tid]--;

        tile = (uint8_t)tid;
        if ((tid == 4 && st->akas_in_wall[0]) ||
            (tid == 13 && st->akas_in_wall[1]) ||
            (tid == 22 && st->akas_in_wall[2])) {
            if (count >= 2) {
                out[n].tile = tile;
                out[n].count = (uint8_t)(count - 1);
                out[n].shanten_diff = (int8_t)(after - shanten);
                n++;
            }
            out[n].tile = (uint8_t)(34 + (tid == 4 ? 0 : tid == 13 ? 1 : 2));
            out[n].count = 1;
            out[n].shanten_diff = (int8_t)(after - shanten);
            n++;
        } else {
            out[n].tile = tile;
            out[n].count = count;
            out[n].shanten_diff = (int8_t)(after - shanten);
            n++;
        }
    }
    return n;
}

static int st_required_tiles(const sp_state *st, uint8_t len_div3,
                             uint8_t tiles[34], uint8_t counts[34])
{
    uint8_t tehai[34];
    int8_t shanten;
    int n = 0;
    int tid;

    memcpy(tehai, st->tehai, sizeof(tehai));
    shanten = rp_shanten_calc_all(tehai, len_div3);
    for (tid = 0; tid < 34; tid++) {
        uint8_t count = st->tiles_in_wall[tid];
        int8_t after;

        if (count == 0) {
            continue;
        }
        tehai[tid]++;
        after = rp_shanten_calc_all(tehai, len_div3);
        tehai[tid]--;
        if (after < shanten) {
            tiles[n] = (uint8_t)tid;
            counts[n] = count;
            n++;
        }
    }
    return n;
}

/* ---- 概率表（calc.rs build_*_prob_table） --------------------------- */

static void build_tables(sp_ctx *c, int n_left_tiles)
{
    int i, j;

    for (i = 0; i < 4; i++) {
        for (j = 0; j < c->max_tsumo; j++) {
            c->tsumo_prob[i][j] =
                (float)(i + 1) / (float)(n_left_tiles - j);
        }
    }
    memset(c->not_tsumo, 0, sizeof(c->not_tsumo));
    for (i = 0; i <= n_left_tiles; i++) {
        int lim = c->max_tsumo - 1;

        c->not_tsumo[i][0] = 1.f;
        if (lim > n_left_tiles - i) {
            lim = n_left_tiles - i;
        }
        for (j = 0; j < lim; j++) {
            c->not_tsumo[i][j + 1] =
                c->not_tsumo[i][j] * (float)(n_left_tiles - i - j) /
                (float)(n_left_tiles - j);
        }
    }
    (void)c->tsumos_left;
}

/* ---- 和牌点数（calc.rs get_score） ---------------------------------- */

static const float *uradora_table(void)
{
    return (const float *)(const void *)_binary_uradora_prob_raw_start;
}

/* 返回 0 表示无役（对应 Rust 的 None）。 */
static int get_score(sp_ctx *c, const sp_state *st, uint8_t win_tile,
                     float scores[4])
{
    const rp_ps *ps = c->ps;
    rp_agari_calc calc;
    rp_agari ag;
    int additional;
    int num_doras;
    int i, j;
    int assume_riichi;
    uint8_t num_dora_indicators = ps->n_dora_indicators;

    calc.tehai = st->tehai;
    calc.is_menzen = ps->is_menzen;
    calc.chis = ps->chis;
    calc.n_chis = ps->n_chis;
    calc.pons = ps->pons;
    calc.n_pons = ps->n_pons;
    calc.minkans = ps->minkans;
    calc.n_minkans = ps->n_minkans;
    calc.ankans = ps->ankans;
    calc.n_ankans = ps->n_ankans;
    calc.bakaze = ps->bakaze;
    calc.jikaze = ps->jikaze;
    calc.winning_tile = rp_tile_deaka(win_tile);
    calc.is_ron = 0;

    if (ps->is_menzen) {
        additional = c->prefer_riichi ? 2 : 1;
    } else {
        additional = 0;
    }

    num_doras = 0;
    for (i = 0; i < num_dora_indicators; i++) {
        num_doras += st->tehai[rp_tile_next(ps->dora_indicators[i])];
    }
    {
        int akas = st->akas_in_hand[0] + st->akas_in_hand[1] +
                   st->akas_in_hand[2];

        num_doras += akas + c->num_doras_in_fuuro;
    }

    if (!rp_agari_with_bonus(&calc, additional, num_doras, &ag)) {
        return 0;
    }
    if (ag.is_yakuman) {
        rp_point p = rp_point_yakuman(c->is_oya, ag.yakuman);
        float total = (float)rp_point_tsumo_total(p, c->is_oya);

        for (i = 0; i < 4; i++) {
            scores[i] = total;
        }
        return 1;
    }

    assume_riichi = ps->is_menzen && c->prefer_riichi;
    if (assume_riichi && num_dora_indicators == 1) {
        /* 表宝牌只有 1 枚时按实际剩余枚数精确算里宝牌。 */
        int n_indicators[5] = {0, 0, 0, 0, 0};
        int sum_indicators = 0;
        int n_left = st_sum_left_tiles(st);
        float ura_probs[5];
        int tid;

        for (tid = 0; tid < 34; tid++) {
            int count = st->tehai[tid];
            int ind_count;

            if (count == 0) {
                continue;
            }
            ind_count = st->tiles_in_wall[rp_tile_prev((uint8_t)tid)];
            n_indicators[count] += ind_count;
            sum_indicators += ind_count;
        }
        ura_probs[0] = (float)(n_left - sum_indicators) / (float)n_left;
        for (i = 1; i < 5; i++) {
            ura_probs[i] = (float)n_indicators[i] / (float)n_left;
        }
        for (i = 0; i < 4; i++) {
            float s = 0.f;

            for (j = 0; j < 5; j++) {
                rp_point p;

                if (ura_probs[j] == 0.f) {
                    continue;
                }
                p = rp_point_calc(c->is_oya, ag.fu, (int)ag.han + i + j);
                s += (float)rp_point_tsumo_total(p, c->is_oya) * ura_probs[j];
            }
            scores[i] = s;
        }
    } else if (assume_riichi && num_dora_indicators > 1) {
        const float *tbl = uradora_table() + (num_dora_indicators - 1) * 13;

        for (i = 0; i < 4; i++) {
            float s = 0.f;

            for (j = 0; j < 13; j++) {
                rp_point p;

                if (tbl[j] == 0.f) {
                    continue;
                }
                p = rp_point_calc(c->is_oya, ag.fu, (int)ag.han + i + j);
                s += (float)rp_point_tsumo_total(p, c->is_oya) * tbl[j];
            }
            scores[i] = s;
        }
    } else {
        for (i = 0; i < 4; i++) {
            rp_point p = rp_point_calc(c->is_oya, ag.fu, (int)ag.han + i);

            scores[i] = (float)rp_point_tsumo_total(p, c->is_oya);
        }
    }
    return 1;
}

/* ---- 递归：draw / discard ------------------------------------------- */

static void draw_values(sp_ctx *c, sp_state *st, int8_t shanten,
                        sp_values *out);
static void discard_values(sp_ctx *c, sp_state *st, int8_t shanten,
                           sp_values *out);

static void draw_values_slow(sp_ctx *c, sp_state *st, int8_t shanten,
                             sp_values *out)
{
    sp_draw draws[37];
    int n_draw;
    int sum_required = 0;
    const float *not_tsumo_row;
    int i, k;

    memset(out, 0, sizeof(*out));
    n_draw = st_draw_tiles(st, shanten, c->ps->tehai_len_div3, draws);
    for (k = 0; k < n_draw; k++) {
        if (draws[k].shanten_diff == -1) {
            sum_required += draws[k].count;
        }
    }
    /* 剩余牌山不足：需要的牌数超过可选摸牌数，SP 无定义，返回 0 兜底。 */
    if (sum_required > c->tsumos_left || sum_required > RP_SP_MAX_TILES_LEFT) {
        return;
    }
    not_tsumo_row = c->not_tsumo[sum_required];

    for (k = 0; k < n_draw; k++) {
        uint8_t tile = draws[k].tile;
        int count = draws[k].count;
        int have_scores = 0;
        float scores[4] = {0.f, 0.f, 0.f, 0.f};
        sp_values next;
        const float *tsumo_probs;

        if (draws[k].shanten_diff != -1) {
            continue;
        }

        st_deal(st, tile);
        if (shanten > 0) {
            discard_values(c, st, (int8_t)(shanten - 1), &next);
        } else if (!get_score(c, st, tile, scores)) {
            st_undo_deal(st, tile);
            continue;
        } else {
            have_scores = 1;
        }
        st_undo_deal(st, tile);

        tsumo_probs = c->tsumo_prob[count - 1];
        for (i = 0; i < c->max_tsumo; i++) {
            float m = not_tsumo_row[i];
            int j;

            if (m == 0.f) {
                break;
            }
            for (j = i; j < c->max_tsumo; j++) {
                float n = not_tsumo_row[j];
                float prob;

                if (n == 0.f) {
                    break;
                }
                prob = tsumo_probs[j] * n / m;
                if (have_scores) {
                    int assume_riichi =
                        c->ps->is_menzen && c->prefer_riichi;
                    int win_double_riichi =
                        assume_riichi && c->calc_double_riichi && i == 0;
                    int win_ippatsu = assume_riichi && j == i;
                    int win_haitei =
                        c->calc_haitei && j == c->max_tsumo - 1;
                    int han_plus = win_double_riichi + win_ippatsu +
                                   win_haitei;

                    out->win[i] += prob;
                    out->exp[i] += prob * scores[han_plus];
                } else {
                    if (shanten == 1) {
                        out->tenpai[i] += prob;
                    }
                    if (j < c->max_tsumo - 1) {
                        if (shanten > 1) {
                            out->tenpai[i] +=
                                prob * next.tenpai[j + 1];
                        }
                        out->win[i] += prob * next.win[j + 1];
                        out->exp[i] += prob * next.exp[j + 1];
                    }
                }
            }
        }
    }
}

static void draw_values(sp_ctx *c, sp_state *st, int8_t shanten,
                        sp_values *out)
{
    sp_cache *cache = &c->draw_cache[shanten];

    if (cache_lookup(cache, st, out)) {
        return;
    }
    draw_values_slow(c, st, shanten, out);
    cache_insert(cache, st, out);
}

static void discard_values_slow(sp_ctx *c, sp_state *st, int8_t shanten,
                                sp_values *out)
{
    sp_discard discards[RP_SP_MAX_CANDS];
    int n_discard;
    int i, k;

    {
        float max_tenpai[RP_SP_MAX_TSUMO];
        float max_win[RP_SP_MAX_TSUMO];
        float max_exp[RP_SP_MAX_TSUMO];
        uint8_t max_tile[RP_SP_MAX_TSUMO];
        int32_t max_value[RP_SP_MAX_TSUMO];

        for (i = 0; i < c->max_tsumo; i++) {
            max_tenpai[i] = -3.402823466e38f;
            max_win[i] = -3.402823466e38f;
            max_exp[i] = -3.402823466e38f;
            max_tile[i] = 37;
            max_value[i] = -2147483647 - 1;
        }

        n_discard = st_discard_tiles(st, shanten, c->ps->tehai_len_div3,
                                     discards);
        for (k = 0; k < n_discard; k++) {
            uint8_t tile = discards[k].tile;
            sp_values values;

            if (discards[k].shanten_diff == 0) {
                st_discard(st, tile);
                draw_values(c, st, shanten, &values);
                st_undo_discard(st, tile);
            } else {
                /* calc_shanten_down == false：向听落し的牌不考虑。 */
                continue;
            }

            for (i = 0; i < c->max_tsumo; i++) {
                int32_t value = (int32_t)values.exp[i];

                if (value > max_value[i] ||
                    (value == max_value[i] &&
                     (discard_priority[tile] > discard_priority[max_tile[i]] ||
                      (discard_priority[tile] ==
                           discard_priority[max_tile[i]] &&
                       tile < max_tile[i])))) {
                    max_tenpai[i] = values.tenpai[i];
                    max_win[i] = values.win[i];
                    max_exp[i] = values.exp[i];
                    max_value[i] = value;
                    max_tile[i] = tile;
                }
            }
        }

        for (i = 0; i < c->max_tsumo; i++) {
            out->tenpai[i] = max_tenpai[i];
            out->win[i] = max_win[i];
            out->exp[i] = max_exp[i];
        }
    }
}

static void discard_values(sp_ctx *c, sp_state *st, int8_t shanten,
                          sp_values *out)
{
    sp_cache *cache = &c->discard_cache[shanten];

    if (cache_lookup(cache, st, out)) {
        return;
    }
    discard_values_slow(c, st, shanten, out);
    cache_insert(cache, st, out);
}

/* ---- 候选生成与排序（candidate.rs） --------------------------------- */

static int cmp_discard_priority(const rp_sp_cand *a, const rp_sp_cand *b)
{
    uint8_t pa = discard_priority[a->tile];
    uint8_t pb = discard_priority[b->tile];

    if (pa != pb) {
        return pa > pb ? 1 : -1;
    }
    /* Rust 的 cmp_discard_priority 在优先级相同时比较 r.cmp(&l)， 即较小
     * 的牌 id 更大。 */
    if (a->tile == b->tile) {
        return 0;
    }
    return a->tile < b->tile ? 1 : -1;
}

/* col: 0=EV 1=WinProb 2=TenpaiProb 3=NotShantenDown */
static int cmp_cand(const rp_sp_cand *a, const rp_sp_cand *b, int col)
{
    if (a->tile == b->tile) {
        return 0;
    }
    switch (col) {
    case 0:
        if (a->exp_values[0] != b->exp_values[0]) {
            return a->exp_values[0] < b->exp_values[0] ? -1 : 1;
        }
        return cmp_cand(a, b, 1);
    case 1:
        if (a->win_probs[0] != b->win_probs[0]) {
            return a->win_probs[0] < b->win_probs[0] ? -1 : 1;
        }
        return cmp_cand(a, b, 2);
    case 2:
        if (a->tenpai_probs[0] != b->tenpai_probs[0]) {
            return a->tenpai_probs[0] < b->tenpai_probs[0] ? -1 : 1;
        }
        return cmp_cand(a, b, 3);
    case 3:
        if (!a->shanten_down && b->shanten_down) {
            return 1;
        }
        if (a->shanten_down && !b->shanten_down) {
            return -1;
        }
        if (a->num_required_tiles != b->num_required_tiles) {
            return a->num_required_tiles < b->num_required_tiles ? -1 : 1;
        }
        return cmp_discard_priority(a, b);
    default:
        return 0;
    }
}

static void sort_cands(rp_sp_cand *cands, int n, int col)
{
    int i;

    for (i = 1; i < n; i++) {
        rp_sp_cand x = cands[i];
        int j = i;

        while (j > 0 && cmp_cand(&cands[j - 1], &x, col) < 0) {
            cands[j] = cands[j - 1];
            j--;
        }
        cands[j] = x;
    }
}

static void fill_candidate(rp_sp_cand *out, uint8_t tile,
                           const sp_values *v, int n_req,
                           const uint8_t req_tiles[34],
                           const uint8_t req_counts[34], int shanten_down,
                           int count_probs)
{
    int i, sum = 0;

    memset(out, 0, sizeof(*out));
    out->tile = tile;
    if (count_probs && v != NULL) {
        memcpy(out->tenpai_probs, v->tenpai,
               sizeof(out->tenpai_probs));
        memcpy(out->win_probs, v->win, sizeof(out->win_probs));
        memcpy(out->exp_values, v->exp, sizeof(out->exp_values));
        for (i = 0; i < RP_SP_MAX_TSUMO; i++) {
            if (out->tenpai_probs[i] < 0.f) {
                out->tenpai_probs[i] = 0.f;
            } else if (out->tenpai_probs[i] > 1.f) {
                out->tenpai_probs[i] = 1.f;
            }
            if (out->win_probs[i] < 0.f) {
                out->win_probs[i] = 0.f;
            } else if (out->win_probs[i] > 1.f) {
                out->win_probs[i] = 1.f;
            }
            if (out->exp_values[i] < 0.f) {
                out->exp_values[i] = 0.f;
            }
        }
    }
    out->n_req = (int8_t)n_req;
    for (i = 0; i < n_req; i++) {
        out->req_tiles[i] = req_tiles[i];
        out->req_counts[i] = req_counts[i];
        sum += req_counts[i];
    }
    out->num_required_tiles = (uint8_t)sum;
    out->shanten_down = (uint8_t)(shanten_down ? 1 : 0);
}

/* ---- 对外入口 ------------------------------------------------------- */

static int8_t real_time_shanten(const rp_ps *ps)
{
    if (!ps->last_cans.can_discard) {
        return ps->shanten;
    }
    if (ps->shanten > 0) {
        return ps->has_next_shanten_discard ? (int8_t)(ps->shanten - 1)
                                            : ps->shanten;
    }
    if (ps->last_self_tsumo >= 0) {
        uint8_t t = rp_tile_deaka((uint8_t)ps->last_self_tsumo);

        return ps->waits[t] ? (int8_t)-1 : (int8_t)0;
    }
    return rp_shanten_calc_all(ps->tehai, ps->tehai_len_div3);
}

static uint8_t rel_of(const rp_ps *ps, uint8_t abs_actor)
{
    return (uint8_t)((abs_actor + 4 - ps->player_id) % 4);
}

int rp_sp_tables(const rp_ps *ps, rp_sp_cand *out, int max_out,
                 int *n_out, int *is_discard_after_riichi)
{
    sp_ctx ctx;
    sp_state st;
    uint8_t tehai[34];
    uint8_t akas_in_hand[3];
    int8_t cur_shanten;
    int can_discard;
    int tsumos_left;
    int calc_haitei;
    int n = 0;
    int i;
    int dair = 0;

    if (ps == NULL || out == NULL || n_out == NULL) {
        return -1;
    }
    *n_out = 0;
    if (is_discard_after_riichi != NULL) {
        *is_discard_after_riichi = 0;
    }
    if (ps->tiles_left < 4) {
        return -1;
    }
    cur_shanten = real_time_shanten(ps);
    if (cur_shanten < 0) {
        return -1;
    }

    can_discard = ps->last_cans.can_discard;
    if (can_discard) {
        tsumos_left = ps->tiles_left / 4;
        calc_haitei = (ps->tiles_left % 4 == 0);
    } else {
        uint8_t target = rel_of(ps, ps->last_cans.target_actor);
        int left_at_next = (int)ps->tiles_left - (4 - (int)target);

        if (left_at_next < 0) {
            left_at_next = 0;
        }
        tsumos_left = left_at_next / 4;
        calc_haitei = (left_at_next % 4 == 0);
    }
    if (tsumos_left < 1) {
        return -1;
    }
    if (tsumos_left > RP_SP_MAX_TSUMO) {
        tsumos_left = RP_SP_MAX_TSUMO;
    }

    memcpy(tehai, ps->tehai, sizeof(tehai));
    memcpy(akas_in_hand, ps->akas_in_hand, sizeof(akas_in_hand));

    /* 立直成立后刚摸牌：按「已经打出这张」处理。 */
    if (can_discard && ps->riichi_accepted[0] && ps->last_self_tsumo >= 0) {
        uint8_t t = rp_tile_deaka((uint8_t)ps->last_self_tsumo);

        tehai[t]--;
        if (ps->last_self_tsumo == 34) {
            akas_in_hand[0] = 0;
        } else if (ps->last_self_tsumo == 35) {
            akas_in_hand[1] = 0;
        } else if (ps->last_self_tsumo == 36) {
            akas_in_hand[2] = 0;
        }
        can_discard = 0;
        dair = 1;
    }
    if (is_discard_after_riichi != NULL) {
        *is_discard_after_riichi = dair;
    }

    memset(&ctx, 0, sizeof(ctx));
    ctx.ps = ps;
    ctx.max_tsumo = tsumos_left;
    ctx.tsumos_left = tsumos_left;
    ctx.is_oya = (ps->jikaze == 27); /* 东 */
    ctx.prefer_riichi = (uint8_t)(ps->scores[0] >= 1000);
    ctx.calc_double_riichi = (uint8_t)(can_discard && ps->can_w_riichi);
    ctx.calc_haitei = (uint8_t)calc_haitei;
    if (ps->is_menzen && ps->ankan_len[0] == 0) {
        ctx.num_doras_in_fuuro = 0;
    } else {
        int doras_in_tehai = 0;
        int akas = 0;

        for (i = 0; i < ps->n_dora_indicators; i++) {
            doras_in_tehai += tehai[rp_tile_next(ps->dora_indicators[i])];
        }
        for (i = 0; i < 3; i++) {
            akas += akas_in_hand[i];
        }
        ctx.num_doras_in_fuuro =
            (uint8_t)(ps->doras_owned[0] - doras_in_tehai - akas);
    }

    memcpy(st.tehai, tehai, sizeof(tehai));
    memcpy(st.akas_in_hand, akas_in_hand, sizeof(akas_in_hand));
    for (i = 0; i < 34; i++) {
        st.tiles_in_wall[i] = (uint8_t)(4 - ps->tiles_seen[i]);
    }
    for (i = 0; i < 3; i++) {
        st.akas_in_wall[i] = (uint8_t)(!ps->akas_seen[i]);
    }
    st.n_extra_tsumo = 0;

    {
        int n_left = st_sum_left_tiles(&st);

        /* SP 假设「已经摸了一张」：4*34 - tehai - 已见牌 <= 122。
         * 若在还没摸牌的状态上编码（例如队友刚自摸时），直接走 fallback，
         * 避免访问越界的概率表行。 */
        if (n_left > RP_SP_MAX_TILES_LEFT || n_left < 1) {
            return -1;
        }
        build_tables(&ctx, n_left);
    }

    if (cur_shanten <= 3) {
        if (can_discard) {
            sp_discard discards[RP_SP_MAX_CANDS];
            int n_discard =
                st_discard_tiles(&st, cur_shanten, ps->tehai_len_div3,
                                 discards);

            for (i = 0; i < n_discard && n < max_out; i++) {
                uint8_t req_tiles[34];
                uint8_t req_counts[34];
                int n_req;

                if (discards[i].shanten_diff != 0) {
                    continue;
                }
                st_discard(&st, discards[i].tile);
                n_req = st_required_tiles(&st, ps->tehai_len_div3, req_tiles,
                                          req_counts);
                {
                    sp_values values;

                    draw_values(&ctx, &st, cur_shanten, &values);
                    st_undo_discard(&st, discards[i].tile);
                    if (cur_shanten == 0) {
                        for (int k = 0; k < ctx.max_tsumo; k++) {
                            values.tenpai[k] = 1.f;
                        }
                    }
                    fill_candidate(&out[n], discards[i].tile, &values, n_req,
                                   req_tiles, req_counts, 0, 1);
                }
                n++;
            }
            sort_cands(out, n, 0);
        } else {
            uint8_t req_tiles[34];
            uint8_t req_counts[34];
            int n_req =
                st_required_tiles(&st, ps->tehai_len_div3, req_tiles,
                                  req_counts);
            sp_values values;

            draw_values(&ctx, &st, cur_shanten, &values);
            if (cur_shanten == 0) {
                for (i = 0; i < ctx.max_tsumo; i++) {
                    values.tenpai[i] = 1.f;
                }
            }
            fill_candidate(&out[0], 37, &values, n_req, req_tiles, req_counts,
                           0, 1);
            n = 1;
            sort_cands(out, n, 0);
        }
    } else {
        /* 4 向听以上只算进张。 */
        if (can_discard) {
            sp_discard discards[RP_SP_MAX_CANDS];
            int n_discard =
                st_discard_tiles(&st, cur_shanten, ps->tehai_len_div3,
                                 discards);

            for (i = 0; i < n_discard && n < max_out; i++) {
                uint8_t req_tiles[34];
                uint8_t req_counts[34];
                int n_req;

                st_discard(&st, discards[i].tile);
                n_req = st_required_tiles(&st, ps->tehai_len_div3, req_tiles,
                                          req_counts);
                st_undo_discard(&st, discards[i].tile);
                fill_candidate(&out[n], discards[i].tile, NULL, n_req,
                               req_tiles, req_counts,
                               discards[i].shanten_diff == 1, 0);
                n++;
            }
            sort_cands(out, n, 3);
        } else {
            uint8_t req_tiles[34];
            uint8_t req_counts[34];
            int n_req =
                st_required_tiles(&st, ps->tehai_len_div3, req_tiles,
                                  req_counts);

            fill_candidate(&out[0], 37, NULL, n_req, req_tiles, req_counts, 0,
                           0);
            n = 1;
            sort_cands(out, n, 3);
        }
    }

    if (dair && n > 0) {
        out[0].tile = (uint8_t)ps->last_self_tsumo;
    }

    for (i = 0; i < 4; i++) {
        cache_destroy(&ctx.discard_cache[i]);
        cache_destroy(&ctx.draw_cache[i]);
    }

    *n_out = n;
    return 0;
}

int rp_sp_max_required_discard(const rp_sp_cand *c, int n)
{
    int best = 0;
    int i;

    if (n <= 0) {
        return 0;
    }
    for (i = 1; i < n; i++) {
        if (cmp_cand(&c[i], &c[best], 3) >= 0) {
            best = i;
        }
    }
    return rp_tile_deaka(c[best].tile);
}

int rp_sp_uradora_ok(void)
{
    return (_binary_uradora_prob_raw_end - _binary_uradora_prob_raw_start) ==
           5 * 13 * 4;
}
