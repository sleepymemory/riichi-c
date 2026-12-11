/* obs.c —— 动作掩码 + 观测张量编码。
 *
 * 掩码的语义完全照抄 libriichi/src/state/obs_repr.rs:405-562：
 *   - 反应型动作（吃/碰/大明杠/和）先由 can_pass 决定 pass 位；
 *   - 打牌候选不是简单的「手里有这张」，还要看立直/振听/喰い替え；
 *   - 赤五与普通五同时存在时，普通五只在还有第二张时才可选。
 *
 * 观测编码按 obs_repr.rs:126-630 的写入顺序逐段移植。几个容易看错的约定：
 *   1. Simple2DArray::fill(row, v) 填的是整行 34 列（不是某一格）；
 *      只有 assign/assign_rows 才写具体列。所以很多特征是「整行常数」。
 *   2. 所有牌的列号都用 deaka 后的 0..33；赤五不单独占列，只在
 *      akas_in_hand / 河/副露的 aka 通道里体现。
 *   3. IntegerEncoder 的行为随版本变化：v1 是 n 行 1.0；v2/v3 支持
 *      one_hot / rescale / rbf；v4 只支持 one_hot / rescale（没有 rbf）。
 *   4. v4 尾部有 single-player（SP）期望值表（见 sp.c）：2 行 EV、70 行进张、
 *      51 行逐巡概率/期望；SP 不可用时按上游的 fallback 只写最低自摸点数。
 */
#include "agari.h"
#include "point.h"
#include "rp_internal.h"
#include "shanten.h"
#include "sp.h"
#include <stdio.h>
#include <stdlib.h>

#include <math.h>

/* 各版本的观测行数（与 consts::obs_shape 一致）。 */
static int obs_rows_for_version(uint32_t v)
{
    switch (v) {
    case 1: return 938;
    case 2: return 942;
    case 3: return 934;
    case 4: return 1012;
    default: return 0;
    }
}

/* 打牌候选（含赤五），对应 Rust 的 discard_candidates_aka()。
 * 返回 bool[37]：0..33 普通牌、34..36 赤五。 */
static void discard_candidates_aka(const rp_ps *ps, uint8_t out[37])
{
    memset(out, 0, 37);

    if (ps->riichi_accepted[0]) {
        /* 立直后只能摸切，候选只有刚摸到的那一张。 */
        if (ps->last_self_tsumo >= 0) {
            out[(uint8_t)ps->last_self_tsumo] = 1;
        }
        return;
    }

    for (int i = 0; i < 34; i++) {
        if (ps->tehai[i] == 0) {
            continue;
        }
        if (ps->riichi_declared[0]) {
            /* 立直宣言后：必须维持听牌（0 向听保听，1 向听进听）。 */
            out[i] = (ps->shanten == 1) ? ps->next_shanten_discards[i]
                                        : ps->keep_shanten_discards[i];
        } else {
            out[i] = (uint8_t)(ps->forbidden_tiles[i] == 0);
        }
    }

    /* 赤五：有赤五时优先报赤五；普通五只有在还剩第二张时才是候选。 */
    for (int k = 0; k < 3; k++) {
        uint8_t base = (uint8_t)(4 + 9 * k);
        if (out[base] && ps->akas_in_hand[k]) {
            out[34 + k] = 1;
            out[base] = (uint8_t)(ps->tehai[base] > 1);
        }
    }
}

/* 「打掉后能真正听牌」的候选（不含偶然役、不受立直状态影响），对应
 * agent_helper.rs:88-159 discard_candidates_with_unconditional_tenpai()。
 * 注意这里是 34 张版本：赤五的结果合并回普通五。 */
static void unconditional_tenpai(const rp_ps *ps, uint8_t ret[34])
{
    uint8_t full[37];
    uint8_t t31[34];
    const uint8_t *tenpai;

    memset(full, 0, sizeof full);

    if (ps->tiles_left == 0
        || ps->shanten > 1
        || (ps->shanten == 1 && !ps->has_next_shanten_discard)) {
        goto out;
    }

    if (ps->last_self_tsumo >= 0) {
        uint8_t lst = (uint8_t)ps->last_self_tsumo;

        if (ps->waits[rp_tile_deaka(lst)]) {
            goto out; /* 已经和牌，打什么都振听 */
        }
        if (ps->riichi_accepted[0]) {
            if (!ps->at_furiten) {
                full[lst] = 1;
            }
            goto out;
        }
    } else if (rp_shanten_calc_all(ps->tehai, ps->tehai_len_div3) == -1) {
        goto out; /* 吃碰后已和牌 */
    }

    tenpai = ps->shanten == 1 ? ps->next_shanten_discards
                              : ps->keep_shanten_discards;

    for (int discard = 0; discard < 34; discard++) {
        if (!tenpai[discard] || ps->forbidden_tiles[discard]) {
            continue;
        }
        memcpy(t31, ps->tehai, sizeof t31);
        t31[discard] = (uint8_t)(t31[discard] - 1);

        for (int tsumo = 0; tsumo < 34; tsumo++) {
            uint8_t seen = ps->tiles_seen[tsumo];
            rp_agari_calc calc;

            if (tsumo == discard || t31[tsumo] == 4) {
                continue;
            }
            t31[tsumo] = (uint8_t)(t31[tsumo] + 1);
            if (rp_shanten_calc_all(t31, ps->tehai_len_div3) > -1) {
                t31[tsumo] = (uint8_t)(t31[tsumo] - 1);
                continue;
            }

            if (ps->discarded_tiles[tsumo]) {
                full[discard] = 0; /* 振听 */
                t31[tsumo] = (uint8_t)(t31[tsumo] - 1);
                break;
            }
            if (seen == 4 || full[discard]) {
                t31[tsumo] = (uint8_t)(t31[tsumo] - 1);
                continue;
            }

            calc.tehai = t31;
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
            calc.winning_tile = (uint8_t)tsumo;
            calc.is_ron = 1;
            full[discard] = (uint8_t)rp_agari_has_yaku(&calc);

            t31[tsumo] = (uint8_t)(t31[tsumo] - 1);
        }
    }

    /* 赤五：普通五可行时，赤五也可行；普通五只在还有第二张时保留。 */
    for (int suit = 0; suit < 3; suit++) {
        int five = suit * 9 + 4;

        if (full[five] && ps->akas_in_hand[suit]) {
            full[34 + suit] = 1;
            full[five] = (uint8_t)(ps->tehai[five] > 1);
        }
    }

out:
    /* 与 Rust 的 discard_candidates_with_unconditional_tenpai() 一致：
     * 把赤五的结果并入普通五（观测用的是合并版）。 */
    memcpy(ret, full, 34);
    ret[4] = (uint8_t)(ret[4] | full[34]);
    ret[13] = (uint8_t)(ret[13] | full[35]);
    ret[22] = (uint8_t)(ret[22] | full[36]);
}


void rp_ps_mask(const rp_ps *ps, int at_kan_select, uint8_t *mask)
{
    const rp_cans *cans = &ps->last_cans;
    memset(mask, 0, RP_ACTION_SPACE);

    int can_chi = cans->can_chi_low || cans->can_chi_mid ||
                  cans->can_chi_high;
    int can_agari = cans->can_tsumo_agari || cans->can_ron_agari;
    int can_pass = can_chi || cans->can_pon || cans->can_daiminkan ||
                   cans->can_ron_agari;

    if (can_pass) {
        if (!at_kan_select) {
            mask[45] = 1;
        } else if (cans->can_daiminkan && ps->last_kawa_tile >= 0) {
            mask[rp_tile_deaka((uint8_t)ps->last_kawa_tile)] = 1;
        }
    }

    if (cans->can_discard) {
        uint8_t cand[37];
        discard_candidates_aka(ps, cand);
        if (!at_kan_select) {
            for (int t = 0; t < 37; t++) {
                if (cand[t]) {
                    mask[t] = 1;
                }
            }
        }
    }

    if (!at_kan_select) {
        if (cans->can_riichi) {
            mask[37] = 1;
        }
        if (cans->can_chi_low) {
            mask[38] = 1;
        }
        if (cans->can_chi_mid) {
            mask[39] = 1;
        }
        if (cans->can_chi_high) {
            mask[40] = 1;
        }
        if (cans->can_pon) {
            mask[41] = 1;
        }
        if (cans->can_daiminkan || cans->can_ankan || cans->can_kakan) {
            mask[42] = 1;
        }
        if (can_agari) {
            mask[43] = 1;
        }
        if (cans->can_ryukyoku) {
            mask[44] = 1;
        }
        return;
    }

    /* 杠选择视角：mask[0..33] 表示要杠的那张牌。 */
    if (cans->can_ankan) {
        for (int i = 0; i < ps->n_ankan_candidates; i++) {
            mask[ps->ankan_candidates[i]] = 1;
        }
    }
    if (cans->can_kakan) {
        for (int i = 0; i < ps->n_kakan_candidates; i++) {
            mask[ps->kakan_candidates[i]] = 1;
        }
    }
}

/* ---- 观测编码 ------------------------------------------------------- */

#define OBS_MAX_ROWS 1012

typedef struct obs_ctx {
    const rp_ps *ps;
    float *arr;          /* rows × 34，行主序 */
    int rows;            /* 该版本总行数 */
    int idx;             /* 当前写入行 */
    int at_kan_select;
    int version;
} obs_ctx;

/* 整行填常数（对应 Simple2DArray::fill）。 */
static void obs_fill_row(obs_ctx *c, int row, float v)
{
    for (int col = 0; col < 34; col++) {
        c->arr[(size_t)row * 34u + (size_t)col] = v;
    }
}

/* 连续 n 行整行填常数（对应 fill_rows）。 */
static void obs_fill_rows(obs_ctx *c, int row, int n, float v)
{
    for (int i = 0; i < n; i++) {
        obs_fill_row(c, row + i, v);
    }
}

/* 单格写入（对应 assign）。 */
static void obs_assign(obs_ctx *c, int row, int col, float v)
{
    c->arr[(size_t)row * 34u + (size_t)col] = v;
}

/* 同一列连续 n 行（对应 assign_rows）。 */
static void obs_assign_rows(obs_ctx *c, int row, int col, int n, float v)
{
    for (int i = 0; i < n; i++) {
        obs_assign(c, row + i, col, v);
    }
}

/* IntegerEncoder::encode 的移植。
 * 语义随版本不同，详见 obs_repr.rs:59-107。 */
static void obs_integer(obs_ctx *c, int n, int cap, int one_hot,
                        int rescale, int rbf_intervals)
{
    int m = n < cap ? n : cap;

    if (c->version == 1) {
        obs_fill_rows(c, c->idx, m, 1.0f);
        c->idx += cap;
        return;
    }

    if (c->version == 2 || c->version == 3) {
        if (one_hot) {
            obs_fill_row(c, c->idx + m, 1.0f);
            c->idx += cap + 1;
        }
        if (rescale) {
            obs_fill_row(c, c->idx, (float)m / (float)cap);
            c->idx += 1;
        }
        if (rbf_intervals > 0) {
            float interval_size = (float)cap / (float)rbf_intervals;
            for (int i = 1; i < rbf_intervals; i++) {
                /* 注意：x 用未 clamp 的原始值 n。 */
                float x = (float)n;
                float mu = (float)i * interval_size;
                float sigma = interval_size;
                float d = x - mu;
                float v = expf(-(d * d) / (2.0f * sigma * sigma));
                obs_fill_row(c, c->idx + i - 1, v);
            }
            c->idx += rbf_intervals - 1;
        }
        return;
    }

    /* v4：只有 one_hot / rescale，rbf 被忽略。 */
    if (one_hot) {
        obs_fill_row(c, c->idx + m, 1.0f);
        c->idx += cap + 1;
    }
    if (rescale) {
        obs_fill_row(c, c->idx, (float)m / (float)cap);
        c->idx += 1;
    }
}

/* encode_tile_set：把一组牌写成 7 行（前 4 行按同种牌的数量依次占列，
 * 后 3 行是赤五的 one-hot）。 */
static void obs_tile_set(obs_ctx *c, const uint8_t *tiles, int n)
{
    int counts[34] = {0};

    for (int k = 0; k < n; k++) {
        uint8_t t = tiles[k];
        int tid = rp_tile_deaka(t);
        int slot = counts[tid]++;
        obs_assign(c, c->idx + slot, tid, 1.0f);
        if (rp_tile_is_aka(t)) {
            int aka = t - RP_TILE_AKA_M; /* 34..36 -> 0..2 */
            obs_fill_row(c, c->idx + 4 + aka, 1.0f);
        }
    }
    c->idx += 7;
}

/* encode_self_kawa：自家河的一个位置（4 行）。 */
static void obs_self_kawa(obs_ctx *c, const rp_kawa_item *k)
{
    if (k != NULL && k->present) {
        for (int i = 0; i < k->kan_len; i++) {
            obs_assign(c, c->idx, rp_tile_deaka(k->kan[i]), 1.0f);
        }
        int tid = rp_tile_deaka(k->sutehai.tile);
        obs_assign(c, c->idx + 1, tid, 1.0f);
        if (rp_tile_is_aka(k->sutehai.tile)) {
            obs_fill_row(c, c->idx + 2, 1.0f);
        }
        if (k->sutehai.is_dora) {
            obs_fill_row(c, c->idx + 3, 1.0f);
        }
    }
    c->idx += 4;
}

/* encode_kawa：别家河的一个位置（8 行，含吃碰/杠/赤/宝牌/手切/立直）。 */
static void obs_kawa(obs_ctx *c, const rp_kawa_item *k)
{
    if (k != NULL && k->present) {
        if (k->has_chipon) {
            int a = rp_tile_deaka(k->chipon.consumed[0]);
            int b = rp_tile_deaka(k->chipon.consumed[1]);
            int lo = a < b ? a : b;
            int hi = a < b ? b : a;
            obs_assign(c, c->idx, lo, 1.0f);
            obs_assign(c, c->idx + 1, hi, 1.0f);
        }
        for (int i = 0; i < k->kan_len; i++) {
            obs_assign(c, c->idx + 2, rp_tile_deaka(k->kan[i]), 1.0f);
        }
        int tid = rp_tile_deaka(k->sutehai.tile);
        obs_assign(c, c->idx + 3, tid, 1.0f);
        if (rp_tile_is_aka(k->sutehai.tile)) {
            obs_fill_row(c, c->idx + 4, 1.0f);
        }
        if (k->sutehai.is_dora) {
            obs_fill_row(c, c->idx + 5, 1.0f);
        }
        if (k->sutehai.is_tedashi) {
            obs_fill_row(c, c->idx + 6, 1.0f);
        }
        if (k->sutehai.is_riichi) {
            obs_fill_row(c, c->idx + 7, 1.0f);
        }
    }
    c->idx += 8;
}

/* ---- v4：SP 段 ------------------------------------------------------ */

/* encode_ev：两行常数，分别按 100000 / 30000 归一化。 */
static void obs_encode_ev(obs_ctx *c, float value)
{
    float v = value;

    if (v < 0.f) {
        v = 0.f;
    } else if (v > 100000.f) {
        v = 100000.f;
    }
    obs_fill_row(c, c->idx, v / 100000.f);
    c->idx += 1;

    v = value;
    if (v < 0.f) {
        v = 0.f;
    } else if (v > 30000.f) {
        v = 30000.f;
    }
    obs_fill_row(c, c->idx, v / 30000.f);
    c->idx += 1;
}

/* agent_helper.rs:377-462 的子集：只看当前状态、不考虑里宝（ura 为空）。 */
int rp__ps_agari_points(const rp_ps *ps, int is_ron, const uint8_t *ura, int n_ura,
                        rp_point *out)
{
    rp_agari_calc calc;
    rp_agari ag;
    uint8_t tehai[34];
    int16_t winning;
    int additional = 0;
    int final_doras;
    int is_oya = (ps->oya == 0);

    if (is_ron ? !ps->last_cans.can_ron_agari : !ps->last_cans.can_tsumo_agari) {
        return 0;
    }
    if (!is_ron && ps->can_w_riichi) {
        *out = rp_point_yakuman(is_oya, 1);
        return 1;
    }
    winning = is_ron ? ps->last_kawa_tile : ps->last_self_tsumo;
    if (winning < 0) {
        return 0;
    }

    if (is_ron) {
        additional = ps->riichi_accepted[0] + ps->is_w_riichi +
                     ps->at_ippatsu + (ps->tiles_left == 0) +
                     (ps->has_chankan_chance ? 1 : 0);
    } else {
        additional = ps->riichi_accepted[0] + ps->is_w_riichi +
                     ps->at_ippatsu + ps->is_menzen +
                     (ps->tiles_left == 0 && !ps->at_rinshan) +
                     (ps->at_rinshan ? 1 : 0);
    }

    memcpy(tehai, ps->tehai, sizeof(tehai));
    final_doras = ps->doras_owned[0];
    if (is_ron) {
        uint8_t tid = rp_tile_deaka((uint8_t)winning);

        tehai[tid]++;
        final_doras += ps->dora_factor[tid];
        if (rp_tile_is_aka((uint8_t)winning)) {
            final_doras++;
        }
    }
    if (ps->riichi_accepted[0]) {
        int k;
        for (k = 0; k < n_ura; k++) {
            uint8_t next = rp_tile_next(ura[k]);
            int cnt = tehai[next];
            int j;
            for (j = 0; j < ps->n_ankans; j++) {
                if (rp_tile_deaka(ps->ankans[j]) == next) {
                    cnt += 4;
                    break;
                }
            }
            final_doras += cnt;
        }
    }

    calc.tehai = tehai;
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
    calc.winning_tile = rp_tile_deaka((uint8_t)winning);
    calc.is_ron = is_ron;

    if (!rp_agari_with_bonus(&calc, additional, final_doras, &ag)) {
        return 0;
    }
    if (ag.is_yakuman) {
        *out = rp_point_yakuman(is_oya, ag.yakuman);
    } else {
        *out = rp_point_calc(is_oya, ag.fu, ag.han);
    }
    return 1;
}

/* encode_sp_table：3×17 行，分别写听牌概率、和了概率、期望值。 */
static void obs_encode_sp_table(obs_ctx *c, const rp_sp_cand *cands, int n,
                                int can_discard, float ev_scale)
{
    int i, turn;

    if (n <= 0 || !(cands[0].tenpai_probs[0] > 0.f)) {
        c->idx += 3 * 17;
        return;
    }
    if (can_discard) {
        for (i = 0; i < n; i++) {
            uint8_t tid = rp_tile_deaka(cands[i].tile);

            for (turn = 0; turn < 17; turn++) {
                float tp = cands[i].tenpai_probs[turn];
                float ev;

                if (!(tp > 0.f)) {
                    break;
                }
                obs_assign(c, c->idx + turn, tid, tp);
                obs_assign(c, c->idx + 17 + turn, tid,
                           cands[i].win_probs[turn]);
                ev = cands[i].exp_values[turn] * ev_scale;
                if (ev > 1.f) {
                    ev = 1.f;
                }
                obs_assign(c, c->idx + 34 + turn, tid, ev);
            }
        }
    } else {
        for (turn = 0; turn < 17; turn++) {
            float tp = cands[0].tenpai_probs[turn];
            float ev;

            if (!(tp > 0.f)) {
                break;
            }
            obs_fill_row(c, c->idx + turn, tp);
            obs_fill_row(c, c->idx + 17 + turn, cands[0].win_probs[turn]);
            ev = cands[0].exp_values[turn] * ev_scale;
            if (ev > 1.f) {
                ev = 1.f;
            }
            obs_fill_row(c, c->idx + 34 + turn, ev);
        }
    }
    c->idx += 3 * 17;
}

#define OBS_TAG(x) ((void)0)
static int obs_encode_impl(obs_ctx *c)
{
    const rp_ps *ps = c->ps;
    const rp_cans *cans = &ps->last_cans;
    int max_kawa_len = 0;

    OBS_TAG("start");
    /* 手牌：每种牌 count 行，列 = 牌 id。 */
    for (int tid = 0; tid < 34; tid++) {
        if (ps->tehai[tid] > 0) {
            obs_assign_rows(c, c->idx, tid, ps->tehai[tid], 1.0f);
        }
    }
    c->idx += 4;

    /* 手中的赤五（3 行，整行）。 */
    for (int i = 0; i < 3; i++) {
        if (ps->akas_in_hand[i]) {
            obs_fill_row(c, c->idx + i, 1.0f);
        }
    }
    c->idx += 3;

    OBS_TAG("scores");
    /* 四家分数（相对座位，scores[0] 是自己）。 */
    for (int i = 0; i < 4; i++) {
        int32_t score = ps->scores[i];
        int32_t clamped = score < 0 ? 0 : (score > 100000 ? 100000 : score);
        obs_fill_row(c, c->idx, (float)clamped / 100000.0f);
        c->idx += 1;

        if (c->version == 2 || c->version == 3) {
            obs_integer(c, (int)(score / 100), 500, 0, 0, 10);
        } else if (c->version == 4) {
            int32_t c30 = score < 0 ? 0 : (score > 30000 ? 30000 : score);
            obs_fill_row(c, c->idx, (float)c30 / 30000.0f);
            c->idx += 1;
        }
    }

    OBS_TAG("rank");
    /* 名次（0..3，整行 one-hot）。 */
    obs_fill_row(c, c->idx + (ps->rank < 4 ? ps->rank : 3), 1.0f);
    c->idx += 4;

    /* 第几局。v1 是 n 行全 1（上游承认这是历史 bug），v2+ 是一行。 */
    if (c->version == 1) {
        int n = ps->kyoku < 4 ? ps->kyoku : 3;
        obs_fill_rows(c, c->idx, n, 1.0f);
    } else {
        obs_fill_row(c, c->idx + (ps->kyoku < 4 ? ps->kyoku : 3), 1.0f);
    }
    c->idx += 4;

    int cap = (c->version == 1 || c->version == 4) ? 10 : 6;
    obs_integer(c, ps->honba, cap, 0, c->version == 4, 3);
    obs_integer(c, ps->kyotaku, cap, 0, c->version == 4, 3);

    /* 场风 / 自风。 */
    obs_assign(c, c->idx, ps->bakaze, 1.0f);
    obs_assign(c, c->idx + 1, ps->jikaze, 1.0f);
    c->idx += 2;

    if (c->version >= 2) {
        int n = ((ps->bakaze - 27) > 1 ? 1 : (ps->bakaze - 27)) * 4 + ps->kyoku;
        obs_integer(c, n, 7, 0, 1, 0);
    }

    /* 宝牌指示牌。 */
    obs_tile_set(c, ps->dora_indicators, ps->n_dora_indicators);

    OBS_TAG("river0");
    /* 自家河：前 6 个 + 倒序最多 18 个。 */
    for (int i = 0; i < ps->kawa_len[0] && i < 6; i++) {
        obs_self_kawa(c, ps->kawa[0][i].present ? &ps->kawa[0][i] : NULL);
    }
    c->idx += (6 - (ps->kawa_len[0] < 6 ? ps->kawa_len[0] : 6)) * 4;

    for (int i = ps->kawa_len[0] - 1; i >= 0 && i >= ps->kawa_len[0] - 18; i--) {
        obs_self_kawa(c, ps->kawa[0][i].present ? &ps->kawa[0][i] : NULL);
    }
    c->idx += (18 - (ps->kawa_len[0] < 18 ? ps->kawa_len[0] : 18)) * 4;

    for (int i = 0; i < 4; i++) {
        if (ps->kawa_len[i] > max_kawa_len) {
            max_kawa_len = ps->kawa_len[i];
        }
    }

    OBS_TAG("turn0v3");
    /* v3/v4：自家河的巡目衰减特征（1 行）。 */
    if (c->version >= 3) {
        for (int turn = 0; turn < ps->kawa_len[0]; turn++) {
            const rp_kawa_item *k = &ps->kawa[0][turn];
            if (k->present) {
                int tid = rp_tile_deaka(k->sutehai.tile);
                float v = expf(-0.2f * (float)(max_kawa_len - 1 - turn));
                obs_assign(c, c->idx, tid, v);
            }
        }
        c->idx += 1;
    }

    OBS_TAG("rivers");
    /* 别家河：前 6 + 倒序 18，每个位置 8 行。 */
    for (int p = 1; p < 4; p++) {
        for (int i = 0; i < ps->kawa_len[p] && i < 6; i++) {
            obs_kawa(c, ps->kawa[p][i].present ? &ps->kawa[p][i] : NULL);
        }
        c->idx += (6 - (ps->kawa_len[p] < 6 ? ps->kawa_len[p] : 6)) * 8;

        for (int i = ps->kawa_len[p] - 1; i >= 0 && i >= ps->kawa_len[p] - 18; i--) {
            obs_kawa(c, ps->kawa[p][i].present ? &ps->kawa[p][i] : NULL);
        }
        c->idx += (18 - (ps->kawa_len[p] < 18 ? ps->kawa_len[p] : 18)) * 8;

        if (c->version == 2) {
            /* v2：按「已出现的牌」顺序每 6 个一行，最多 3 行。 */
            int turn = 0;
            for (int i = 0; i < ps->kawa_len[p]; i++) {
                const rp_kawa_item *k = &ps->kawa[p][i];
                if (!k->present) {
                    continue;
                }
                int row = (turn / 6) < 2 ? (turn / 6) : 2;
                int tid = rp_tile_deaka(k->sutehai.tile);
                obs_assign(c, c->idx + row, tid, 1.0f);
                if (k->sutehai.is_tedashi) {
                    obs_assign(c, c->idx + 3 + row, tid, 1.0f);
                }
                turn++;
            }
            c->idx += 6;
        } else if (c->version >= 3) {
            /* v3/v4：巡目衰减，3 行（打出 / 手切 / 立直）。 */
            for (int turn = 0; turn < ps->kawa_len[p]; turn++) {
                const rp_kawa_item *k = &ps->kawa[p][turn];
                if (k->present) {
                    int tid = rp_tile_deaka(k->sutehai.tile);
                    float v = expf(-0.2f * (float)(max_kawa_len - 1 - turn));
                    obs_assign(c, c->idx, tid, v);
                    if (k->sutehai.is_tedashi) {
                        obs_assign(c, c->idx + 1, tid, v);
                    }
                    if (k->sutehai.is_riichi) {
                        obs_assign(c, c->idx + 2, tid, v);
                    }
                }
            }
            c->idx += 3;
        }
    }

    OBS_TAG("left");
    /* 剩余牌数。 */
    obs_fill_row(c, c->idx, (float)ps->tiles_left / 69.0f);
    c->idx += 1;

    OBS_TAG("doraown");
    /* 各家持有的宝牌数（含赤）。 */
    for (int i = 0; i < 4; i++) {
        obs_integer(c, ps->doras_owned[i], 12, 0, 1, 3);
    }

    /* 场上还没见过的宝牌数。 */
    {
        int unseen = (int)ps->n_dora_indicators * 4 + 3 - (int)ps->doras_seen;
        if (unseen < 0) {
            unseen = 0;
        }
        obs_integer(c, unseen, 23, 0, 1, 4);
    }

    OBS_TAG("ov");
    /* 四家河的总览（每种牌出现几张）。 */
    for (int p = 0; p < 4; p++) {
        obs_tile_set(c, ps->kawa_overview[p], ps->kawa_overview_len[p]);
    }

    OBS_TAG("fuuro");
    /* 四家副露：每组 5 行（4 个位置 + 赤五通道）。 */
    for (int p = 0; p < 4; p++) {
        for (int s = 0; s < ps->fuuro_len[p]; s++) {
            const rp_set *set = &ps->fuuro_overview[p][s];
            for (int t = 0; t < set->len; t++) {
                uint8_t tile = set->tiles[t];
                int tid = rp_tile_deaka(tile);
                /* 找第一个还没被占用的行（同种牌第 k 张占第 k 行）。 */
                int slot = 0;
                while (slot < 4 && c->arr[(size_t)(c->idx + slot) * 34u + (size_t)tid] != 0.0f) {
                    slot++;
                }
                if (slot >= 4) {
                    slot = 3;
                }
                obs_assign(c, c->idx + slot, tid, 1.0f);
                if (rp_tile_is_aka(tile)) {
                    obs_fill_row(c, c->idx + 4, 1.0f);
                }
            }
            c->idx += 5;
        }
        c->idx += (4 - ps->fuuro_len[p]) * 5;
    }

    OBS_TAG("ankan");
    /* 四家暗杠（每家最多 4 个，每个 1 行）。 */
    for (int p = 0; p < 4; p++) {
        for (int i = 0; i < ps->ankan_len[p]; i++) {
            obs_assign(c, c->idx, ps->ankan_overview[p][i], 1.0f);
        }
        c->idx += 1;
    }

    if (c->version >= 2) {
        /* 场上可见张数 / 4。 */
        for (int tid = 0; tid < 34; tid++) {
            obs_assign(c, c->idx, tid, (float)ps->tiles_seen[tid] / 4.0f);
        }
        c->idx += 1;

        /* 别家最近一次打出的牌（3 家 × 3 行）。 */
        for (int p = 1; p < 4; p++) {
            if (ps->has_last_tedashi[p]) {
                int tid = rp_tile_deaka(ps->last_tedashis[p].tile);
                obs_assign(c, c->idx, tid, 1.0f);
                if (rp_tile_is_aka(ps->last_tedashis[p].tile)) {
                    obs_fill_row(c, c->idx + 1, 1.0f);
                }
                if (ps->last_tedashis[p].is_dora) {
                    obs_fill_row(c, c->idx + 2, 1.0f);
                }
            }
            c->idx += 3;
        }
        for (int p = 1; p < 4; p++) {
            if (ps->has_riichi_sutehai[p]) {
                int tid = rp_tile_deaka(ps->riichi_sutehais[p].tile);
                obs_assign(c, c->idx, tid, 1.0f);
                if (rp_tile_is_aka(ps->riichi_sutehais[p].tile)) {
                    obs_fill_row(c, c->idx + 1, 1.0f);
                }
                if (ps->riichi_sutehais[p].is_dora) {
                    obs_fill_row(c, c->idx + 2, 1.0f);
                }
            }
            c->idx += 3;
        }
    }

    OBS_TAG("riichi");
    /* 别家是否宣言/成立立直。 */
    for (int p = 1; p < 4; p++) {
        if (ps->riichi_declared[p]) {
            obs_fill_row(c, c->idx + p - 1, 1.0f);
        }
    }
    c->idx += 3;
    for (int p = 1; p < 4; p++) {
        if (ps->riichi_accepted[p]) {
            obs_fill_row(c, c->idx + p - 1, 1.0f);
        }
    }
    c->idx += 3;

    /* 听牌（每种牌一格）。 */
    for (int tid = 0; tid < 34; tid++) {
        if (ps->waits[tid]) {
            obs_assign(c, c->idx, tid, 1.0f);
        }
    }
    c->idx += 1;

    if (ps->at_furiten) {
        obs_fill_row(c, c->idx, 1.0f);
    }
    c->idx += 1;

    /* 向听数。shanten 为负（已和）时按 Rust 的 as usize 语义取上限。 */
    {
        int n = ps->shanten < 0 ? 6 : ps->shanten;
        obs_integer(c, n, 6, 1, 0, 0);
    }

    if (ps->riichi_accepted[0]) {
        obs_fill_row(c, c->idx, 1.0f);
    }
    c->idx += 1;

    if (c->at_kan_select) {
        obs_fill_row(c, c->idx, 1.0f);
    }
    c->idx += 1;

    /* 吃/碰/杠/和的「对象牌」。 */
    if (cans->can_chi_low || cans->can_chi_mid || cans->can_chi_high ||
        cans->can_pon || cans->can_daiminkan || cans->can_ron_agari) {
        if (ps->last_kawa_tile >= 0) {
            uint8_t tile = (uint8_t)ps->last_kawa_tile;
            int tid = rp_tile_deaka(tile);
            obs_assign(c, c->idx, tid, 1.0f);
            if (rp_tile_is_aka(tile)) {
                obs_fill_row(c, c->idx + 1, 1.0f);
            }
            if (ps->dora_factor[tid] > 0) {
                obs_fill_row(c, c->idx + 2, 1.0f);
            }
        }
    }
    c->idx += 3;

    if (cans->can_discard) {
        uint8_t cand[37];
        discard_candidates_aka(ps, cand);
        for (int t = 0; t < 37; t++) {
            if (cand[t]) {
                int deaka_t = (t == 34 || t == 35 || t == 36) ? (t - 34) * 9 + 4 : t;
                obs_assign(c, c->idx, deaka_t, 1.0f);
            }
        }
        for (int t = 0; t < 34; t++) {
            if (ps->keep_shanten_discards[t]) {
                obs_assign(c, c->idx + 1, t, 1.0f);
            }
            if (ps->next_shanten_discards[t]) {
                obs_assign(c, c->idx + 2, t, 1.0f);
            }
        }
        if (ps->shanten <= 1) {
            uint8_t uncond[34];

            unconditional_tenpai(ps, uncond);
            for (int t = 0; t < 34; t++) {
                if (uncond[t]) {
                    obs_assign(c, c->idx + 3, t, 1.0f);
                }
            }
        }
        if (ps->riichi_declared[0]) {
            obs_fill_row(c, c->idx + 4, 1.0f);
        }
    }
    c->idx += 5;

    if (cans->can_riichi) {
        obs_fill_row(c, c->idx, 1.0f);
    }
    c->idx += 1;

    if (cans->can_chi_low) {
        obs_fill_row(c, c->idx, 1.0f);
    }
    if (cans->can_chi_mid) {
        obs_fill_row(c, c->idx + 1, 1.0f);
    }
    if (cans->can_chi_high) {
        obs_fill_row(c, c->idx + 2, 1.0f);
    }
    c->idx += 3;

    if (cans->can_pon) {
        obs_fill_row(c, c->idx, 1.0f);
    }
    c->idx += 1;

    if (cans->can_daiminkan) {
        obs_fill_row(c, c->idx, 1.0f);
    }
    c->idx += 1;

    if (cans->can_ankan) {
        for (int i = 0; i < ps->n_ankan_candidates; i++) {
            obs_assign(c, c->idx, ps->ankan_candidates[i], 1.0f);
        }
    }
    c->idx += 1;

    if (cans->can_kakan) {
        for (int i = 0; i < ps->n_kakan_candidates; i++) {
            obs_assign(c, c->idx, ps->kakan_candidates[i], 1.0f);
        }
    }
    c->idx += 1;

    if (cans->can_tsumo_agari || cans->can_ron_agari) {
        obs_fill_row(c, c->idx, 1.0f);
    }
    c->idx += 1;

    if (cans->can_ryukyoku) {
        obs_fill_row(c, c->idx, 1.0f);
    }
    c->idx += 1;

    if (c->version == 4) {
        rp_sp_cand table[RP_SP_MAX_CANDS];
        int n = 0;
        int dair = 0;

        if (rp_sp_tables(ps, table, RP_SP_MAX_CANDS, &n, &dair) == 0) {
            float max_ev = (n > 0) ? table[0].exp_values[0] : 0.f;
            int i, j;

            obs_encode_ev(c, max_ev);
            if (cans->can_discard) {
                for (i = 0; i < n; i++) {
                    int discard_tid = rp_tile_deaka(table[i].tile);
                    int base = c->idx + (table[i].shanten_down ? 34 : 0) +
                               discard_tid;

                    for (j = 0; j < table[i].n_req; j++) {
                        obs_assign(c, base, table[i].req_tiles[j], 1.0f);
                    }
                }
                c->idx += 2 * 34;
                obs_assign(c, c->idx,
                           (uint8_t)rp_sp_max_required_discard(table, n),
                           1.0f);
                c->idx += 2;
            } else {
                c->idx += 2 * 34 + 1;
                for (j = 0; j < table[0].n_req; j++) {
                    obs_assign(c, c->idx, table[0].req_tiles[j], 1.0f);
                }
                c->idx += 1;
            }
            obs_encode_sp_table(c, table, n, cans->can_discard,
                                max_ev < 1.f ? 0.f : 1.f / max_ev);
        } else {
            rp_point p;
            float min_total = 0.f;

            if (rp__ps_agari_points(ps, cans->can_ron_agari, NULL, 0, &p)) {
                min_total = (float)rp_point_tsumo_total(p, ps->oya == 0);
            }
            obs_encode_ev(c, min_total);
            c->idx += 2 * 34 + 2 + 3 * 17;
        }
    }

    return c->idx;
}

int rp_ps_encode(rp_ps *ps, int at_kan_select, float *obs, uint8_t *mask)
{
    obs_ctx c;
    int rows;

    if (ps == NULL || obs == NULL) {
        return RP_ERR_INVALID_ARG;
    }
    rows = obs_rows_for_version(ps->ctx->obs_version);
    if (rows == 0) {
        return rp__fail(ps->ctx, RP_ERR_INVALID_ARG,
                        "unknown obs version %u", ps->ctx->obs_version);
    }

    memset(obs, 0, (size_t)rows * 34 * sizeof(float));
    c.ps = ps;
    c.arr = obs;
    c.rows = rows;
    c.idx = 0;
    c.at_kan_select = at_kan_select;
    c.version = (int)ps->ctx->obs_version;

    int produced = obs_encode_impl(&c);
    if (produced != rows) {
        return rp__fail(ps->ctx, RP_ERR_INTERNAL,
                        "obs layout mismatch: wrote %d rows, expected %d (v%d)",
                        produced, rows, c.version);
    }
    if (mask != NULL) {
        rp_ps_mask(ps, at_kan_select, mask);
    }
    return RP_OK;
}

int rp_ps_encode_obs(rp_ps *ps, int at_kan_select, float *obs, uint8_t *mask)
{
    int rc;

    if (ps == NULL) {
        return RP_ERR_INVALID_ARG;
    }
    pthread_mutex_lock(&ps->ctx->lock);
    rc = rp_ps_encode(ps, at_kan_select, obs, mask);
    pthread_mutex_unlock(&ps->ctx->lock);
    return rc;
}
