/* update.c —— mjai 事件状态机（PlayerState::update 的 C 版）。
 *
 * 一一对应 libriichi/src/state/update.rs。阅读顺序建议：
 *   rp_ps_apply  -> 事件分派
 *   start_kyoku  -> 一局开始时的全面重置
 *   tsumo/dahai  -> 自摸与打牌（最常走的主路径）
 *   chi/pon/kan  -> 鸣牌
 *   witness_tile / move_tile / add_dora_indicator -> 三类副作用
 *
 * 和牌判定（can_tsumo_agari / can_ron_agari）在 M3 接上了
 * agari.c 的 has_yaku；立直后的暗杠合法性用 check_ankan_after_riichi。
 * 注意：自摸/荣和分析用的手牌**包含和牌张**，荣和时这里临时补一张。
 */
#include "agari.h"
#include "internal.h"
#include "rp_internal.h"
#include "shanten.h"

#include <stdio.h>

#define MIN2(a, b) ((a) < (b) ? (a) : (b))

/* ---- 小工具 -------------------------------------------------------- */

/* 绝对座位 -> 相对座位（0 = 自己）。 */
static uint8_t rel(const rp_ps *ps, uint8_t actor)
{
    return (uint8_t)((actor + 4u - ps->player_id) % 4u);
}

static int fail(rp_ps *ps, const char *fmt, const char *arg)
{
    return rp__fail(ps->ctx, RP_ERR_STATE, fmt, arg);
}

static int count_total(const uint8_t *counts, int n)
{
    int s = 0;
    for (int i = 0; i < n; i++) {
        s += counts[i];
    }
    return s;
}

/* 幺九牌种类数（九种九牌判定）。 */
static int yaokyuu_kind_count(const rp_ps *ps)
{
    static const uint8_t yao[13] = {
        0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33
    };
    int n = 0;
    for (int i = 0; i < 13; i++) {
        if (ps->tehai[yao[i]] > 0) {
            n++;
        }
    }
    return n;
}

/* 排位：分数降序，同分按座位顺序（Rust 的 sort_by_key 是稳定排序）。 */
static void update_rank(rp_ps *ps)
{
    int32_t abs_scores[4];
    for (int j = 0; j < 4; j++) {
        abs_scores[j] = ps->scores[(j + 4 - (int)ps->player_id) % 4];
    }
    int order[4] = {0, 1, 2, 3};
    /* 插入排序，保证并列时编号小的在前。 */
    for (int i = 1; i < 4; i++) {
        int v = order[i];
        int j = i - 1;
        while (j >= 0 && abs_scores[order[j]] < abs_scores[v]) {
            order[j + 1] = order[j];
            j--;
        }
        order[j + 1] = v;
    }
    for (int r = 0; r < 4; r++) {
        if (order[r] == (int)ps->player_id) {
            ps->rank = (uint8_t)r;
        }
    }
}

static int pons_contains(const rp_ps *ps, uint8_t tile)
{
    for (int i = 0; i < ps->n_pons; i++) {
        if (ps->pons[i] == tile) {
            return 1;
        }
    }
    return 0;
}

/* ---- 副作用：看牌 / 移动牌 / 宝牌 -------------------------------- */

/* 更新 tiles_seen / doras_seen / akas_seen。 */
static int witness_tile(rp_ps *ps, uint8_t tile)
{
    if (tile >= RP_TILE_UNKNOWN) {
        return fail(ps, "rule violation: attempt to witness an unknown tile%s", "");
    }
    uint8_t id = rp_tile_deaka(tile);
    if (ps->tiles_seen[id] >= 4) {
        return fail(ps, "rule violation: attempt to witness the fifth %s",
                    rp_tile_to_str(tile));
    }
    ps->tiles_seen[id]++;
    ps->doras_seen = (uint8_t)(ps->doras_seen + ps->dora_factor[id]);
    if (rp_tile_is_aka(tile)) {
        ps->akas_seen[tile - RP_TILE_AKA_M] = 1;
        ps->doras_seen++;
    }
    return RP_OK;
}

typedef enum move_type {
    MOVE_TSUMO = 0,     /* 摸进手里 */
    MOVE_DISCARD = 1,   /* 从手里打出 */
    MOVE_FUURO = 2      /* 被吃/碰/杠走 */
} move_type;

/* 更新 tehai / akas_in_hand / doras_owned，不看 tiles_seen。 */
static int move_tile(rp_ps *ps, uint8_t tile, move_type type)
{
    uint8_t id = rp_tile_deaka(tile);
    if (type == MOVE_TSUMO) {
        ps->tehai[id]++;
        ps->doras_owned[0] = (uint8_t)(ps->doras_owned[0] +
                                       ps->dora_factor[id]);
    } else {
        if (ps->tehai[id] == 0) {
            return fail(ps, "rule violation: attempt to consume %s from void",
                        rp_tile_to_str(tile));
        }
        ps->tehai[id]--;
        if (type == MOVE_DISCARD) {
            ps->doras_owned[0] = (uint8_t)(ps->doras_owned[0] -
                                           ps->dora_factor[id]);
        }
    }
    if (rp_tile_is_aka(tile)) {
        uint8_t aka_id = (uint8_t)(tile - RP_TILE_AKA_M);
        if (type == MOVE_TSUMO) {
            ps->akas_in_hand[aka_id] = 1;
            ps->doras_owned[0]++;
        } else if (type == MOVE_DISCARD) {
            ps->akas_in_hand[aka_id] = 0;
            ps->doras_owned[0]--;
        } else {
            ps->akas_in_hand[aka_id] = 0;
        }
    }
    return RP_OK;
}

/* 某一家持有的一张牌是否算宝牌（用于鸣牌后立即记账）。 */
static void update_doras_owned(rp_ps *ps, uint8_t actor_rel, uint8_t tile)
{
    ps->doras_owned[actor_rel] =
        (uint8_t)(ps->doras_owned[actor_rel] +
                  ps->dora_factor[rp_tile_deaka(tile)]);
    if (rp_tile_is_aka(tile)) {
        ps->doras_owned[actor_rel]++;
    }
}

/* 翻一张宝牌指示牌，并重算所有人的宝牌数。 */
static int add_dora_indicator(rp_ps *ps, uint8_t tile)
{
    if (ps->n_dora_indicators >= RP_MAX_DORA) {
        return fail(ps, "too many dora indicators%s", "");
    }
    ps->dora_indicators[ps->n_dora_indicators++] = tile;

    int rc = witness_tile(ps, tile);
    if (rc != RP_OK) {
        return rc;
    }
    uint8_t next = rp_tile_next(tile);
    ps->dora_factor[next]++;

    /* 自己手里的新宝牌 */
    ps->doras_owned[0] = (uint8_t)(ps->doras_owned[0] + ps->tehai[next]);

    /* 四家副露里的新宝牌 */
    for (int i = 0; i < 4; i++) {
        for (int f = 0; f < ps->fuuro_len[i]; f++) {
            for (int k = 0; k < ps->fuuro_overview[i][f].len; k++) {
                if (rp_tile_deaka(ps->fuuro_overview[i][f].tiles[k]) == next) {
                    ps->doras_owned[i]++;
                }
            }
        }
        for (int a = 0; a < ps->ankan_len[i]; a++) {
            if (ps->ankan_overview[i][a] == next) {
                ps->doras_owned[i] = (uint8_t)(ps->doras_owned[i] + 4);
            }
        }
    }

    /* 已经见过的牌里有多少张新宝牌 */
    ps->doras_seen = (uint8_t)(ps->doras_seen + ps->tiles_seen[next]);
    return RP_OK;
}

/* 鸣牌后把两家之间的河位补成空位，保证四家河对齐。 */
static void pad_kawa_for_pon_or_daiminkan(rp_ps *ps, uint8_t abs_actor,
                                          uint8_t abs_target)
{
    uint8_t i = (uint8_t)((abs_target + 1) % 4);
    while (i != abs_actor) {
        uint8_t r = rel(ps, i);
        if (ps->kawa_len[r] < RP_MAX_KAWA) {
            memset(&ps->kawa[r][ps->kawa_len[r]], 0,
                   sizeof(ps->kawa[r][ps->kawa_len[r]]));
            ps->kawa_len[r]++;
        }
        i = (uint8_t)((i + 1) % 4);
    }
}

static void pad_kawa_at_start(rp_ps *ps)
{
    for (uint8_t i = 0; i < ps->oya && i < 4; i++) {
        if (ps->kawa_len[i] < RP_MAX_KAWA) {
            memset(&ps->kawa[i][ps->kawa_len[i]], 0,
                   sizeof(ps->kawa[i][ps->kawa_len[i]]));
            ps->kawa_len[i]++;
        }
    }
}

/* ---- 向听相关 ------------------------------------------------------ */

static void update_shanten(rp_ps *ps)
{
    int8_t s = rp_shanten_calc_all(ps->tehai, ps->tehai_len_div3);
    ps->shanten = s > 0 ? s : 0;
}

/* 摸牌后（3n+2）计算每张牌打出后的向听变化。 */
static void update_shanten_discards(rp_ps *ps)
{
    memset(ps->next_shanten_discards, 0, sizeof(ps->next_shanten_discards));
    memset(ps->keep_shanten_discards, 0, sizeof(ps->keep_shanten_discards));
    ps->has_next_shanten_discard = 0;

    uint8_t tehai[34];
    memcpy(tehai, ps->tehai, sizeof(tehai));
    for (int tid = 0; tid < 34; tid++) {
        if (tehai[tid] == 0) {
            continue;
        }
        tehai[tid]--;
        int8_t after = rp_shanten_calc_all(tehai, ps->tehai_len_div3);
        tehai[tid]++;
        if (after < ps->shanten) {
            ps->next_shanten_discards[tid] = 1;
            ps->has_next_shanten_discard = 1;
        } else if (after == ps->shanten) {
            ps->keep_shanten_discards[tid] = 1;
        }
    }
}

/* 3n+1 时更新听牌与振听。 */
static void update_waits_and_furiten(rp_ps *ps)
{
    ps->at_furiten = 0;
    memset(ps->waits, 0, sizeof(ps->waits));
    if (ps->shanten > 0) {
        return;
    }
    for (int t = 0; t < 34; t++) {
        if (ps->tehai[t] == 4) {
            continue; /* 第五张不能算听牌 */
        }
        uint8_t after[34];
        memcpy(after, ps->tehai, sizeof(after));
        after[t]++;
        if (rp_shanten_calc_all(after, ps->tehai_len_div3) == -1) {
            if (ps->discarded_tiles[t]) {
                ps->at_furiten = 1;
            }
            ps->waits[t] = ps->tiles_seen[t] < 4;
        }
    }
}

/* 吃牌候选（含喰い替え限制）。 */
static void set_can_chi_from_tile(rp_ps *ps, uint8_t tile)
{
    ps->last_cans.can_chi_low = 0;
    ps->last_cans.can_chi_mid = 0;
    ps->last_cans.can_chi_high = 0;

    uint8_t tid = rp_tile_deaka(tile);
    uint8_t literal_num = (uint8_t)(tid % 9 + 1);
    uint8_t after[34];

    /* low：tile 当作最小的一张，例如 45 吃 3 */
    if (literal_num <= 7 && ps->tehai[tid + 1] > 0 &&
        ps->tehai[tid + 2] > 0) {
        memcpy(after, ps->tehai, sizeof(after));
        after[tid] = 0;
        after[tid + 1]--;
        after[tid + 2]--;
        if (literal_num < 7) {
            after[tid + 3] = 0;
        }
        ps->last_cans.can_chi_low = count_total(after, 34) > 0;
    }

    /* mid：tile 夹在中间，例如 46 吃 5 */
    if (literal_num >= 2 && literal_num <= 8 && ps->tehai[tid - 1] > 0 &&
        ps->tehai[tid + 1] > 0) {
        memcpy(after, ps->tehai, sizeof(after));
        after[tid] = 0;
        after[tid - 1]--;
        after[tid + 1]--;
        ps->last_cans.can_chi_mid = count_total(after, 34) > 0;
    }

    /* high：tile 当作最大的一张，例如 12 吃 3 */
    if (literal_num >= 3 && ps->tehai[tid - 2] > 0 &&
        ps->tehai[tid - 1] > 0) {
        memcpy(after, ps->tehai, sizeof(after));
        after[tid] = 0;
        after[tid - 2]--;
        after[tid - 1]--;
        if (literal_num > 3) {
            after[tid - 3] = 0;
        }
        ps->last_cans.can_chi_high = count_total(after, 34) > 0;
    }
}

/* ---- 事件处理 ------------------------------------------------------ */

static int do_start_kyoku(rp_ps *ps, const rp_event *ev)
{
    memset(ps->tehai, 0, sizeof(ps->tehai));
    memset(ps->waits, 0, sizeof(ps->waits));
    memset(ps->dora_factor, 0, sizeof(ps->dora_factor));
    memset(ps->tiles_seen, 0, sizeof(ps->tiles_seen));
    memset(ps->akas_seen, 0, sizeof(ps->akas_seen));
    memset(ps->keep_shanten_discards, 0, sizeof(ps->keep_shanten_discards));
    memset(ps->next_shanten_discards, 0, sizeof(ps->next_shanten_discards));
    memset(ps->forbidden_tiles, 0, sizeof(ps->forbidden_tiles));
    memset(ps->discarded_tiles, 0, sizeof(ps->discarded_tiles));

    ps->bakaze = ev->bakaze;
    ps->honba = ev->honba;
    ps->kyotaku = ev->kyotaku;
    ps->oya = rel(ps, ev->oya);
    /* 自风：从东开始按座次轮转 */
    ps->jikaze = (uint8_t)(27 + (4 - ps->oya) % 4);
    ps->kyoku = (uint8_t)(ev->kyoku - 1);
    if (ps->bakaze == 27) { /* 东场 */
        ps->is_all_last = 0;
    } else if (ps->bakaze == 28) { /* 南场 */
        ps->is_all_last = (ps->kyoku == 3);
    } else {
        ps->is_all_last = 1;
    }

    /* scores.rotate_left(player_id)：把绝对分数转成相对座位 */
    for (int i = 0; i < 4; i++) {
        ps->scores[i] = ev->scores[(i + (int)ps->player_id) % 4];
    }

    ps->n_dora_indicators = 0;
    memset(ps->doras_owned, 0, sizeof(ps->doras_owned));
    ps->doras_seen = 0;
    memset(ps->akas_in_hand, 0, sizeof(ps->akas_in_hand));

    ps->n_ankan_candidates = 0;
    ps->n_kakan_candidates = 0;
    ps->has_chankan_chance = 0;

    ps->at_ippatsu = 0;
    ps->at_rinshan = 0;
    ps->at_furiten = 0;
    ps->to_mark_same_cycle_furiten = 0;

    ps->is_menzen = 1;
    ps->can_w_riichi = 1;
    ps->is_w_riichi = 0;
    ps->n_chis = 0;
    ps->n_pons = 0;
    ps->n_minkans = 0;
    ps->n_ankans = 0;

    ps->kans_on_board = 0;
    ps->tehai_len_div3 = 4;
    ps->has_next_shanten_discard = 0;
    ps->tiles_left = 70;
    ps->at_turn = 0;

    for (int i = 0; i < 4; i++) {
        ps->kawa_len[i] = 0;
        ps->kawa_overview_len[i] = 0;
        ps->fuuro_len[i] = 0;
        ps->ankan_len[i] = 0;
    }
    memset(ps->last_tedashis, 0, sizeof(ps->last_tedashis));
    memset(ps->has_last_tedashi, 0, sizeof(ps->has_last_tedashi));
    memset(ps->riichi_sutehais, 0, sizeof(ps->riichi_sutehais));
    memset(ps->has_riichi_sutehai, 0, sizeof(ps->has_riichi_sutehai));
    ps->intermediate_kan_len = 0;
    ps->has_intermediate_chipon = 0;

    memset(ps->riichi_declared, 0, sizeof(ps->riichi_declared));
    memset(ps->riichi_accepted, 0, sizeof(ps->riichi_accepted));

    ps->last_self_tsumo = -1;
    ps->last_kawa_tile = -1;

    /* 以下顺序不能变：先定排位/宝牌，再摸起手牌，最后算向听。 */
    update_rank(ps);
    int rc = add_dora_indicator(ps, ev->dora_marker);
    if (rc != RP_OK) {
        return rc;
    }
    for (int k = 0; k < 13; k++) {
        uint8_t t = ev->tehais[ps->player_id][k];
        rc = witness_tile(ps, t);
        if (rc != RP_OK) {
            return rc;
        }
        rc = move_tile(ps, t, MOVE_TSUMO);
        if (rc != RP_OK) {
            return rc;
        }
    }
    update_shanten(ps);
    update_waits_and_furiten(ps);
    pad_kawa_at_start(ps);
    return RP_OK;
}


/* 用当前状态构造 AgariCalculator。荣和时手牌里还没有和牌张，需要临时补一张。 */
static int agari_has_yaku(const rp_ps *ps, uint8_t winning, int is_ron)
{
    uint8_t tehai[34];
    rp_agari_calc c;

    memcpy(tehai, ps->tehai, sizeof tehai);
    if (is_ron) {
        tehai[winning]++;
    }

    c.tehai = tehai;
    c.is_menzen = ps->is_menzen;
    c.chis = ps->chis;
    c.n_chis = ps->n_chis;
    c.pons = ps->pons;
    c.n_pons = ps->n_pons;
    c.minkans = ps->minkans;
    c.n_minkans = ps->n_minkans;
    c.ankans = ps->ankans;
    c.n_ankans = ps->n_ankans;
    c.bakaze = ps->bakaze;
    c.jikaze = ps->jikaze;
    c.winning_tile = winning;
    c.is_ron = is_ron;
    return rp_agari_has_yaku(&c);
}

static int do_tsumo(rp_ps *ps, const rp_event *ev)
{
    if (ps->tiles_left == 0) {
        return fail(ps, "rule violation: attempt to tsumo from exhausted yama%s",
                    "");
    }
    ps->tiles_left--;
    if (ev->actor != ps->player_id) {
        return RP_OK;
    }
    ps->at_turn++;

    uint8_t pai = ev->pai;
    ps->last_cans.can_discard = 1;
    ps->last_self_tsumo = (int16_t)pai;
    int rc = witness_tile(ps, pai);
    if (rc != RP_OK) {
        return rc;
    }
    rc = move_tile(ps, pai, MOVE_TSUMO);
    if (rc != RP_OK) {
        return rc;
    }

    if (ps->can_w_riichi) {
        ps->last_cans.can_ryukyoku = yaokyuu_kind_count(ps) >= 9;
    }

    if (!ps->riichi_accepted[0]) {
        /* 3n+2，不更新 shanten 本身 */
        update_shanten_discards(ps);
    }

    uint8_t tid = rp_tile_deaka(pai);
    if (ps->waits[tid]) {
        if (ps->is_menzen || ps->riichi_accepted[0] || ps->tiles_left == 0 ||
            ps->at_rinshan || ps->can_w_riichi) {
            ps->last_cans.can_tsumo_agari = 1;
        } else {
            /* 门清/立直/海底/岭上/天地和之外，必须有役才能自摸。 */
            ps->last_cans.can_tsumo_agari =
                (uint8_t)agari_has_yaku(ps, tid, 0);
        }
    }

    /* 海底牌不能杠 */
    if (ps->tiles_left == 0) {
        return RP_OK;
    }

    if (ps->riichi_accepted[0]) {
        if (ps->kans_on_board < 4) {
            /* 立直后只允许「不改变听牌」的暗杠（Tenhou 规则）。 */
            ps->last_cans.can_ankan = (uint8_t)rp_agari_check_ankan_after_riichi(
                ps->tehai, ps->tehai_len_div3, tid, 0);
            if (ps->last_cans.can_ankan
                && ps->n_ankan_candidates < RP_MAX_KAN_CANDS) {
                ps->ankan_candidates[ps->n_ankan_candidates++] = tid;
            }
        }
        return RP_OK;
    }

    if (ps->kans_on_board < 4) {
        for (int i = 0; i < 34; i++) {
            if (ps->tehai[i] == 0) {
                continue;
            }
            if (ps->tehai[i] == 4) {
                ps->last_cans.can_ankan = 1;
                if (ps->n_ankan_candidates < RP_MAX_KAN_CANDS) {
                    ps->ankan_candidates[ps->n_ankan_candidates++] =
                        (uint8_t)i;
                }
            } else if (pons_contains(ps, (uint8_t)i)) {
                ps->last_cans.can_kakan = 1;
                if (ps->n_kakan_candidates < RP_MAX_KAN_CANDS) {
                    ps->kakan_candidates[ps->n_kakan_candidates++] =
                        (uint8_t)i;
                }
            }
        }
    }

    ps->last_cans.can_riichi =
        (uint8_t)(ps->is_menzen != 0 && ps->tiles_left >= 4 &&
                  ps->scores[0] >= 1000 &&
                  (ps->shanten == 0 ||
                   (ps->shanten == 1 && ps->has_next_shanten_discard)));
    return RP_OK;
}

static int do_dahai(rp_ps *ps, const rp_event *ev)
{
    uint8_t actor_rel = rel(ps, ev->actor);
    uint8_t pai = ev->pai;
    uint8_t tid = rp_tile_deaka(pai);
    int rc;

    if (actor_rel == 0) {
        rc = move_tile(ps, pai, MOVE_DISCARD);
        if (rc != RP_OK) {
            return rc;
        }
    } else {
        rc = witness_tile(ps, pai);
        if (rc != RP_OK) {
            return rc;
        }
    }

    uint8_t is_riichi =
        (uint8_t)(ps->riichi_declared[actor_rel] &&
                  !ps->riichi_accepted[actor_rel]);
    rp_sutehai sutehai;
    sutehai.tile = pai;
    sutehai.is_dora = ps->dora_factor[tid] > 0;
    sutehai.is_tedashi = (uint8_t)(!ev->tsumogiri);
    sutehai.is_riichi = is_riichi;

    /* 把之前鸣牌攒下的 kan / chi_pon 挂到这一张上 */
    if (ps->kawa_len[actor_rel] < RP_MAX_KAWA) {
        rp_kawa_item *item = &ps->kawa[actor_rel][ps->kawa_len[actor_rel]];
        memset(item, 0, sizeof(*item));
        item->present = 1;
        item->has_chipon = ps->has_intermediate_chipon;
        if (item->has_chipon) {
            item->chipon = ps->intermediate_chipon;
        }
        item->kan_len = ps->intermediate_kan_len;
        memcpy(item->kan, ps->intermediate_kan,
               sizeof(item->kan[0]) * item->kan_len);
        item->sutehai = sutehai;
        ps->kawa_len[actor_rel]++;
    }
    ps->intermediate_kan_len = 0;
    ps->has_intermediate_chipon = 0;

    if (ps->kawa_overview_len[actor_rel] < RP_MAX_KAWA) {
        ps->kawa_overview[actor_rel][ps->kawa_overview_len[actor_rel]++] = pai;
    }
    ps->last_kawa_tile = (int16_t)pai;

    if (!ev->tsumogiri) {
        ps->last_tedashis[actor_rel] = sutehai;
        ps->has_last_tedashi[actor_rel] = 1;
    }
    if (is_riichi) {
        ps->riichi_sutehais[actor_rel] = sutehai;
        ps->has_riichi_sutehai[actor_rel] = 1;
    }

    if (actor_rel == 0) {
        memset(ps->forbidden_tiles, 0, sizeof(ps->forbidden_tiles));
        ps->at_rinshan = 0;
        ps->at_ippatsu = 0;
        ps->can_w_riichi = 0;
        ps->discarded_tiles[tid] = 1;

        if (!ps->riichi_accepted[0]) {
            if (ps->next_shanten_discards[tid]) {
                ps->shanten--;
            } else if (!ps->keep_shanten_discards[tid]) {
                update_shanten(ps);
            }
            update_waits_and_furiten(ps);
        } else if (!ps->at_furiten && ps->waits[tid]) {
            ps->at_furiten = 1; /* 立直振听 */
        }
        return RP_OK;
    }

    if (!ps->at_furiten && ps->waits[tid]) {
        if (ps->riichi_accepted[0] || ps->tiles_left == 0) {
            ps->last_cans.can_ron_agari = 1;
        } else {
            /* 立直/河底之外，必须有役才能荣和。 */
            ps->last_cans.can_ron_agari =
                (uint8_t)agari_has_yaku(ps, tid, 1);
        }
        if (ps->last_cans.can_ron_agari) {
            /* 见逃即同巡振听：延后到下一个事件再置位，避免影响本次
             * encode_obs。 */
            ps->to_mark_same_cycle_furiten = 1;
        } else {
            ps->at_furiten = 1;
        }
    }

    if (ps->riichi_accepted[0] || ps->tiles_left == 0) {
        return RP_OK;
    }

    if (actor_rel == 3 && !rp_tile_is_jihai(pai) && ps->tehai_len_div3 > 0) {
        set_can_chi_from_tile(ps, pai);
    }
    ps->last_cans.can_pon = ps->tehai[tid] >= 2;
    ps->last_cans.can_daiminkan =
        (uint8_t)(ps->kans_on_board < 4 && ps->tehai[tid] == 3);
    return RP_OK;
}

static int push_fuuro(rp_ps *ps, uint8_t actor_rel, const uint8_t *tiles,
                      int n)
{
    if (ps->fuuro_len[actor_rel] >= RP_MAX_FURO) {
        return fail(ps, "too many fuuro%s", "");
    }
    rp_set *set = &ps->fuuro_overview[actor_rel][ps->fuuro_len[actor_rel]];
    set->len = (uint8_t)n;
    for (int i = 0; i < n; i++) {
        set->tiles[i] = tiles[i];
    }
    ps->fuuro_len[actor_rel]++;
    return RP_OK;
}

static int do_chi(rp_ps *ps, const rp_event *ev)
{
    uint8_t actor_rel = rel(ps, ev->actor);
    uint8_t full[3] = { ev->consumed[0], ev->consumed[1], ev->pai };
    int rc = push_fuuro(ps, actor_rel, full, 3);
    if (rc != RP_OK) {
        return rc;
    }
    ps->has_intermediate_chipon = 1;
    ps->intermediate_chipon.consumed[0] = ev->consumed[0];
    ps->intermediate_chipon.consumed[1] = ev->consumed[1];
    ps->intermediate_chipon.target = ev->pai;

    if (actor_rel != 0) {
        for (int i = 0; i < 2; i++) {
            rc = witness_tile(ps, ev->consumed[i]);
            if (rc != RP_OK) {
                return rc;
            }
        }
        for (int i = 0; i < 3; i++) {
            update_doras_owned(ps, actor_rel, full[i]);
        }
        ps->can_w_riichi = 0;
        ps->at_ippatsu = 0;
        return RP_OK;
    }

    ps->last_cans.can_discard = 1;
    ps->is_menzen = 0;
    ps->tehai_len_div3--;
    ps->last_self_tsumo = -1;

    update_doras_owned(ps, 0, ev->pai);
    for (int i = 0; i < 2; i++) {
        rc = move_tile(ps, ev->consumed[i], MOVE_FUURO);
        if (rc != RP_OK) {
            return rc;
        }
    }
    uint8_t a = rp_tile_deaka(ev->consumed[0]);
    uint8_t b = rp_tile_deaka(ev->consumed[1]);
    uint8_t mn = MIN2(a, b);
    uint8_t mx = a > b ? a : b;
    uint8_t t = rp_tile_deaka(ev->pai);
    uint8_t low = mn;
    if (t < low) {
        low = t;
    }
    if (ps->n_chis < 4) {
        ps->chis[ps->n_chis++] = low;
    }

    /* 喰い替え禁止：吃进来的牌面若还在手里，以及顺子两端的邻牌 */
    if (ps->tehai[t] > 0) {
        ps->forbidden_tiles[t] = 1;
    }
    if (t < mn) {
        if (mx % 9 < 8) {
            uint8_t bigger = (uint8_t)(mx + 1);
            if (ps->tehai[bigger] > 0) {
                ps->forbidden_tiles[bigger] = 1;
            }
        }
    } else if (t > mx && mn % 9 != 0) {
        uint8_t smaller = (uint8_t)(mn - 1);
        if (ps->tehai[smaller] > 0) {
            ps->forbidden_tiles[smaller] = 1;
        }
    }

    update_shanten(ps);
    update_shanten_discards(ps);
    return RP_OK;
}

static int do_pon(rp_ps *ps, const rp_event *ev)
{
    uint8_t actor_rel = rel(ps, ev->actor);
    uint8_t full[3] = { ev->consumed[0], ev->consumed[1], ev->pai };
    int rc = push_fuuro(ps, actor_rel, full, 3);
    if (rc != RP_OK) {
        return rc;
    }
    ps->has_intermediate_chipon = 1;
    ps->intermediate_chipon.consumed[0] = ev->consumed[0];
    ps->intermediate_chipon.consumed[1] = ev->consumed[1];
    ps->intermediate_chipon.target = ev->pai;
    pad_kawa_for_pon_or_daiminkan(ps, ev->actor, ev->target);

    if (actor_rel != 0) {
        for (int i = 0; i < 2; i++) {
            rc = witness_tile(ps, ev->consumed[i]);
            if (rc != RP_OK) {
                return rc;
            }
        }
        for (int i = 0; i < 3; i++) {
            update_doras_owned(ps, actor_rel, full[i]);
        }
        ps->can_w_riichi = 0;
        ps->at_ippatsu = 0;
        return RP_OK;
    }

    ps->last_cans.can_discard = 1;
    ps->is_menzen = 0;
    ps->tehai_len_div3--;
    ps->last_self_tsumo = -1;

    update_doras_owned(ps, 0, ev->pai);
    for (int i = 0; i < 2; i++) {
        rc = move_tile(ps, ev->consumed[i], MOVE_FUURO);
        if (rc != RP_OK) {
            return rc;
        }
    }
    if (ps->n_pons < 4) {
        ps->pons[ps->n_pons++] = rp_tile_deaka(ev->pai);
    }
    uint8_t t = rp_tile_deaka(ev->pai);
    if (ps->tehai[t] > 0) {
        ps->forbidden_tiles[t] = 1;
    }

    update_shanten(ps);
    update_shanten_discards(ps);
    return RP_OK;
}

/* Rust 侧 intermediate_kan 是 Vec，多个杠（例如先大明杠再加杠）
 * 会依次累积，然后整体挂到「下一个打出的牌」的 kawa 项上。 */
static void push_intermediate_kan(rp_ps *ps, uint8_t tile)
{
    if (ps->intermediate_kan_len < (uint8_t)sizeof(ps->intermediate_kan)) {
        ps->intermediate_kan[ps->intermediate_kan_len++] = tile;
    }
}

static int do_daiminkan(rp_ps *ps, const rp_event *ev)
{
    uint8_t actor_rel = rel(ps, ev->actor);
    uint8_t full[4] = { ev->consumed[0], ev->consumed[1], ev->consumed[2],
                        ev->pai };
    int rc = push_fuuro(ps, actor_rel, full, 4);
    if (rc != RP_OK) {
        return rc;
    }
    /* 明杠记录在「下一张打出的牌」的 kawa 项里。 */
    push_intermediate_kan(ps, ev->pai);
    pad_kawa_for_pon_or_daiminkan(ps, ev->actor, ev->target);
    ps->kans_on_board++;

    if (actor_rel != 0) {
        for (int i = 0; i < 3; i++) {
            rc = witness_tile(ps, ev->consumed[i]);
            if (rc != RP_OK) {
                return rc;
            }
        }
        for (int i = 0; i < 4; i++) {
            update_doras_owned(ps, actor_rel, full[i]);
        }
        ps->can_w_riichi = 0;
        ps->at_ippatsu = 0;
        return RP_OK;
    }

    ps->at_rinshan = 1;
    ps->is_menzen = 0;
    ps->tehai_len_div3--;

    update_doras_owned(ps, 0, ev->pai);
    for (int i = 0; i < 3; i++) {
        rc = move_tile(ps, ev->consumed[i], MOVE_FUURO);
        if (rc != RP_OK) {
            return rc;
        }
    }
    if (ps->n_minkans < 4) {
        ps->minkans[ps->n_minkans++] = rp_tile_deaka(ev->pai);
    }

    update_shanten(ps);
    update_waits_and_furiten(ps);
    return RP_OK;
}

static int do_kakan(rp_ps *ps, const rp_event *ev)
{
    uint8_t actor_rel = rel(ps, ev->actor);
    uint8_t t = rp_tile_deaka(ev->pai);
    int rc;

    /* 找到对应碰牌，补进第 4 张 */
    for (int f = 0; f < ps->fuuro_len[actor_rel]; f++) {
        rp_set *set = &ps->fuuro_overview[actor_rel][f];
        if (set->len > 0 && rp_tile_deaka(set->tiles[0]) == t) {
            if (set->len < RP_MAX_FURO_TILES) {
                set->tiles[set->len++] = ev->pai;
            }
            break;
        }
    }
    push_intermediate_kan(ps, ev->pai);
    ps->kans_on_board++;

    if (actor_rel != 0) {
        rc = witness_tile(ps, ev->pai);
        if (rc != RP_OK) {
            return rc;
        }
        update_doras_owned(ps, actor_rel, ev->pai);
        ps->last_kawa_tile = (int16_t)ev->pai; /* 抢杠时的和牌张 */

        if (!ps->at_furiten && ps->waits[t]) {
            /* 枪杠：与 Rust 一致，这里不判役（can_ron_agari 仅表示
             * 「有和牌张」，真正的点数与役在 agari_points 里算）。 */
            ps->last_cans.can_ron_agari = 1;
            ps->to_mark_same_cycle_furiten = 1;
            ps->has_chankan_chance = 1;
        } else {
            ps->at_ippatsu = 0;
        }
        return RP_OK;
    }

    ps->at_rinshan = 1;
    rc = move_tile(ps, ev->pai, MOVE_FUURO);
    if (rc != RP_OK) {
        return rc;
    }
    /* 从碰里升级成明杠 */
    for (int i = 0; i < ps->n_pons; i++) {
        if (ps->pons[i] == t) {
            for (int j = i; j + 1 < ps->n_pons; j++) {
                ps->pons[j] = ps->pons[j + 1];
            }
            ps->n_pons--;
            break;
        }
    }
    if (ps->n_minkans < 4) {
        ps->minkans[ps->n_minkans++] = t;
    }

    if (ps->next_shanten_discards[t]) {
        ps->shanten--;
    } else if (!ps->keep_shanten_discards[t]) {
        update_shanten(ps);
    }
    update_waits_and_furiten(ps);
    return RP_OK;
}

static int do_ankan(rp_ps *ps, const rp_event *ev)
{
    uint8_t actor_rel = rel(ps, ev->actor);
    uint8_t tile = rp_tile_deaka(ev->consumed[0]);
    int rc;

    if (ps->ankan_len[actor_rel] < 4) {
        ps->ankan_overview[actor_rel][ps->ankan_len[actor_rel]++] = tile;
    }
    push_intermediate_kan(ps, tile);
    ps->kans_on_board++;

    ps->can_w_riichi = 0;
    ps->at_ippatsu = 0;

    if (actor_rel != 0) {
        for (int i = 0; i < ev->n_consumed && i < 4; i++) {
            rc = witness_tile(ps, ev->consumed[i]);
            if (rc != RP_OK) {
                return rc;
            }
            update_doras_owned(ps, actor_rel, ev->consumed[i]);
        }
        return RP_OK;
    }

    ps->at_rinshan = 1;
    ps->tehai_len_div3--;
    for (int i = 0; i < ev->n_consumed && i < 4; i++) {
        rc = move_tile(ps, ev->consumed[i], MOVE_FUURO);
        if (rc != RP_OK) {
            return rc;
        }
    }
    if (ps->n_ankans < 4) {
        ps->ankans[ps->n_ankans++] = tile;
    }

    if (!ps->riichi_accepted[0]) {
        update_shanten(ps);
        update_waits_and_furiten(ps);
    }
    return RP_OK;
}

static void do_reach(rp_ps *ps, const rp_event *ev)
{
    uint8_t actor_rel = rel(ps, ev->actor);
    ps->riichi_declared[actor_rel] = 1;
    if (actor_rel == 0) {
        /* 立直宣言牌打出前还能摸切，因此记下可W立直状态。 */
        ps->is_w_riichi = ps->can_w_riichi;
        ps->last_cans.can_discard = 1;
    }
}

static void do_reach_accepted(rp_ps *ps, const rp_event *ev)
{
    uint8_t actor_rel = rel(ps, ev->actor);
    ps->riichi_accepted[actor_rel] = 1;
    ps->scores[actor_rel] -= 1000;
    ps->kyotaku++;
    update_rank(ps);
    if (actor_rel == 0) {
        ps->at_ippatsu = 1;
    }
}

static int check_cans_active(const rp_cans *c)
{
    return c->can_discard || c->can_chi_low || c->can_chi_mid ||
           c->can_chi_high || c->can_pon || c->can_daiminkan ||
           c->can_kakan || c->can_ankan || c->can_riichi ||
           c->can_tsumo_agari || c->can_ron_agari || c->can_ryukyoku;
}

/* ---- 入口 ---------------------------------------------------------- */

int rp_ps_apply(rp_ps *ps, const rp_event *ev, rp_cans *cans)
{
    if (ps == NULL || ev == NULL) {
        return RP_ERR_INVALID_ARG;
    }

    memset(&ps->last_cans, 0, sizeof(ps->last_cans));
    ps->last_cans.target_actor =
        (ev->actor != 0xff) ? ev->actor : ps->player_id;
    ps->n_ankan_candidates = 0;
    ps->n_kakan_candidates = 0;

    if (ps->to_mark_same_cycle_furiten) {
        ps->to_mark_same_cycle_furiten = 0;
        ps->at_furiten = 1;
    }
    if (ps->has_chankan_chance) {
        ps->has_chankan_chance = 0;
        ps->at_ippatsu = 0;
    }

    int rc = RP_OK;
    switch (ev->type) {
    case RP_EV_START_KYOKU:
        rc = do_start_kyoku(ps, ev);
        break;
    case RP_EV_TSUMO:
        rc = do_tsumo(ps, ev);
        break;
    case RP_EV_DAHAI:
        rc = do_dahai(ps, ev);
        break;
    case RP_EV_CHI:
        rc = do_chi(ps, ev);
        break;
    case RP_EV_PON:
        rc = do_pon(ps, ev);
        break;
    case RP_EV_DAIMINKAN:
        rc = do_daiminkan(ps, ev);
        break;
    case RP_EV_KAKAN:
        rc = do_kakan(ps, ev);
        break;
    case RP_EV_ANKAN:
        rc = do_ankan(ps, ev);
        break;
    case RP_EV_DORA:
        rc = add_dora_indicator(ps, ev->dora_marker);
        break;
    case RP_EV_REACH:
        do_reach(ps, ev);
        break;
    case RP_EV_REACH_ACCEPTED:
        do_reach_accepted(ps, ev);
        break;
    default:
        /* hora / ryukyoku / end_kyoku / end_game / none：不改状态 */
        break;
    }

    if (cans != NULL) {
        *cans = ps->last_cans;
    }
    return rc;
}

/* 供差分工具判断「这条记录是否本来就有可行动作」。 */
int rp_cans_active(const rp_cans *c)
{
    return check_cans_active(c);
}

/* ---- 快照构造（截图/标注工具用）----------------------------------- */

static uint8_t snap_dora_count(const rp_ps *ps, uint8_t tile)
{
    uint8_t d = ps->dora_factor[rp_tile_deaka(tile)];
    if (rp_tile_is_aka(tile)) {
        d++;
    }
    return d;
}

static void snap_recompute_doras(rp_ps *ps, const rp_snapshot *s)
{
    memset(ps->doras_owned, 0, sizeof(ps->doras_owned));
    for (int i = 0; i < 34; i++) {
        ps->doras_owned[0] = (uint8_t)(ps->doras_owned[0] + s->hand[i] * ps->dora_factor[i]);
    }
    ps->doras_owned[0] = (uint8_t)(ps->doras_owned[0] + s->hand_aka[0] + s->hand_aka[1] + s->hand_aka[2]);
    for (int p = 0; p < 4; p++) {
        for (int m = 0; m < s->n_melds[p] && m < 4; m++) {
            for (int k = 0; k < s->melds[p][m].len && k < 4; k++) {
                ps->doras_owned[p] = (uint8_t)(ps->doras_owned[p] + snap_dora_count(ps, s->melds[p][m].tiles[k]));
            }
        }
    }
}

static int snap_fill_melds(rp_ps *ps, const rp_snapshot *s)
{
    for (int p = 0; p < 4; p++) {
        for (int m = 0; m < s->n_melds[p] && m < 4; m++) {
            const rp_snap_meld *sm = &s->melds[p][m];
            rp_set *set = &ps->fuuro_overview[p][ps->fuuro_len[p]];
            set->len = sm->len;
            if (sm->len < 3 || sm->len > 4) {
                return RP_ERR_INVALID_ARG;
            }
            for (int k = 0; k < sm->len; k++) {
                set->tiles[k] = sm->tiles[k];
                ps->tiles_seen[rp_tile_deaka(sm->tiles[k])]++;
            }
            ps->fuuro_len[p]++;

            uint8_t t0 = rp_tile_deaka(sm->tiles[0]);
            if (sm->type == 0 && ps->n_chis < 4) {
                uint8_t a = rp_tile_deaka(sm->tiles[0]);
                uint8_t b = rp_tile_deaka(sm->tiles[1]);
                uint8_t c = rp_tile_deaka(sm->tiles[2]);
                uint8_t low = a < b ? (a < c ? a : c) : (b < c ? b : c);
                ps->chis[ps->n_chis++] = low;
            } else if (sm->type == 1 && ps->n_pons < 4) {
                ps->pons[ps->n_pons++] = t0;
            } else if ((sm->type == 2 || sm->type == 4) && ps->n_minkans < 4) {
                ps->minkans[ps->n_minkans++] = t0;
            } else if (sm->type == 3 && ps->n_ankans < 4) {
                ps->ankans[ps->n_ankans++] = t0;
                ps->ankan_overview[p][ps->ankan_len[p]++] = t0;
            }
            if (p == 0 && sm->type != 3) {
                ps->is_menzen = 0;
            }
        }
    }
    ps->tehai_len_div3 = (uint8_t)(4 - s->n_melds[0]);
    return RP_OK;
}

static void snap_fill_kawa(rp_ps *ps, const rp_snapshot *s)
{
    for (int p = 0; p < 4; p++) {
        for (int i = 0; i < s->n_kawa[p] && i < RP_MAX_KAWA; i++) {
            const rp_snap_kawa *sk = &s->kawa[p][i];
            rp_kawa_item *k = &ps->kawa[p][i];
            memset(k, 0, sizeof(*k));
            if (sk->tile == 0xff) {
                continue; /* 开局补位的空位 */
            }
            k->present = 1;
            k->sutehai.tile = sk->tile;
            k->sutehai.is_tedashi = (uint8_t)(!sk->tsumogiri);
            k->sutehai.is_riichi = sk->riichi;
            k->sutehai.is_dora = (uint8_t)(!rp_tile_is_aka(sk->tile) &&
                                           ps->dora_factor[rp_tile_deaka(sk->tile)] > 0);
            if (sk->called) {
                k->has_chipon = 1;
                k->chipon.target = sk->tile;
                k->chipon.consumed[0] = sk->consumed[0];
                k->chipon.consumed[1] = sk->consumed[1];
            }
            if (sk->kan_len) {
                k->kan_len = sk->kan_len;
                for (int j = 0; j < sk->kan_len && j < 4; j++) {
                    k->kan[j] = sk->kan[j];
                }
            }
            ps->kawa_overview[p][ps->kawa_overview_len[p]++] = sk->tile;
            if (!sk->tsumogiri) {
                ps->last_tedashis[p] = k->sutehai;
                ps->has_last_tedashi[p] = 1;
            }
            if (sk->riichi) {
                ps->riichi_sutehais[p] = k->sutehai;
                ps->has_riichi_sutehai[p] = 1;
            }
            ps->tiles_seen[rp_tile_deaka(sk->tile)]++;
            ps->doras_seen = (uint8_t)(ps->doras_seen + ps->dora_factor[rp_tile_deaka(sk->tile)]);
            if (rp_tile_is_aka(sk->tile)) {
                ps->akas_seen[sk->tile - RP_TILE_AKA_M] = 1;
            }
            if (p == 0) {
                ps->discarded_tiles[rp_tile_deaka(sk->tile)] = 1;
            }
        }
        ps->kawa_len[p] = (uint8_t)(s->n_kawa[p] < RP_MAX_KAWA ? s->n_kawa[p] : RP_MAX_KAWA);
    }
}

static void snap_compute_cans(rp_ps *ps, const rp_snapshot *s, int is_ron_turn)
{
    rp_cans *c = &ps->last_cans;
    memset(c, 0, sizeof(*c));

    ps->n_ankan_candidates = 0;
    ps->n_kakan_candidates = 0;
    for (int t = 0; t < 34; t++) {
        if (ps->tehai[t] == 4 && ps->n_ankan_candidates < RP_MAX_KAN_CANDS) {
            ps->ankan_candidates[ps->n_ankan_candidates++] = (uint8_t)t;
        }
        if (ps->tehai[t] > 0 && pons_contains(ps, (uint8_t)t) &&
            ps->n_kakan_candidates < RP_MAX_KAN_CANDS) {
            ps->kakan_candidates[ps->n_kakan_candidates++] = (uint8_t)t;
        }
    }

    if (s->phase == 0 || s->phase == 1) {
        c->can_discard = 1;
        if (s->phase == 0 && ps->is_menzen && !ps->riichi_accepted[0] &&
            !ps->riichi_declared[0] && ps->scores[0] >= 1000 && ps->tiles_left >= 4 &&
            (ps->shanten == 0 || (ps->shanten == 1 && ps->has_next_shanten_discard))) {
            c->can_riichi = 1;
        }
        if (s->phase == 0 && s->last_tsumo != 0xff && ps->waits[rp_tile_deaka(s->last_tsumo)]) {
            if (ps->is_menzen || ps->riichi_accepted[0] || ps->tiles_left == 0 ||
                ps->at_rinshan || ps->can_w_riichi) {
                c->can_tsumo_agari = 1;
            } else {
                c->can_tsumo_agari = (uint8_t)agari_has_yaku(ps, rp_tile_deaka(s->last_tsumo), 0);
            }
        }
        if (s->phase == 0 && ps->can_w_riichi && yaokyuu_kind_count(ps) >= 9) {
            c->can_ryukyoku = 1;
        }
    }
    if (s->phase == 2) {
        c->can_ankan = (uint8_t)(ps->n_ankan_candidates > 0);
        c->can_kakan = (uint8_t)(ps->n_kakan_candidates > 0);
    }
    if (s->phase == 3 && is_ron_turn && s->last_discard != 0xff) {
        uint8_t tile = s->last_discard;
        uint8_t tid = rp_tile_deaka(tile);
        ps->last_kawa_tile = (int16_t)tile;
        c->target_actor = s->last_discard_seat;
        c->can_ron_agari = (uint8_t)agari_has_yaku(ps, tid, 1);
        /* 吃只能使用上家（相对座位 3）打出的牌；碰/杠/和不受座位限制。 */
        if (s->last_discard_seat == 3) {
            set_can_chi_from_tile(ps, tile);
        }
        c->can_pon = (uint8_t)(ps->tehai[tid] >= 2);
        c->can_daiminkan = (uint8_t)(ps->tehai[tid] >= 3);
    }
}

int rp_ps_from_snapshot(rp_ps *ps, const rp_snapshot *s, rp_cans *cans)
{
    if (!ps || !s) {
        return RP_ERR_INVALID_ARG;
    }
    rp_ps_reset(ps);

    ps->bakaze = s->bakaze;
    ps->jikaze = s->jikaze;
    ps->kyoku = (uint8_t)(s->kyoku ? s->kyoku - 1 : 0);
    ps->honba = s->honba;
    ps->kyotaku = s->kyotaku;
    ps->oya = (uint8_t)((4 - ((int)s->jikaze - 27)) % 4);
    ps->is_all_last = (uint8_t)(s->bakaze == 28 && ps->kyoku == 3);
    memcpy(ps->scores, s->scores, sizeof(ps->scores));
    update_rank(ps);

    ps->is_menzen = 1;
    memcpy(ps->tehai, s->hand, sizeof(ps->tehai));
    memcpy(ps->akas_in_hand, s->hand_aka, sizeof(ps->akas_in_hand));
    ps->tehai_len_div3 = (uint8_t)(4 - s->n_melds[0]);
    for (int i = 0; i < 34; i++) {
        if (ps->tehai[i]) {
            ps->tiles_seen[i] = (uint8_t)(ps->tiles_seen[i] + ps->tehai[i]);
        }
    }
    if (s->hand_aka[0]) ps->akas_seen[0] = 1;
    if (s->hand_aka[1]) ps->akas_seen[1] = 1;
    if (s->hand_aka[2]) ps->akas_seen[2] = 1;

    int rc = snap_fill_melds(ps, s);
    if (rc != RP_OK) {
        return rc;
    }

    /* 宝牌指示牌：最后再翻，这样 doras_owned 能一次算对；这里先只记 factor。 */
    for (int i = 0; i < s->n_dora && i < RP_MAX_DORA; i++) {
        uint8_t tile = s->dora[i];
        ps->dora_indicators[ps->n_dora_indicators++] = tile;
        ps->tiles_seen[rp_tile_deaka(tile)]++;
        ps->dora_factor[rp_tile_next(tile)]++;
    }

    snap_fill_kawa(ps, s);
    snap_recompute_doras(ps, s);

    /* doras_seen 与 witness_tile 的累计语义一致：所有已见牌里的宝牌数 + 赤。 */
    int doras_seen = 0;
    for (int i = 0; i < 34; i++) {
        doras_seen += (int)ps->tiles_seen[i] * (int)ps->dora_factor[i];
    }
    for (int i = 0; i < 3; i++) {
        doras_seen += ps->akas_seen[i];
    }
    ps->doras_seen = s->doras_seen;
    (void)doras_seen;

    ps->tiles_left = s->wall_left;
    ps->last_self_tsumo = (s->last_tsumo == 0xff) ? -1 : (int16_t)s->last_tsumo;
    ps->at_ippatsu = s->ippatsu;
    for (int p = 0; p < 4; p++) {
        ps->riichi_declared[p] = s->riichi[p];
        ps->riichi_accepted[p] = s->riichi_accepted[p] || s->riichi[p];
    }
    if (s->riichi[0]) {
        ps->can_w_riichi = 0;
        ps->is_w_riichi = 1;
    }
    {
        /* can_w_riichi 只在“本局自己还没打过牌、且全场无副露、自己未立直”时为真
         * （等价于脚本/日志里还可能有双立直/天和的阶段）。 */
        int nmelds = 0;
        for (int p = 0; p < 4; p++) {
            nmelds += s->n_melds[p];
        }
        ps->can_w_riichi = (uint8_t)(nmelds == 0 && ps->kawa_len[0] == 0 &&
                                     !ps->riichi_accepted[0] && !ps->riichi_declared[0]);
    }

    /* 向听/听牌/振听：打牌阶段是 3n+2，先按 3n+1 算听牌，再算切牌候选。 */
    if (s->phase == 0 && s->last_tsumo != 0xff) {
        uint8_t tid = rp_tile_deaka(s->last_tsumo);
        if (ps->tehai[tid] > 0) {
            ps->tehai[tid]--;
            update_shanten(ps);
            update_waits_and_furiten(ps);
            ps->tehai[tid]++;
        }
        update_shanten_discards(ps);
        if (ps->riichi_accepted[0]) {
            memset(ps->next_shanten_discards, 0, sizeof(ps->next_shanten_discards));
            memset(ps->keep_shanten_discards, 0, sizeof(ps->keep_shanten_discards));
        }
    } else {
        update_shanten(ps);
        update_shanten_discards(ps);
        update_waits_and_furiten(ps);
    }

    /* 快照里保存的切牌辅助位是冻结值（立直后不再更新），最后覆盖回去。 */
    memcpy(ps->keep_shanten_discards, s->keep_discards, 34);
    memcpy(ps->next_shanten_discards, s->next_discards, 34);
    snap_compute_cans(ps, s, s->phase == 3);
    if (cans) {
        *cans = ps->last_cans;
    }
    return RP_OK;
}

int rp_ps_to_snapshot(const rp_ps *ps, rp_snapshot *s)
{
    if (!ps || !s) {
        return RP_ERR_INVALID_ARG;
    }
    memset(s, 0, sizeof(*s));
    s->bakaze = ps->bakaze;
    s->jikaze = ps->jikaze;
    s->kyoku = (uint8_t)(ps->kyoku + 1);
    s->honba = ps->honba;
    s->kyotaku = ps->kyotaku;
    memcpy(s->scores, ps->scores, sizeof(s->scores));
    memcpy(s->hand, ps->tehai, sizeof(s->hand));
    memcpy(s->hand_aka, ps->akas_in_hand, sizeof(s->hand_aka));
    for (int p = 0; p < 4; p++) {
        s->n_melds[p] = ps->fuuro_len[p];
        for (int m = 0; m < ps->fuuro_len[p] && m < 4; m++) {
            rp_snap_meld *sm = &s->melds[p][m];
            sm->len = ps->fuuro_overview[p][m].len;
            sm->from = 0xff;
            const uint8_t *t = ps->fuuro_overview[p][m].tiles;
            for (int k = 0; k < sm->len; k++) {
                sm->tiles[k] = t[k];
            }
            if (sm->len == 3) {
                sm->type = (uint8_t)(rp_tile_deaka(t[0]) == rp_tile_deaka(t[1]) &&
                                     rp_tile_deaka(t[1]) == rp_tile_deaka(t[2]) ? 1 : 0);
            } else {
                sm->type = (uint8_t)(rp_tile_deaka(t[0]) == rp_tile_deaka(t[1]) ? 3 : 2);
            }
        }
        for (int a = 0; a < ps->ankan_len[p] && s->n_melds[p] < 4; a++) {
            rp_snap_meld *sm = &s->melds[p][s->n_melds[p]++];
            sm->type = 3;
            sm->len = 4;
            sm->from = 0xff;
            for (int k = 0; k < 4; k++) {
                sm->tiles[k] = ps->ankan_overview[p][a];
            }
        }
        s->n_kawa[p] = ps->kawa_len[p];
        for (int i = 0; i < ps->kawa_len[p] && i < 40; i++) {
            const rp_kawa_item *k = &ps->kawa[p][i];
            rp_snap_kawa *sk = &s->kawa[p][i];
            if (!k->present) {
                sk->tile = 0xff;
                continue;
            }
            sk->tile = k->sutehai.tile;
            sk->tsumogiri = (uint8_t)(!k->sutehai.is_tedashi);
            sk->riichi = k->sutehai.is_riichi;
            sk->called = k->has_chipon;
            sk->consumed[0] = k->chipon.consumed[0];
            sk->consumed[1] = k->chipon.consumed[1];
            sk->kan_len = k->kan_len;
            for (int j = 0; j < k->kan_len && j < 4; j++) {
                sk->kan[j] = k->kan[j];
            }
        }
    }
    s->n_dora = ps->n_dora_indicators;
    for (int i = 0; i < ps->n_dora_indicators; i++) {
        s->dora[i] = ps->dora_indicators[i];
    }
    s->wall_left = ps->tiles_left;
    s->phase = 0;
    s->last_tsumo = (uint8_t)(ps->last_self_tsumo < 0 ? 0xff : ps->last_self_tsumo);
    s->last_discard = (uint8_t)(ps->last_kawa_tile < 0 ? 0xff : ps->last_kawa_tile);
    s->last_discard_seat = ps->last_cans.target_actor;
    s->ippatsu = ps->at_ippatsu;
    for (int p = 0; p < 4; p++) {
        s->riichi[p] = ps->riichi_declared[p];
        s->riichi_accepted[p] = ps->riichi_accepted[p];
    }
    s->doras_seen = ps->doras_seen;
    memcpy(s->keep_discards, ps->keep_shanten_discards, 34);
    memcpy(s->next_discards, ps->next_shanten_discards, 34);
    s->ippatsu = ps->at_ippatsu;
    return RP_OK;
}
