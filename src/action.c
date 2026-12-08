/* action.c —— 动作下标（0..45）到 mjai 事件的映射。
 *
 * 这段逻辑原来在 tools/selfplay.c 里（ONNX 策略用），现在抽出来给
 * session（RL 向量环境）和 selfplay 共用。语义必须与 Rust
 * libriichi/src/agent/mortal.rs 的 get_reaction 完全一致：
 *
 *   0..36  弃牌（34..36 是赤五）
 *   37     立直
 *   38..40 吃（低/中/高）
 *   41     碰
 *   42     杠：优先大明杠；否则按 kan_tile 在暗杠/加杠候选里匹配
 *   43     和
 *   44     九种九牌
 *   45     pass（不产生事件）
 */
#include "arena.h"
#include "internal.h"

/* 普通 5 -> 赤 5；其它牌原样返回。 */
static uint8_t tile_akaize(uint8_t t)
{
    if (t < 27 && t % 9 == 4) {
        return (uint8_t)(34 + t / 9);
    }
    return t;
}

/* 吃：consumed 的赤五规则与 mortal.rs 一致。成功返回 1。 */
static int pick_chi(const rp_decision *d, rp_reaction *r, int kind)
{
    uint8_t pai = (uint8_t)d->last_kawa_tile;
    uint8_t base = rp_tile_deaka(pai);
    uint8_t first, last;
    int can_aka = 0;

    /* 字牌不能吃；赤五（34..36）按 deaka 后的数牌处理。 */
    if (base >= 27) {
        return 0;
    }
    memset(&r->ev, 0, sizeof(r->ev));
    r->ev.pai = pai;
    if (kind == 0) { /* low: pai 是顺子最大的那张 */
        uint8_t num = (uint8_t)(base % 9);
        first = rp_tile_next(base);
        can_aka = (num == 2 || num == 3) ? d->akas_in_hand[base / 9] : 0;
        r->ev.consumed[0] = can_aka ? tile_akaize(first) : first;
        r->ev.consumed[1] = can_aka ? tile_akaize(rp_tile_next(first))
                                    : rp_tile_next(first);
    } else if (kind == 1) { /* mid: pai 在中间 */
        uint8_t num = (uint8_t)(base % 9);
        can_aka = (num == 3 || num == 5) ? d->akas_in_hand[base / 9] : 0;
        r->ev.consumed[0] =
            can_aka ? tile_akaize(rp_tile_prev(base)) : rp_tile_prev(base);
        r->ev.consumed[1] =
            can_aka ? tile_akaize(rp_tile_next(base)) : rp_tile_next(base);
    } else { /* high: pai 是最小的那张 */
        uint8_t num = (uint8_t)(base % 9);
        last = rp_tile_prev(base);
        can_aka = (num == 5 || num == 6) ? d->akas_in_hand[base / 9] : 0;
        r->ev.consumed[0] =
            can_aka ? tile_akaize(rp_tile_prev(last)) : rp_tile_prev(last);
        r->ev.consumed[1] = can_aka ? tile_akaize(last) : last;
    }
    r->ev.type = RP_EV_CHI;
    r->ev.actor = (uint8_t)d->seat;
    r->ev.target = d->cans.target_actor;
    r->ev.n_consumed = 2;
    return 1;
}

int rp_action_to_event(const rp_decision *d, int action, int kan_tile,
                       rp_event *out)
{
    rp_reaction tmp;
    uint8_t pai;

    memset(&tmp, 0, sizeof(tmp));
    tmp.seat = d->seat;
    tmp.ev.type = RP_EV_NONE;
    tmp.ev.actor = 0xff;
    tmp.ev.target = 0xff;
    tmp.ev.pai = 0xff;

    if (action >= 0 && action <= 36) {
        if (!d->cans.can_discard) {
            *out = tmp.ev;
            return 0;
        }
        pai = (uint8_t)action;
        tmp.ev.type = RP_EV_DAHAI;
        tmp.ev.actor = (uint8_t)d->seat;
        tmp.ev.pai = pai;
        tmp.ev.tsumogiri = (action == d->last_self_tsumo);
        *out = tmp.ev;
        return 1;
    }
    if (action == 37) {
        if (!d->cans.can_riichi) {
            *out = tmp.ev;
            return 0;
        }
        tmp.ev.type = RP_EV_REACH;
        tmp.ev.actor = (uint8_t)d->seat;
        *out = tmp.ev;
        return 1;
    }
    if (action >= 38 && action <= 40) {
        int kind = action - 38;
        int ok = kind == 0 ? d->cans.can_chi_low
                 : kind == 1 ? d->cans.can_chi_mid
                             : d->cans.can_chi_high;
        if (!ok || !pick_chi(d, &tmp, kind)) {
            *out = tmp.ev;
            return 0;
        }
        *out = tmp.ev;
        return 1;
    }
    if (action == 41) {
        if (!d->cans.can_pon || d->last_kawa_tile < 0) {
            *out = tmp.ev;
            return 0;
        }
        pai = (uint8_t)d->last_kawa_tile;
        tmp.ev.type = RP_EV_PON;
        tmp.ev.actor = (uint8_t)d->seat;
        tmp.ev.target = d->cans.target_actor;
        tmp.ev.pai = pai;
        tmp.ev.n_consumed = 2;
        if (pai < 27 && pai % 9 == 4 && d->akas_in_hand[pai / 9]) {
            tmp.ev.consumed[0] = tile_akaize(pai);
            tmp.ev.consumed[1] = rp_tile_deaka(pai);
        } else {
            tmp.ev.consumed[0] = rp_tile_deaka(pai);
            tmp.ev.consumed[1] = rp_tile_deaka(pai);
        }
        *out = tmp.ev;
        return 1;
    }
    if (action == 42) {
        int k;
        if (d->last_kawa_tile >= 0 && d->cans.can_daiminkan) {
            pai = (uint8_t)d->last_kawa_tile;
            tmp.ev.type = RP_EV_DAIMINKAN;
            tmp.ev.actor = (uint8_t)d->seat;
            tmp.ev.target = d->cans.target_actor;
            tmp.ev.pai = pai;
            tmp.ev.n_consumed = 3;
            if (rp_tile_is_aka(pai)) {
                tmp.ev.consumed[0] = rp_tile_deaka(pai);
                tmp.ev.consumed[1] = rp_tile_deaka(pai);
                tmp.ev.consumed[2] = rp_tile_deaka(pai);
            } else {
                tmp.ev.consumed[0] = tile_akaize(pai);
                tmp.ev.consumed[1] = pai;
                tmp.ev.consumed[2] = pai;
            }
            *out = tmp.ev;
            return 1;
        }
        if (d->cans.can_ankan && kan_tile >= 0) {
            for (k = 0; k < d->n_ankan; k++) {
                if (rp_tile_deaka(d->ankan[k]) == (uint8_t)kan_tile) {
                    uint8_t t = d->ankan[k];
                    tmp.ev.type = RP_EV_ANKAN;
                    tmp.ev.actor = (uint8_t)d->seat;
                    tmp.ev.n_consumed = 4;
                    tmp.ev.consumed[0] = tile_akaize(t);
                    for (int j = 1; j < 4; j++) {
                        tmp.ev.consumed[j] = t;
                    }
                    *out = tmp.ev;
                    return 1;
                }
            }
        }
        if (d->cans.can_kakan && kan_tile >= 0) {
            for (k = 0; k < d->n_kakan; k++) {
                if (rp_tile_deaka(d->kakan[k]) == (uint8_t)kan_tile) {
                    uint8_t t = d->kakan[k];
                    int can_aka = (t < 27 && t % 9 == 4)
                                      ? d->akas_in_hand[t / 9] : 0;
                    tmp.ev.type = RP_EV_KAKAN;
                    tmp.ev.actor = (uint8_t)d->seat;
                    tmp.ev.n_consumed = 3;
                    tmp.ev.pai = can_aka ? tile_akaize(t) : rp_tile_deaka(t);
                    tmp.ev.consumed[0] =
                        can_aka ? rp_tile_deaka(t) : tile_akaize(t);
                    tmp.ev.consumed[1] = rp_tile_deaka(t);
                    tmp.ev.consumed[2] = rp_tile_deaka(t);
                    *out = tmp.ev;
                    return 1;
                }
            }
        }
        /* kan_tile 无效时退回第一个候选（与 selfplay / Rust 一致）。 */
        if (d->cans.can_ankan && d->n_ankan > 0) {
            uint8_t t = d->ankan[0];
            tmp.ev.type = RP_EV_ANKAN;
            tmp.ev.actor = (uint8_t)d->seat;
            tmp.ev.n_consumed = 4;
            tmp.ev.consumed[0] = tile_akaize(t);
            for (k = 1; k < 4; k++) {
                tmp.ev.consumed[k] = t;
            }
            *out = tmp.ev;
            return 1;
        }
        if (d->cans.can_kakan && d->n_kakan > 0) {
            uint8_t t = d->kakan[0];
            tmp.ev.type = RP_EV_KAKAN;
            tmp.ev.actor = (uint8_t)d->seat;
            tmp.ev.n_consumed = 3;
            tmp.ev.pai = rp_tile_deaka(t);
            tmp.ev.consumed[0] = tile_akaize(t);
            tmp.ev.consumed[1] = rp_tile_deaka(t);
            tmp.ev.consumed[2] = rp_tile_deaka(t);
            *out = tmp.ev;
            return 1;
        }
        *out = tmp.ev;
        return 0;
    }
    if (action == 43) {
        if (d->cans.can_tsumo_agari) {
            tmp.ev.type = RP_EV_HORA;
            tmp.ev.actor = (uint8_t)d->seat;
            tmp.ev.target = (uint8_t)d->seat;
        } else if (d->cans.can_ron_agari) {
            tmp.ev.type = RP_EV_HORA;
            tmp.ev.actor = (uint8_t)d->seat;
            tmp.ev.target = d->cans.target_actor;
        } else {
            *out = tmp.ev;
            return 0;
        }
        *out = tmp.ev;
        return 1;
    }
    if (action == 44) {
        if (!d->cans.can_ryukyoku) {
            *out = tmp.ev;
            return 0;
        }
        tmp.ev.type = RP_EV_RYUKYOKU;
        tmp.ev.actor = (uint8_t)d->seat;
        *out = tmp.ev;
        return 1;
    }
    /* 45 = pass：合法，产生 RP_EV_NONE。 */
    *out = tmp.ev;
    return 1;
}
