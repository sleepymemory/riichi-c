/* arena.c —— 锁步对局（BoardState / Game 的 C 移植）。
 *
 * 逐段对照 libriichi/src/arena/board.rs 与 arena/game.rs。所有"事件"
 * 仍是 rp_event，与 mjai 一行 JSON 一一对应，所以日志可以直接写出，
 * 也能喂回自己的解析器做差分。
 *
 * 这一层不做策略：每个决策点把能行动座位的观测抛给调用方，调用方
 * 做完推理把动作（rp_reaction）commit 回来。
 */
#include "arena.h"
#include "rp_internal.h"

#include "agari.h"
#include "jsonw.h"
#include "log.h"
#include "point.h"
#include "rng.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define OBS_SIZE (RP_OBS_H * RP_OBS_W)
#define MAX_DECISIONS 4

/* ------------------------------------------------------------------ */
/* 小工具                                                              */
/* ------------------------------------------------------------------ */

static void ev_init(rp_event *ev, uint8_t type)
{
    memset(ev, 0, sizeof(*ev));
    ev->type = type;
    ev->actor = 0xff;
    ev->target = 0xff;
    ev->pai = 0xff;
}

/* 上游 agent/mortal.rs 里 EventExt 的优先级：和牌 0，大明杠/碰 1，
 * 其它 2，None 3。并列时取座位序靠前者（Rust 的 min_by_key 稳定）。 */
static int ev_key(const rp_event *ev)
{
    switch (ev->type) {
    case RP_EV_HORA:
        return 0;
    case RP_EV_DAIMINKAN:
    case RP_EV_PON:
        return 1;
    case RP_EV_NONE:
        return 3;
    default:
        return 2;
    }
}

static int cans_active(const rp_cans *c)
{
    return c->can_discard || c->can_chi_low || c->can_chi_mid || c->can_chi_high
           || c->can_pon || c->can_daiminkan || c->can_kakan || c->can_ankan
           || c->can_riichi || c->can_tsumo_agari || c->can_ron_agari
           || c->can_ryukyoku;
}

static int is_wind(uint8_t t)
{
    return t >= 27 && t <= 30;
}

static int is_dragon(uint8_t t)
{
    return t >= 31 && t <= 33;
}

/* ------------------------------------------------------------------ */
/* 结构                                                                */
/* ------------------------------------------------------------------ */

struct rp_board {
    rp_game *g;

    uint8_t kyoku;
    uint8_t honba;
    int32_t kyotaku;
    int32_t scores[4];

    uint8_t haipai[4][13];
    uint8_t yama[70];
    int yama_len;
    uint8_t rinshan[4];
    int rinshan_len;
    uint8_t dora[5];
    int dora_len;
    uint8_t ura[5];

    rp_ps *ps[4];
    int32_t kyoku_deltas[4];

    int can_renchan;
    int has_hora;
    int has_abortive;
    uint8_t tiles_left;
    uint8_t tsumo_actor;
    int deal_from_rinshan;
    int need_dora_at_discard;
    int need_dora_at_tsumo;
    int riichi_to_be_accepted;
    int can_nagashi[4];
    int can_four_wind;
    int four_wind_tile;
    int accepted_riichis;
    int kans;
    int check_four_kan;
    uint8_t kan_count[4]; /* 每家在本局开杠次数（四杠子判断） */
    int paos[4];
};

struct rp_game {
    rp_ctx *ctx;
    int obs_version;
    int need_obs;
    int gzip_level;
    int silent;   /* 1 = 不写日志（搜索克隆用） */
    int owns_ctx; /* 1 = 本对象负责释放 ctx */
    char names[4][32];
    uint64_t nonce;
    uint64_t key;
    int length;
    int32_t init_scores[4];

    rp_board *b;
    rp_log *log;
    rp_buf buf;

    uint8_t kyoku;
    uint8_t honba;
    int32_t kyotaku;
    int32_t scores[4];
    int kyoku_started;
    int in_renchan;
    int ended;
    int finalized;
    int32_t final_scores[4];

    float *obs;
    uint8_t *masks;
    float *kan_obs;
    uint8_t *kan_masks;

    rp_decision dec[MAX_DECISIONS];
    int n_dec;

    /* commit 进来的动作，下一次 poll 消费。按座位索引，未行动的座位是 None。 */
    rp_reaction react[4];
    float q_store[4][RP_ACTION_SPACE];
    float q_kan_store[4][RP_OBS_H];
};

/* ------------------------------------------------------------------ */
/* 日志                                                                */
/* ------------------------------------------------------------------ */

static int b_log(rp_board *b, const rp_event *ev, const rp_meta *meta)
{
    rp_buf *buf = &b->g->buf;

    if (b->g->silent) {
        return RP_OK;
    }
    buf->len = 0;
    if (rp_mjai_write_event(buf, ev) != 0) {
        return RP_ERR_INTERNAL;
    }
    if (meta != NULL) {
        if (buf->len > 0 && buf->data[buf->len - 1] == '}') {
            buf->len--;
        }
        rp_mjai_write_meta(buf, meta);
        rp_buf_putc(buf, '}');
    }
    if (buf->oom) {
        return RP_ERR_OOM;
    }
    return rp_log_write(b->g->log, buf->data, buf->len);
}

static int b_broadcast(rp_board *b, const rp_event *ev)
{
    int i;

    for (i = 0; i < 4; i++) {
        int r = rp_ps_apply(b->ps[i], ev, NULL);
        if (r != RP_OK) {
            return r;
        }
    }
    return RP_OK;
}

static int b_emit(rp_board *b, const rp_event *ev)
{
    int r = b_broadcast(b, ev);
    if (r != RP_OK) {
        return r;
    }
    return b_log(b, ev, NULL);
}

/* ------------------------------------------------------------------ */
/* 牌山的 pop                                                          */
/* ------------------------------------------------------------------ */

static int b_pop_yama(rp_board *b, uint8_t *out)
{
    if (b->yama_len <= 0) {
        return rp__fail(b->g->ctx, RP_ERR_STATE,
                        "yama underflow (tiles_left=%d)", b->tiles_left);
    }
    b->yama_len--;
    *out = b->yama[b->yama_len];
    return RP_OK;
}

static int b_pop_rinshan(rp_board *b, uint8_t *out)
{
    if (b->rinshan_len <= 0) {
        return rp__fail(b->g->ctx, RP_ERR_STATE, "rinshan underflow");
    }
    b->rinshan_len--;
    *out = b->rinshan[b->rinshan_len];
    return RP_OK;
}

static int b_pop_dora(rp_board *b, uint8_t *out)
{
    if (b->dora_len <= 0) {
        return rp__fail(b->g->ctx, RP_ERR_STATE, "dora underflow");
    }
    b->dora_len--;
    *out = b->dora[b->dora_len];
    return RP_OK;
}

static int b_add_new_dora(rp_board *b)
{
    rp_event ev;
    uint8_t tile = 0;
    int r = b_pop_dora(b, &tile);

    if (r != RP_OK) {
        return r;
    }
    ev_init(&ev, RP_EV_DORA);
    ev.dora_marker = tile;
    return b_emit(b, &ev);
}

/* ------------------------------------------------------------------ */
/* 一局里的各种结算                                                    */
/* ------------------------------------------------------------------ */

static int b_haipai(rp_board *b)
{
    rp_event ev;
    uint8_t tile = 0;
    int r;

    ev_init(&ev, RP_EV_START_KYOKU);
    ev.bakaze = (uint8_t)(27 + b->kyoku / 4);
    r = b_pop_dora(b, &ev.dora_marker);
    if (r != RP_OK) {
        return r;
    }
    ev.kyoku = (uint8_t)(b->kyoku % 4 + 1);
    ev.honba = b->honba;
    ev.kyotaku = (uint8_t)(b->kyotaku > 255 ? 255 : b->kyotaku);
    ev.oya = (uint8_t)(b->kyoku % 4);
    memcpy(ev.scores, b->scores, sizeof(ev.scores));
    memcpy(ev.tehais, b->haipai, sizeof(ev.tehais));

    r = b_emit(b, &ev);
    if (r != RP_OK) {
        return r;
    }

    r = b_pop_yama(b, &tile);
    if (r != RP_OK) {
        return r;
    }
    b->tiles_left--;
    _Static_assert(sizeof(b->scores) == sizeof(ev.scores), "scores size");

    ev_init(&ev, RP_EV_TSUMO);
    ev.actor = (uint8_t)(b->kyoku % 4);
    ev.pai = tile;
    return b_emit(b, &ev);
}

static void b_add_delta(int32_t *acc, const int32_t *d)
{
    int i;
    for (i = 0; i < 4; i++) {
        acc[i] += d[i];
    }
}

static void b_exhaustive_ryukyoku(rp_board *b)
{
    int32_t deltas[4] = {0, 0, 0, 0};
    uint8_t oya = (uint8_t)(b->kyoku % 4);
    int has_nagashi = 0;
    int i;

    b->can_renchan = (b->ps[oya]->shanten == 0);

    for (i = 0; i < 4; i++) {
        int32_t dod[4];
        int j;
        if (!b->can_nagashi[i]) {
            continue;
        }
        has_nagashi = 1;
        if ((uint8_t)i == oya) {
            for (j = 0; j < 4; j++) {
                dod[j] = -4000;
            }
            dod[i] = 12000;
        } else {
            for (j = 0; j < 4; j++) {
                dod[j] = -2000;
            }
            dod[i] = 8000;
            dod[oya] = -4000;
        }
        b_add_delta(deltas, dod);
    }

    if (!has_nagashi) {
        int n_tenpai = 0;
        int32_t plus = 0;
        int32_t minus = 0;
        int32_t dod[4];
        int j;

        for (i = 0; i < 4; i++) {
            if (b->ps[i]->shanten == 0) {
                n_tenpai++;
            }
        }
        switch (n_tenpai) {
        case 1:
            plus = 3000;
            minus = -1000;
            break;
        case 2:
            plus = 1500;
            minus = -1500;
            break;
        case 3:
            plus = 1000;
            minus = -3000;
            break;
        default:
            plus = 0;
            minus = 0;
            break;
        }
        if (plus > 0) {
            for (j = 0; j < 4; j++) {
                dod[j] = minus;
            }
            for (i = 0; i < 4; i++) {
                if (b->ps[i]->shanten == 0) {
                    dod[i] = plus;
                }
            }
            b_add_delta(deltas, dod);
        }
    }

    b_add_delta(b->kyoku_deltas, deltas);
    {
        rp_event ev;
        ev_init(&ev, RP_EV_RYUKYOKU);
        ev.has_deltas = 1;
        memcpy(ev.deltas, deltas, sizeof(deltas));
        (void)b_log(b, &ev, NULL);
    }
}

static void b_abortive_ryukyoku(rp_board *b)
{
    rp_event ev;

    ev_init(&ev, RP_EV_RYUKYOKU);
    ev.has_deltas = 1;
    (void)b_log(b, &ev, NULL);
    b->has_abortive = 1;
}

static void b_check_riichi_accepted(rp_board *b)
{
    int actor = b->riichi_to_be_accepted;
    rp_event ev;

    if (actor < 0) {
        return;
    }
    b->riichi_to_be_accepted = -1;
    ev_init(&ev, RP_EV_REACH_ACCEPTED);
    ev.actor = (uint8_t)actor;
    (void)b_emit(b, &ev);
    b->scores[actor] -= 1000;
    b->kyotaku += 1;
    b->accepted_riichis += 1;
}

static void b_update_nagashi_four_wind(rp_board *b, const rp_event *ev)
{
    switch (ev->type) {
    case RP_EV_DAHAI:
        if (!rp_tile_is_yaokyuu(ev->pai)) {
            b->can_nagashi[ev->actor] = 0;
        }
        break;
    case RP_EV_CHI:
    case RP_EV_PON:
    case RP_EV_DAIMINKAN:
        b->can_nagashi[ev->target] = 0;
        b->can_four_wind = 0;
        break;
    case RP_EV_ANKAN:
        b->can_four_wind = 0;
        break;
    default:
        break;
    }
}

/* 返回 1 = 四风连打成立；0 = 否；-1 = 状态异常。 */
static int b_check_four_wind(rp_board *b, uint8_t pai)
{
    if (!is_wind(pai)) {
        b->can_four_wind = 0;
        return 0;
    }
    if (b->ps[b->tsumo_actor]->can_w_riichi) {
        if (b->four_wind_tile >= 0) {
            b->can_four_wind = (b->four_wind_tile == (int)pai);
        } else {
            b->four_wind_tile = pai;
        }
        return 0;
    }
    if (b->four_wind_tile >= 0) {
        if (b->four_wind_tile == (int)pai) {
            return 1;
        }
        b->can_four_wind = 0;
        return 0;
    }
    return -1;
}

static int b_handle_hora(rp_board *b, int single_actor, int single_target,
                         const rp_reaction *react)
{
    int is_ron = (single_actor != single_target);
    int32_t honba_left = b->honba;
    int32_t kyotaku_point = b->kyotaku * 1000;
    int n_ura = 5 - b->dora_len;
    rp_point points[4];
    int has[4] = {0, 0, 0, 0};
    uint8_t oya = (uint8_t)(b->kyoku % 4);
    int i;

    b->has_hora = 1;
    b->kyotaku = 0;

    for (i = 0; i < 4; i++) {
        if (react[i].ev.type != RP_EV_HORA) {
            continue;
        }
        if (!rp__ps_agari_points(b->ps[i], is_ron, b->ura, n_ura, &points[i])) {
            return rp__fail(b->g->ctx, RP_ERR_STATE,
                            "agari_points failed for seat %d (is_ron=%d)", i, is_ron);
        }
        has[i] = 1;
        if ((uint8_t)i == oya) {
            b->can_renchan = 1;
        }
    }

    if (is_ron) {
        int k;

        /* 从放铳者的下家开始，按顺序处理多家和牌。 */
        for (k = 1; k <= 3; k++) {
            int actor = (single_target + k) % 4;
            int32_t deltas[4] = {0, 0, 0, 0};
            rp_event ev;

            if (!has[actor]) {
                continue;
            }
            if (b->paos[actor] >= 0) {
                deltas[b->paos[actor]] = -points[actor].ron / 2 - honba_left * 300;
                deltas[single_target] -= points[actor].ron / 2;
            } else {
                deltas[single_target] = -points[actor].ron - honba_left * 300;
            }
            deltas[actor] = points[actor].ron + kyotaku_point + honba_left * 300;
            kyotaku_point = 0;
            honba_left = 0;

            b_add_delta(b->kyoku_deltas, deltas);
            ev_init(&ev, RP_EV_HORA);
            ev.actor = (uint8_t)actor;
            ev.target = (uint8_t)single_target;
            ev.has_deltas = 1;
            memcpy(ev.deltas, deltas, sizeof(deltas));
            if (b->ps[actor]->riichi_accepted[0]) {
                ev.has_ura = 1;
                ev.n_ura = (uint8_t)n_ura;
                memcpy(ev.ura, b->ura, (size_t)n_ura);
            } else {
                ev.has_ura = 1;
                ev.n_ura = 0;
            }
            if (b_log(b, &ev, NULL) != RP_OK) {
                return RP_ERR_IO;
            }
        }
        return RP_OK;
    }

    {
        rp_point point = points[single_actor];
        int32_t deltas[4] = {0, 0, 0, 0};
        rp_event ev;

        if (b->paos[single_actor] >= 0) {
            deltas[b->paos[single_actor]] = -point.ron - honba_left * 300;
        } else {
            for (i = 0; i < 4; i++) {
                deltas[i] = -point.tsumo_ko - honba_left * 100;
            }
            if ((uint8_t)single_actor != oya) {
                deltas[oya] = -point.tsumo_oya - honba_left * 100;
            }
        }
        deltas[single_actor] = rp_point_tsumo_total(point, single_actor == (int)oya)
                               + kyotaku_point + honba_left * 300;

        b_add_delta(b->kyoku_deltas, deltas);
        ev_init(&ev, RP_EV_HORA);
        ev.actor = (uint8_t)single_actor;
        ev.target = (uint8_t)single_target;
        ev.has_deltas = 1;
        memcpy(ev.deltas, deltas, sizeof(deltas));
        ev.has_ura = 1;
        if (b->ps[single_actor]->riichi_accepted[0]) {
            ev.n_ura = (uint8_t)n_ura;
            memcpy(ev.ura, b->ura, (size_t)n_ura);
        } else {
            ev.n_ura = 0;
        }
        return b_log(b, &ev, NULL);
    }
}

static void b_update_paos(rp_board *b, const rp_event *ev)
{
    uint8_t actor;
    uint8_t pai;
    uint32_t jihais = 0;
    int i;

    if (ev->type != RP_EV_PON && ev->type != RP_EV_DAIMINKAN) {
        return;
    }
    actor = ev->actor;
    pai = ev->pai;
    if (!rp_tile_is_jihai(pai)) {
        return;
    }
    for (i = 0; i < b->ps[actor]->n_pons; i++) {
        if (rp_tile_is_jihai(b->ps[actor]->pons[i])) {
            jihais |= 1u << (b->ps[actor]->pons[i] - 27);
        }
    }
    for (i = 0; i < b->ps[actor]->n_minkans; i++) {
        if (rp_tile_is_jihai(b->ps[actor]->minkans[i])) {
            jihais |= 1u << (b->ps[actor]->minkans[i] - 27);
        }
    }
    if ((jihais & 0x70u) == 0x70u && is_dragon(pai)) {
        b->paos[actor] = ev->target;
    } else if ((jihais & 0x0fu) == 0x0fu && is_wind(pai)) {
        b->paos[actor] = ev->target;
    }
}

/* ------------------------------------------------------------------ */
/* 一局的一步                                                          */
/* ------------------------------------------------------------------ */

static int b_step(rp_board *b, const rp_reaction *react, int *out_poll)
{
    rp_event ev;
    int best = -1;
    int best_key = 99;
    int i;
    int r;

    *out_poll = 0;

    if (b->tiles_left == 70) {
        r = b_haipai(b);
        if (r != RP_OK) {
            return r;
        }
        *out_poll = 0;
        return RP_OK;
    }

    if (b->accepted_riichis == 4) {
        b_abortive_ryukyoku(b);
        *out_poll = 1;
        return RP_OK;
    }

    for (i = 0; i < 4; i++) {
        int k = ev_key(&react[i].ev);
        if (k < best_key) {
            best_key = k;
            best = i;
        }
    }
    if (best < 0) {
        return RP_ERR_STATE;
    }
    ev = react[best].ev;

    if (b->check_four_kan && ev.type != RP_EV_HORA) {
        b_abortive_ryukyoku(b);
        *out_poll = 1;
        return RP_OK;
    }

    b_update_nagashi_four_wind(b, &ev);

    switch (ev.type) {
    case RP_EV_NONE: {
        uint8_t tile = 0;

        if (b->tiles_left == 0) {
            b_exhaustive_ryukyoku(b);
            *out_poll = 1;
            return RP_OK;
        }
        b_check_riichi_accepted(b);

        if (b->deal_from_rinshan) {
            b->deal_from_rinshan = 0;
            r = b_pop_rinshan(b, &tile);
        } else {
            r = b_pop_yama(b, &tile);
        }
        if (r != RP_OK) {
            return r;
        }
        b->tiles_left--;

        if (b->need_dora_at_tsumo) {
            b->need_dora_at_tsumo = 0;
            r = b_add_new_dora(b);
            if (r != RP_OK) {
                return r;
            }
        }
        {
            rp_event tsumo;
            ev_init(&tsumo, RP_EV_TSUMO);
            tsumo.actor = b->tsumo_actor;
            tsumo.pai = tile;
            r = b_emit(b, &tsumo);
            if (r != RP_OK) {
                return r;
            }
        }
        break;
    }

    case RP_EV_DAHAI:
        if (b->need_dora_at_discard) {
            b->need_dora_at_discard = 0;
            r = b_add_new_dora(b);
            if (r != RP_OK) {
                return r;
            }
        }
        r = b_broadcast(b, &ev);
        if (r != RP_OK) {
            return r;
        }
        r = b_log(b, &ev, react[best].has_meta ? &react[best].meta : NULL);
        if (r != RP_OK) {
            return r;
        }
        b->tsumo_actor = (uint8_t)((ev.actor + 1) % 4);

        if (b->can_four_wind) {
            int fw = b_check_four_wind(b, ev.pai);
            if (fw < 0) {
                return RP_ERR_STATE;
            }
            if (fw) {
                b_abortive_ryukyoku(b);
                *out_poll = 1;
                return RP_OK;
            }
        }

        if (b->kans == 4) {
            int all = 1;
            for (i = 0; i < 4; i++) {
                if (b->kan_count[i] >= 4) {
                    all = 0;
                }
            }
            if (all) {
                b->check_four_kan = 1;
            }
        }
        break;

    case RP_EV_CHI:
    case RP_EV_PON:
        b_check_riichi_accepted(b);
        r = b_broadcast(b, &ev);
        if (r != RP_OK) {
            return r;
        }
        r = b_log(b, &ev, react[best].has_meta ? &react[best].meta : NULL);
        if (r != RP_OK) {
            return r;
        }
        break;

    case RP_EV_ANKAN:
        if (b->need_dora_at_discard) {
            b->need_dora_at_discard = 0;
            r = b_add_new_dora(b);
            if (r != RP_OK) {
                return r;
            }
        }
        r = b_broadcast(b, &ev);
        if (r != RP_OK) {
            return r;
        }
        r = b_log(b, &ev, react[best].has_meta ? &react[best].meta : NULL);
        if (r != RP_OK) {
            return r;
        }
        r = b_add_new_dora(b);
        if (r != RP_OK) {
            return r;
        }
        b->tsumo_actor = ev.actor;
        b->deal_from_rinshan = 1;
        b->kans++;
        b->kan_count[ev.actor]++;
        break;

    case RP_EV_DAIMINKAN:
    case RP_EV_KAKAN:
        if (b->need_dora_at_discard) {
            b->need_dora_at_tsumo = 1;
        }
        if (ev.type == RP_EV_DAIMINKAN) {
            b_check_riichi_accepted(b);
        }
        r = b_broadcast(b, &ev);
        if (r != RP_OK) {
            return r;
        }
        r = b_log(b, &ev, react[best].has_meta ? &react[best].meta : NULL);
        if (r != RP_OK) {
            return r;
        }
        b->need_dora_at_discard = 1;
        b->tsumo_actor = ev.actor;
        b->deal_from_rinshan = 1;
        b->kans++;
        b->kan_count[ev.actor]++;
        break;

    case RP_EV_REACH:
        r = b_broadcast(b, &ev);
        if (r != RP_OK) {
            return r;
        }
        r = b_log(b, &ev, react[best].has_meta ? &react[best].meta : NULL);
        if (r != RP_OK) {
            return r;
        }
        b->riichi_to_be_accepted = ev.actor;
        break;

    case RP_EV_HORA:
        r = b_handle_hora(b, ev.actor, ev.target, react);
        if (r != RP_OK) {
            return r;
        }
        *out_poll = 1;
        return RP_OK;

    case RP_EV_RYUKYOKU:
        b_abortive_ryukyoku(b);
        *out_poll = 1;
        return RP_OK;

    default:
        return rp__fail(b->g->ctx, RP_ERR_STATE, "unexpected event type %d (actor %d)",
                        (int)ev.type, (int)ev.actor);
    }

    b_update_paos(b, &ev);
    *out_poll = 0;
    return RP_OK;
}

static int b_poll(rp_board *b, const rp_reaction *react, int *out_end)
{
    rp_reaction local[4];
    const rp_reaction *cur = react;
    int i;

    *out_end = 0;
    for (;;) {
        int end = 0;
        int r = b_step(b, cur, &end);

        if (r != RP_OK) {
            return r;
        }
        if (end) {
            rp_event ev;

            ev_init(&ev, RP_EV_END_KYOKU);
            if (b_log(b, &ev, NULL) != RP_OK) {
                return RP_ERR_IO;
            }
            b_add_delta(b->scores, b->kyoku_deltas);
            if (b->has_abortive) {
                b->can_renchan = 1;
            }
            *out_end = 1;
            return RP_OK;
        }

        for (i = 0; i < 4; i++) {
            if (cans_active(&b->ps[i]->last_cans)) {
                *out_end = 0;
                return RP_OK;
            }
        }

        memset(local, 0, sizeof(local));
        for (i = 0; i < 4; i++) {
            local[i].seat = i;
            ev_init(&local[i].ev, RP_EV_NONE);
        }
        cur = local;
    }
}

/* ------------------------------------------------------------------ */
/* 局与 game 的生命周期                                                */
/* ------------------------------------------------------------------ */

static void b_free(rp_board *b)
{
    int i;

    if (b == NULL) {
        return;
    }
    for (i = 0; i < 4; i++) {
        if (b->ps[i] != NULL) {
            rp_ps_free(b->ps[i]);
        }
    }
    free(b);
}

static rp_board *b_new(rp_game *g, uint8_t kyoku, uint8_t honba, int32_t kyotaku,
                       const int32_t scores[4])
{
    uint8_t wall[136];
    rp_board *b;
    int i;

    b = calloc(1, sizeof(*b));
    if (b == NULL) {
        return NULL;
    }
    b->g = g;
    b->kyoku = kyoku;
    b->honba = honba;
    b->kyotaku = kyotaku;
    memcpy(b->scores, scores, sizeof(b->scores));

    rp_wall_from_seed(g->nonce, g->key, kyoku, honba, wall);
    for (i = 0; i < 4; i++) {
        memcpy(b->haipai[i], wall + i * 13, 13);
    }
    memcpy(b->rinshan, wall + 52, 4);
    b->rinshan_len = 4;
    memcpy(b->dora, wall + 56, 5);
    b->dora_len = 5;
    memcpy(b->ura, wall + 61, 5);
    memcpy(b->yama, wall + 66, 70);
    b->yama_len = 70;

    b->tiles_left = 70;
    b->tsumo_actor = 0;
    b->riichi_to_be_accepted = -1;
    b->four_wind_tile = -1;
    for (i = 0; i < 4; i++) {
        b->can_nagashi[i] = 1;
        b->paos[i] = -1;
        b->ps[i] = rp_ps_alloc(g->ctx, (uint8_t)i);
        if (b->ps[i] == NULL) {
            b_free(b);
            return NULL;
        }
    }
    b->can_four_wind = 1;
    return b;
}

static void g_write_start_game(rp_game *g)
{
    rp_event ev;
    int i;

    ev_init(&ev, RP_EV_START_GAME);
    ev.has_seed = 1;
    ev.seed_nonce = g->nonce;
    ev.seed_key = g->key;
    ev.n_names = 4;
    for (i = 0; i < 4; i++) {
        memcpy(ev.names[i], g->names[i], sizeof(ev.names[i]));
    }
    (void)b_log(g->b, &ev, NULL);
}

rp_game *rp_game_new(char names[4][32], int obs_version, char *err, size_t errlen)
{
    rp_game *g;
    rp_config cfg = {0, 0};
    int i;

    cfg.obs_version = (uint32_t)obs_version;
    g = calloc(1, sizeof(*g));
    if (g == NULL) {
        if (err != NULL) {
            snprintf(err, errlen, "out of memory");
        }
        return NULL;
    }
    g->obs_version = obs_version;
    g->need_obs = 1;
    g->gzip_level = 9;
    g->owns_ctx = 1;
    g->length = 8;
    for (i = 0; i < 4; i++) {
        g->init_scores[i] = 25000;
        if (names != NULL) {
            snprintf(g->names[i], sizeof(g->names[i]), "%s", names[i]);
        } else {
            snprintf(g->names[i], sizeof(g->names[i]), "p%d", i);
        }
        g->react[i].seat = i;
        ev_init(&g->react[i].ev, RP_EV_NONE);
    }
    rp_buf_init(&g->buf);
    g->obs = malloc(sizeof(float) * OBS_SIZE * 4);
    g->masks = calloc((size_t)RP_ACTION_SPACE * 4, 1);
    g->kan_obs = malloc(sizeof(float) * OBS_SIZE * 4);
    g->kan_masks = calloc((size_t)RP_ACTION_SPACE * 4, 1);
    {
        rp_ctx *ctx = NULL;
        if (rp_init(&ctx, &cfg) != RP_OK) {
            ctx = NULL;
        }
        g->ctx = ctx;
    }
    if (g->obs == NULL || g->masks == NULL || g->kan_obs == NULL
        || g->kan_masks == NULL || g->ctx == NULL) {
        rp_game_free(g);
        if (err != NULL) {
            snprintf(err, errlen, "out of memory or rp_init failed");
        }
        return NULL;
    }
    return g;
}

int rp_game_clone(const rp_game *src, rp_game **out, char *err, size_t errlen)
{
    rp_game *g;
    int i;

    if (out == NULL) {
        return RP_ERR_INVALID_ARG;
    }
    *out = NULL;
    if (src == NULL || src->ctx == NULL) {
        if (err != NULL) {
            snprintf(err, errlen, "clone: invalid source game");
        }
        return RP_ERR_INVALID_ARG;
    }
    g = calloc(1, sizeof(*g));
    if (g == NULL) {
        if (err != NULL) {
            snprintf(err, errlen, "clone: out of memory");
        }
        return RP_ERR_OOM;
    }
    memcpy(g, src, sizeof(*g));
    /* 共享 ctx，但不负责释放；不写日志。 */
    g->owns_ctx = 0;
    g->silent = 1;
    g->log = NULL;
    g->buf.data = NULL;
    g->buf.len = 0;
    g->buf.cap = 0;
    g->buf.oom = 0;
    g->obs = malloc(sizeof(float) * OBS_SIZE * 4);
    g->masks = calloc((size_t)RP_ACTION_SPACE * 4, 1);
    g->kan_obs = malloc(sizeof(float) * OBS_SIZE * 4);
    g->kan_masks = calloc((size_t)RP_ACTION_SPACE * 4, 1);
    if (g->obs == NULL || g->masks == NULL || g->kan_obs == NULL
        || g->kan_masks == NULL) {
        rp_game_free(g);
        if (err != NULL) {
            snprintf(err, errlen, "clone: out of memory");
        }
        return RP_ERR_OOM;
    }
    if (src->b != NULL) {
        g->b = calloc(1, sizeof(rp_board));
        if (g->b == NULL) {
            rp_game_free(g);
            if (err != NULL) {
                snprintf(err, errlen, "clone: out of memory");
            }
            return RP_ERR_OOM;
        }
        memcpy(g->b, src->b, sizeof(rp_board));
        g->b->g = g;
        for (i = 0; i < 4; i++) {
            if (src->b->ps[i] == NULL) {
                g->b->ps[i] = NULL;
                continue;
            }
            g->b->ps[i] = rp_ps_alloc(g->ctx, (uint8_t)i);
            if (g->b->ps[i] == NULL) {
                rp_game_free(g);
                if (err != NULL) {
                    snprintf(err, errlen, "clone: out of memory");
                }
                return RP_ERR_OOM;
            }
            memcpy(g->b->ps[i], src->b->ps[i], sizeof(struct rp_ps));
            g->b->ps[i]->ctx = g->ctx;
        }
    }
    *out = g;
    return RP_OK;
}

void rp_game_free(rp_game *g)
{
    if (g == NULL) {
        return;
    }
    b_free(g->b);
    if (g->log != NULL) {
        rp_log_close(g->log);
    }
    rp_buf_free(&g->buf);
    if (g->ctx != NULL && g->owns_ctx) {
        rp_free(g->ctx);
    }
    free(g->obs);
    free(g->masks);
    free(g->kan_obs);
    free(g->kan_masks);
    free(g);
}

void rp_game_set_gzip_level(rp_game *g, int level)
{
    if (g != NULL) {
        g->gzip_level = level < 1 ? 1 : level > 9 ? 9 : level;
    }
}

void rp_game_set_need_obs(rp_game *g, int need)
{
    if (g != NULL) {
        g->need_obs = need ? 1 : 0;
    }
}

int rp_game_start(rp_game *g, uint64_t seed_nonce, uint64_t seed_key,
                  const char *log_path, char *err, size_t errlen)
{
    g->nonce = seed_nonce;
    g->key = seed_key;
    g->kyoku = 0;
    g->honba = 0;
    g->kyotaku = 0;
    memcpy(g->scores, g->init_scores, sizeof(g->scores));
    g->kyoku_started = 0;
    g->in_renchan = 0;
    g->ended = 0;
    g->finalized = 0;

    if (log_path != NULL) {
        g->log = rp_log_open_level(log_path, g->gzip_level, err, errlen);
        if (g->log == NULL) {
            return RP_ERR_IO;
        }
    }
    /* b_log 需要一个 board 才能写；先造一个空的占位，等真正开局再换掉。 */
    g->b = calloc(1, sizeof(rp_board));
    if (g->b == NULL) {
        return RP_ERR_OOM;
    }
    g->b->g = g;
    g_write_start_game(g);
    b_free(g->b);
    g->b = NULL;
    return RP_OK;
}

static int g_collect_decisions(rp_game *g, rp_decision *dec, int *n_dec,
                              char *err, size_t errlen)
{
    int i;
    int n = 0;

    for (i = 0; i < 4; i++) {
        rp_ps *ps = g->b->ps[i];
        rp_decision *d;
        float *obs;
        uint8_t *mask;

        if (!cans_active(&ps->last_cans)) {
            continue;
        }
        obs = g->obs + (size_t)i * OBS_SIZE;
        mask = g->masks + (size_t)i * RP_ACTION_SPACE;
        rp_ps_mask(ps, 0, mask);
        if (g->need_obs && rp_ps_encode(ps, 0, obs, mask) != RP_OK) {
            if (err != NULL) {
                snprintf(err, errlen, "encode_obs failed for seat %d", i);
            }
            return RP_ERR_STATE;
        }
        d = &dec[n];
        d->seat = i;
        d->obs = obs;
        d->mask = mask;
        d->kan_obs = NULL;
        d->kan_mask = NULL;
        d->last_self_tsumo = ps->last_self_tsumo;
        d->shanten = ps->shanten;
        d->at_furiten = ps->at_furiten;
        d->cans = ps->last_cans;
        d->last_kawa_tile = ps->last_kawa_tile;
        d->akas_in_hand[0] = ps->akas_in_hand[0];
        d->akas_in_hand[1] = ps->akas_in_hand[1];
        d->akas_in_hand[2] = ps->akas_in_hand[2];
        d->n_ankan = ps->n_ankan_candidates;
        for (int k = 0; k < d->n_ankan && k < 4; k++) {
            d->ankan[k] = ps->ankan_candidates[k];
        }
        d->n_kakan = ps->n_kakan_candidates;
        for (int k = 0; k < d->n_kakan && k < 4; k++) {
            d->kakan[k] = ps->kakan_candidates[k];
        }
        if (ps->last_cans.can_ankan || ps->last_cans.can_kakan) {
            float *ko = g->kan_obs + (size_t)i * OBS_SIZE;
            uint8_t *km = g->kan_masks + (size_t)i * RP_ACTION_SPACE;
            rp_ps_mask(ps, 1, km);
            if (rp_ps_encode(ps, 1, ko, km) != RP_OK) {
                if (err != NULL) {
                    snprintf(err, errlen, "kan encode_obs failed for seat %d", i);
                }
                return RP_ERR_STATE;
            }
            d->kan_obs = ko;
            d->kan_mask = km;
        }
        n++;
    }
    *n_dec = n;
    return RP_OK;
}

rp_arena_result rp_game_poll(rp_game *g, rp_decision *dec, int *n_dec,
                             char *err, size_t errlen)
{
    *n_dec = 0;
    g->n_dec = 0;
    if (g->finalized) {
        return RP_ARENA_END;
    }

    for (;;) {
        int end = 0;
        int r;

        if (!g->kyoku_started) {
            int any30k = 0;
            int i;

            for (i = 0; i < 4; i++) {
                if (g->scores[i] >= 30000) {
                    any30k = 1;
                }
            }
            if (g->kyoku >= g->length + 4
                || (g->kyoku >= g->length && !g->in_renchan && any30k)) {
                g->ended = 1;
                return RP_ARENA_END;
            }
            g->b = b_new(g, g->kyoku, g->honba, g->kyotaku, g->scores);
            if (g->b == NULL) {
                if (err != NULL) {
                    snprintf(err, errlen, "failed to create board");
                }
                return RP_ARENA_ERROR;
            }
            g->kyoku_started = 1;
        }

        r = b_poll(g->b, g->react, &end);
        if (r != RP_OK) {
            if (err != NULL) {
                snprintf(err, errlen, "board step failed: %s", rp_last_error(g->ctx));
            }
            return RP_ARENA_ERROR;
        }
        {
            int i;
            for (i = 0; i < 4; i++) {
                ev_init(&g->react[i].ev, RP_EV_NONE);
                g->react[i].has_meta = 0;
                g->react[i].has_kan_meta = 0;
            }
        }

        if (!end) {
            r = g_collect_decisions(g, dec, n_dec, err, errlen);
            if (r != RP_OK) {
                return RP_ARENA_ERROR;
            }
            /* 存一份给 commit_actions（按座位找决策）用。 */
            if (*n_dec > 0) {
                memcpy(g->dec, dec, sizeof(rp_decision) * (size_t)(*n_dec));
            }
            g->n_dec = *n_dec;
            return RP_ARENA_IN_GAME;
        }

        /* 一局结束：更新 game 级状态，决定进局 / 连庄 / 终局。 */
        g->kyoku_started = 0;
        g->in_renchan = 0;
        g->kyotaku = g->b->kyotaku;
        memcpy(g->scores, g->b->scores, sizeof(g->scores));
        {
            int i;
            int tobi = 0;
            for (i = 0; i < 4; i++) {
                if (g->scores[i] < 0) {
                    tobi = 1;
                }
            }
            if (tobi) {
                g->ended = 1;
                b_free(g->b);
                g->b = NULL;
                return RP_ARENA_END;
            }
        }
        if (g->b->has_abortive) {
            g->honba++;
            b_free(g->b);
            g->b = NULL;
            continue;
        }
        if (!g->b->can_renchan) {
            g->kyoku++;
            g->honba = (uint8_t)(g->b->has_hora ? 0 : g->honba + 1);
            b_free(g->b);
            g->b = NULL;
            continue;
        }
        {
            uint8_t oya = (uint8_t)(g->b->kyoku % 4);
            int top = 0;
            int i;

            if (g->b->kyoku >= g->length - 1 && g->scores[oya] >= 30000) {
                for (i = 1; i < 4; i++) {
                    if (g->scores[i] > g->scores[top]) {
                        top = i;
                    }
                }
                if (top == (int)oya) {
                    g->ended = 1;
                    b_free(g->b);
                    g->b = NULL;
                    return RP_ARENA_END;
                }
            }
        }
        g->in_renchan = 1;
        g->honba++;
        b_free(g->b);
        g->b = NULL;
    }
}

static int g_finalize(rp_game *g)
{
    rp_event ev;

    if (g->finalized) {
        return RP_OK;
    }
    if (g->kyotaku > 0) {
        int top = 0;
        int i;
        for (i = 1; i < 4; i++) {
            if (g->scores[i] > g->scores[top]) {
                top = i;
            }
        }
        g->scores[top] += g->kyotaku * 1000;
    }
    memcpy(g->final_scores, g->scores, sizeof(g->final_scores));

    ev_init(&ev, RP_EV_END_GAME);
    /* b_log 需要 board；这里临时借一个空 board（只为拿 g->buf / g->log）。 */
    {
        rp_board tmp;
        rp_board *saved = g->b;

        memset(&tmp, 0, sizeof(tmp));
        tmp.g = g;
        g->b = &tmp;
        if (b_log(g->b, &ev, NULL) != RP_OK) {
            g->b = saved;
            return RP_ERR_IO;
        }
        g->b = saved;
    }
    g->finalized = 1;
    if (g->log != NULL) {
        rp_log_close(g->log);
        g->log = NULL;
    }
    return RP_OK;
}

int rp_game_commit(rp_game *g, const rp_reaction *react, int n, char *err, size_t errlen)
{
    int i;

    if (g->ended) {
        return g_finalize(g);
    }
    if (!g->kyoku_started || g->b == NULL) {
        if (err != NULL) {
            snprintf(err, errlen, "commit without an active kyoku");
        }
        return RP_ERR_STATE;
    }
    for (i = 0; i < n; i++) {
        int seat = react[i].seat;
        if (seat < 0 || seat > 3) {
            if (err != NULL) {
                snprintf(err, errlen, "invalid seat %d", seat);
            }
            return RP_ERR_INVALID_ARG;
        }
        g->react[seat] = react[i];
        if (g->react[seat].has_meta && g->react[seat].meta.n_q > 0) {
            int k;
            int nq = g->react[seat].meta.n_q;
            for (k = 0; k < nq; k++) {
                g->q_store[seat][k] = g->react[seat].meta.q[k];
            }
            g->react[seat].meta.q = g->q_store[seat];
        }
        if (g->react[seat].has_kan_meta && g->react[seat].kan_meta.n_q > 0) {
            int k;
            int nq = g->react[seat].kan_meta.n_q;
            for (k = 0; k < nq; k++) {
                g->q_kan_store[seat][k] = g->react[seat].kan_meta.q[k];
            }
            g->react[seat].kan_meta.q = g->q_kan_store[seat];
        }
    }
    return RP_OK;
}

int rp_game_commit_actions(rp_game *g, const rp_action *acts, int n,
                           char *err, size_t errlen)
{
    rp_reaction react[4];
    int i;

    if (g == NULL || n < 0 || n > 4 || (n > 0 && acts == NULL)) {
        if (err != NULL) {
            snprintf(err, errlen, "commit_actions: invalid argument");
        }
        return RP_ERR_INVALID_ARG;
    }
    if (g->ended) {
        return g_finalize(g);
    }
    memset(react, 0, sizeof(react));
    for (i = 0; i < n; i++) {
        rp_decision *d = NULL;
        int k;

        for (k = 0; k < g->n_dec; k++) {
            if (g->dec[k].seat == acts[i].seat) {
                d = &g->dec[k];
                break;
            }
        }
        if (d == NULL) {
            if (err != NULL) {
                snprintf(err, errlen, "commit_actions: seat %d is not to act",
                         acts[i].seat);
            }
            return RP_ERR_INVALID_ARG;
        }
        react[i].seat = acts[i].seat;
        react[i].has_meta = 0;
        react[i].has_kan_meta = 0;
        if (!rp_action_to_event(d, acts[i].action, acts[i].kan_tile, &react[i].ev)) {
            if (err != NULL) {
                snprintf(err, errlen,
                         "commit_actions: action %d is not legal for seat %d",
                         acts[i].action, acts[i].seat);
            }
            return RP_ERR_STATE;
        }
    }
    return rp_game_commit(g, react, n, err, errlen);
}

int rp_game_ended(const rp_game *g)
{
    return g->ended;
}

int rp_game_kyoku(const rp_game *g)
{
    return g->kyoku;
}

/* 当前分数（对局进行中为实时分数；结束后等于终局分数）。 */
void rp_game_live_scores(const rp_game *g, int32_t out[4])
{
    int i;

    if (g == NULL || out == NULL) {
        return;
    }
    for (i = 0; i < 4; i++) {
        out[i] = g->ended ? g->final_scores[i] : g->scores[i];
    }
}
const int32_t *rp_game_scores(const rp_game *g)
{
    return g->final_scores;
}
