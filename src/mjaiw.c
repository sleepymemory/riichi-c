/* mjaiw.c —— 见 mjaiw.h。字段顺序逐条对齐 serde 的序列化结果。 */
#include "mjaiw.h"

#include "internal.h"

#include <stddef.h>
#include <string.h>

/* 辅助：写 `,"key":`。 */
static void key(rp_buf *b, const char *k)
{
    rp_buf_putc(b, ',');
    rp_buf_json_str(b, k);
    rp_buf_putc(b, ':');
}

static void key_int(rp_buf *b, const char *k, int64_t v)
{
    key(b, k);
    rp_buf_put_int(b, v);
}

static void key_tile(rp_buf *b, const char *k, uint8_t tile)
{
    key(b, k);
    rp_buf_tile(b, tile);
}

/* 写数组（逗号分隔）；tiles 为 NULL 时写整数数组。 */
static void put_tile_array(rp_buf *b, const uint8_t *tiles, int n)
{
    int i;

    rp_buf_putc(b, '[');
    for (i = 0; i < n; i++) {
        if (i != 0) {
            rp_buf_putc(b, ',');
        }
        rp_buf_tile(b, tiles[i]);
    }
    rp_buf_putc(b, ']');
}

static void put_int_array(rp_buf *b, const int32_t *vals, int n)
{
    int i;

    rp_buf_putc(b, '[');
    for (i = 0; i < n; i++) {
        if (i != 0) {
            rp_buf_putc(b, ',');
        }
        rp_buf_put_int(b, vals[i]);
    }
    rp_buf_putc(b, ']');
}

/* 只在 "{"type":"..." 之后写字段（不含首尾花括号）。 */
static void write_fields(rp_buf *b, const struct rp_event *ev)
{
    int i;

    switch (ev->type) {
    case RP_EV_START_GAME: {
        int n_names = ev->n_names != 0 ? ev->n_names : 4;

        key(b, "names");
        rp_buf_putc(b, '[');
        for (i = 0; i < n_names; i++) {
            if (i != 0) {
                rp_buf_putc(b, ',');
            }
            rp_buf_json_str(b, ev->names[i]);
        }
        rp_buf_putc(b, ']');
        if (ev->has_seed) {
            key(b, "seed");
            rp_buf_putc(b, '[');
            rp_buf_put_u64(b, ev->seed_nonce);
            rp_buf_putc(b, ',');
            rp_buf_put_u64(b, ev->seed_key);
            rp_buf_putc(b, ']');
        }
        break;
    }
    case RP_EV_START_KYOKU:
        key_tile(b, "bakaze", ev->bakaze);
        key_tile(b, "dora_marker", ev->dora_marker);
        key_int(b, "kyoku", ev->kyoku);
        key_int(b, "honba", ev->honba);
        key_int(b, "kyotaku", ev->kyotaku);
        key_int(b, "oya", ev->oya);
        key(b, "scores");
        put_int_array(b, ev->scores, 4);
        key(b, "tehais");
        rp_buf_putc(b, '[');
        for (i = 0; i < 4; i++) {
            if (i != 0) {
                rp_buf_putc(b, ',');
            }
            put_tile_array(b, ev->tehais[i], 13);
        }
        rp_buf_putc(b, ']');
        break;
    case RP_EV_TSUMO:
        key_int(b, "actor", ev->actor);
        key_tile(b, "pai", ev->pai);
        break;
    case RP_EV_DAHAI:
        key_int(b, "actor", ev->actor);
        key_tile(b, "pai", ev->pai);
        key(b, "tsumogiri");
        rp_buf_puts(b, ev->tsumogiri ? "true" : "false");
        break;
    case RP_EV_CHI:
    case RP_EV_PON:
        key_int(b, "actor", ev->actor);
        key_int(b, "target", ev->target);
        key_tile(b, "pai", ev->pai);
        key(b, "consumed");
        put_tile_array(b, ev->consumed, ev->n_consumed);
        break;
    case RP_EV_DAIMINKAN:
        key_int(b, "actor", ev->actor);
        key_int(b, "target", ev->target);
        key_tile(b, "pai", ev->pai);
        key(b, "consumed");
        put_tile_array(b, ev->consumed, ev->n_consumed);
        break;
    case RP_EV_KAKAN:
        key_int(b, "actor", ev->actor);
        key_tile(b, "pai", ev->pai);
        key(b, "consumed");
        put_tile_array(b, ev->consumed, ev->n_consumed);
        break;
    case RP_EV_ANKAN:
        key_int(b, "actor", ev->actor);
        key(b, "consumed");
        put_tile_array(b, ev->consumed, ev->n_consumed);
        break;
    case RP_EV_DORA:
        key_tile(b, "dora_marker", ev->dora_marker);
        break;
    case RP_EV_REACH:
    case RP_EV_REACH_ACCEPTED:
        key_int(b, "actor", ev->actor);
        break;
    case RP_EV_HORA:
        key_int(b, "actor", ev->actor);
        key_int(b, "target", ev->target);
        if (ev->has_deltas) {
            key(b, "deltas");
            put_int_array(b, ev->deltas, 4);
        }
        if (ev->has_ura) {
            key(b, "ura_markers");
            put_tile_array(b, ev->ura, ev->n_ura);
        }
        break;
    case RP_EV_RYUKYOKU:
        if (ev->has_deltas) {
            key(b, "deltas");
            put_int_array(b, ev->deltas, 4);
        }
        break;
    case RP_EV_END_KYOKU:
    case RP_EV_END_GAME:
        break;
    default:
        break; /* "none" */
    }
}

static const char *event_name(const struct rp_event *ev)
{
    switch (ev->type) {
    case RP_EV_START_GAME: return "start_game";
    case RP_EV_START_KYOKU: return "start_kyoku";
    case RP_EV_TSUMO: return "tsumo";
    case RP_EV_DAHAI: return "dahai";
    case RP_EV_CHI: return "chi";
    case RP_EV_PON: return "pon";
    case RP_EV_DAIMINKAN: return "daiminkan";
    case RP_EV_KAKAN: return "kakan";
    case RP_EV_ANKAN: return "ankan";
    case RP_EV_DORA: return "dora";
    case RP_EV_REACH: return "reach";
    case RP_EV_REACH_ACCEPTED: return "reach_accepted";
    case RP_EV_HORA: return "hora";
    case RP_EV_RYUKYOKU: return "ryukyoku";
    case RP_EV_END_KYOKU: return "end_kyoku";
    case RP_EV_END_GAME: return "end_game";
    default: return "none";
    }
}

int rp_mjai_write_event(rp_buf *b, const struct rp_event *ev)
{
    rp_buf_puts(b, "{\"type\":");
    rp_buf_json_str(b, event_name(ev));
    write_fields(b, ev);
    rp_buf_putc(b, '}');
    return b->oom ? -1 : 0;
}

void rp_mjai_write_meta(rp_buf *b, const rp_meta *meta)
{
    int i;
    const rp_meta *k;

    if (meta == NULL) {
        return;
    }
    rp_buf_puts(b, ",\"meta\":{");
    k = meta;
    if (k->n_q > 0) {
        rp_buf_puts(b, "\"q_values\":[");
        for (i = 0; i < k->n_q; i++) {
            if (i != 0) {
                rp_buf_putc(b, ',');
            }
            rp_buf_put_f32(b, k->q[i]);
        }
        rp_buf_putc(b, ']');
    }
    if (k->has_mask) {
        rp_buf_puts(b, ",\"mask_bits\":");
        rp_buf_put_u64(b, k->mask_bits);
    }
    if (k->has_greedy) {
        rp_buf_puts(b, ",\"is_greedy\":");
        rp_buf_puts(b, k->is_greedy ? "true" : "false");
    }
    if (k->has_batch) {
        rp_buf_puts(b, ",\"batch_size\":");
        rp_buf_put_int(b, k->batch_size);
    }
    if (k->has_eval) {
        rp_buf_puts(b, ",\"eval_time_ns\":");
        rp_buf_put_u64(b, k->eval_time_ns);
    }
    if (k->has_shanten) {
        rp_buf_puts(b, ",\"shanten\":");
        rp_buf_put_int(b, k->shanten);
    }
    if (k->has_furiten) {
        rp_buf_puts(b, ",\"at_furiten\":");
        rp_buf_puts(b, k->at_furiten ? "true" : "false");
    }
    if (k->kan_select != NULL) {
        /* 递归写第二层 meta（没有前导逗号，这里手工处理）。 */
        rp_meta inner = *k->kan_select;

        rp_buf_puts(b, ",\"kan_select\":{");
        if (inner.n_q > 0) {
            rp_buf_puts(b, "\"q_values\":[");
            for (i = 0; i < inner.n_q; i++) {
                if (i != 0) {
                    rp_buf_putc(b, ',');
                }
                rp_buf_put_f32(b, inner.q[i]);
            }
            rp_buf_putc(b, ']');
        }
        if (inner.has_mask) {
            rp_buf_puts(b, ",\"mask_bits\":");
            rp_buf_put_u64(b, inner.mask_bits);
        }
        if (inner.has_greedy) {
            rp_buf_puts(b, ",\"is_greedy\":");
            rp_buf_puts(b, inner.is_greedy ? "true" : "false");
        }
        if (inner.has_shanten) {
            rp_buf_puts(b, ",\"shanten\":");
            rp_buf_put_int(b, inner.shanten);
        }
        if (inner.has_furiten) {
            rp_buf_puts(b, ",\"at_furiten\":");
            rp_buf_puts(b, inner.at_furiten ? "true" : "false");
        }
        rp_buf_putc(b, '}');
    }
    rp_buf_putc(b, '}');
}
