/* mjai.c —— 把一行 mjai JSON 映射成 rp_event。
 *
 * 只关心环境器用到的字段；q_values / meta / deltas 等一律忽略。字段名和
 * libriichi/src/mjai/event.rs 保持一致，方便对照。
 */
#include "internal.h"
#include "json.h"

#include <stdio.h>
#include <string.h>

static void copy_consumed(const json_val *arr, rp_event *ev, int n)
{
    size_t len = json_arr_len(arr);
    ev->n_consumed = 0;
    for (size_t i = 0; i < len && (int)i < n; i++) {
        const char *s = json_str(json_arr_at(arr, i));
        if (s != NULL) {
            ev->consumed[ev->n_consumed++] = rp_tile_from_str(s);
        }
    }
}

static uint8_t get_u8(const json_val *obj, const char *key, uint8_t dflt)
{
    const json_val *v = json_obj_get(obj, key);
    if (v == NULL) {
        return dflt;
    }
    return (uint8_t)json_int(v, dflt);
}

int rp_mjai_parse(const char *json, rp_event *out, char *err, size_t errlen)
{
    memset(out, 0, sizeof(*out));
    out->type = RP_EV_NONE;
    out->actor = 0xff;
    out->target = 0xff;
    out->pai = RP_TILE_UNKNOWN;
    out->bakaze = 27;
    out->dora_marker = RP_TILE_UNKNOWN;

    json_val *doc = json_parse(json, err, errlen);
    if (doc == NULL) {
        return RP_ERR_PARSE;
    }
    if (doc->type != JSON_OBJ) {
        json_free(doc);
        if (err != NULL && errlen > 0) {
            (void)snprintf(err, errlen, "event is not a JSON object");
        }
        return RP_ERR_PARSE;
    }

    const char *type = json_str(json_obj_get(doc, "type"));
    if (type == NULL) {
        json_free(doc);
        if (err != NULL && errlen > 0) {
            (void)snprintf(err, errlen, "event has no type");
        }
        return RP_ERR_PARSE;
    }

    if (strcmp(type, "start_game") == 0) {
        out->type = RP_EV_START_GAME;
        const json_val *seed = json_obj_get(doc, "seed");
        if (seed != NULL && json_arr_len(seed) == 2) {
            out->seed_nonce = (uint64_t)json_int(json_arr_at(seed, 0), 0);
            out->seed_key = (uint64_t)json_int(json_arr_at(seed, 1), 0);
            out->has_seed = 1;
        }
        const json_val *names = json_obj_get(doc, "names");
        size_t nn = json_arr_len(names);
        for (size_t i = 0; i < nn && i < 4; i++) {
            const char *nm = json_str(json_arr_at(names, i));
            if (nm != NULL) {
                (void)snprintf(out->names[i], sizeof(out->names[i]), "%s", nm);
            }
            out->n_names++;
        }
    } else if (strcmp(type, "start_kyoku") == 0) {
        out->type = RP_EV_START_KYOKU;
        out->bakaze = rp_tile_from_str(json_str(json_obj_get(doc, "bakaze")));
        out->dora_marker =
            rp_tile_from_str(json_str(json_obj_get(doc, "dora_marker")));
        out->kyoku = get_u8(doc, "kyoku", 1);
        out->honba = get_u8(doc, "honba", 0);
        out->kyotaku = get_u8(doc, "kyotaku", 0);
        out->oya = get_u8(doc, "oya", 0);
        const json_val *scores = json_obj_get(doc, "scores");
        for (size_t i = 0; i < 4; i++) {
            out->scores[i] = (int32_t)json_int(json_arr_at(scores, i), 25000);
        }
        const json_val *tehais = json_obj_get(doc, "tehais");
        for (size_t s = 0; s < 4; s++) {
            const json_val *hand = json_arr_at(tehais, s);
            for (size_t k = 0; k < 13; k++) {
                out->tehais[s][k] =
                    rp_tile_from_str(json_str(json_arr_at(hand, k)));
            }
        }
    } else if (strcmp(type, "tsumo") == 0) {
        out->type = RP_EV_TSUMO;
        out->actor = get_u8(doc, "actor", 0xff);
        out->pai = rp_tile_from_str(json_str(json_obj_get(doc, "pai")));
    } else if (strcmp(type, "dahai") == 0) {
        out->type = RP_EV_DAHAI;
        out->actor = get_u8(doc, "actor", 0xff);
        out->pai = rp_tile_from_str(json_str(json_obj_get(doc, "pai")));
        out->tsumogiri = (uint8_t)json_bool(json_obj_get(doc, "tsumogiri"), 0);
    } else if (strcmp(type, "chi") == 0) {
        out->type = RP_EV_CHI;
        out->actor = get_u8(doc, "actor", 0xff);
        out->target = get_u8(doc, "target", 0xff);
        out->pai = rp_tile_from_str(json_str(json_obj_get(doc, "pai")));
        copy_consumed(json_obj_get(doc, "consumed"), out, 2);
    } else if (strcmp(type, "pon") == 0) {
        out->type = RP_EV_PON;
        out->actor = get_u8(doc, "actor", 0xff);
        out->target = get_u8(doc, "target", 0xff);
        out->pai = rp_tile_from_str(json_str(json_obj_get(doc, "pai")));
        copy_consumed(json_obj_get(doc, "consumed"), out, 2);
    } else if (strcmp(type, "daiminkan") == 0) {
        out->type = RP_EV_DAIMINKAN;
        out->actor = get_u8(doc, "actor", 0xff);
        out->target = get_u8(doc, "target", 0xff);
        out->pai = rp_tile_from_str(json_str(json_obj_get(doc, "pai")));
        copy_consumed(json_obj_get(doc, "consumed"), out, 3);
    } else if (strcmp(type, "kakan") == 0) {
        out->type = RP_EV_KAKAN;
        out->actor = get_u8(doc, "actor", 0xff);
        out->pai = rp_tile_from_str(json_str(json_obj_get(doc, "pai")));
        copy_consumed(json_obj_get(doc, "consumed"), out, 3);
    } else if (strcmp(type, "ankan") == 0) {
        out->type = RP_EV_ANKAN;
        out->actor = get_u8(doc, "actor", 0xff);
        copy_consumed(json_obj_get(doc, "consumed"), out, 4);
    } else if (strcmp(type, "dora") == 0) {
        out->type = RP_EV_DORA;
        out->dora_marker =
            rp_tile_from_str(json_str(json_obj_get(doc, "dora_marker")));
    } else if (strcmp(type, "reach") == 0) {
        out->type = RP_EV_REACH;
        out->actor = get_u8(doc, "actor", 0xff);
    } else if (strcmp(type, "reach_accepted") == 0) {
        out->type = RP_EV_REACH_ACCEPTED;
        out->actor = get_u8(doc, "actor", 0xff);
    } else if (strcmp(type, "hora") == 0) {
        out->type = RP_EV_HORA;
        out->actor = get_u8(doc, "actor", 0xff);
        out->target = get_u8(doc, "target", 0xff);
        const json_val *deltas = json_obj_get(doc, "deltas");
        if (deltas != NULL && json_arr_len(deltas) == 4) {
            for (size_t i = 0; i < 4; i++) {
                out->deltas[i] = (int32_t)json_int(json_arr_at(deltas, i), 0);
            }
            out->has_deltas = 1;
        }
        const json_val *ura = json_obj_get(doc, "ura_markers");
        if (ura != NULL) {
            size_t nu = json_arr_len(ura);
            out->has_ura = 1;
            for (size_t i = 0; i < nu && i < RP_MAX_DORA; i++) {
                out->ura[out->n_ura++] =
                    rp_tile_from_str(json_str(json_arr_at(ura, i)));
            }
        }
    } else if (strcmp(type, "ryukyoku") == 0) {
        out->type = RP_EV_RYUKYOKU;
        const json_val *deltas = json_obj_get(doc, "deltas");
        if (deltas != NULL && json_arr_len(deltas) == 4) {
            for (size_t i = 0; i < 4; i++) {
                out->deltas[i] = (int32_t)json_int(json_arr_at(deltas, i), 0);
            }
            out->has_deltas = 1;
        }
    } else if (strcmp(type, "end_kyoku") == 0) {
        out->type = RP_EV_END_KYOKU;
    } else if (strcmp(type, "end_game") == 0) {
        out->type = RP_EV_END_GAME;
    } else {
        /* 未知事件（含 "none"）视为 None：不改变状态。 */
        out->type = RP_EV_NONE;
    }

    json_free(doc);
    return RP_OK;
}
