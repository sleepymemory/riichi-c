/* internal.h —— C 移植版的内部数据结构。
 *
 * 这里的内容不对外暴露（调用方只看 include/rp.h）。设计原则：
 *   1. 全部定长，没有隐式 malloc，便于逐位对比和将来做 arena；
 *   2. 字段名尽量沿用 libriichi/src/state/player_state.rs 的命名，方便
 *      两边对照着读代码；
 *   3. 所有 Tile / counts 一律用 u8，赤五单独占 34..36，未知牌 37。
 */
#ifndef RP_STATE_INTERNAL_H
#define RP_STATE_INTERNAL_H

#include "rp.h"
#include "point.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

/* 一家最多能打出多少张牌。理论上 24 张就够（含 None 占位），但 libriichi
 * 的注释提到百万分之一的对局会超过，这里给到 40 留余量。 */
#define RP_MAX_KAWA 40
/* 副露（吃/碰/明杠）最多 4 组，每组最多 4 张。 */
#define RP_MAX_FURO 4
#define RP_MAX_FURO_TILES 4
/* 宝牌指示牌最多 5 张（4 杠 + 初始）。 */
#define RP_MAX_DORA 5
/* 待选杠/加杠的牌最多 3 种。 */
#define RP_MAX_KAN_CANDS 3

/* ---- 牌 ------------------------------------------------------------ */

enum {
    RP_TILE_UNKNOWN = 37,
    RP_TILE_AKA_M = 34, /* 5mr */
    RP_TILE_AKA_P = 35, /* 5pr */
    RP_TILE_AKA_S = 36  /* 5sr */
};

/* 0..33 普通牌，34..36 赤五，37 未知。与 Rust Tile(u8) 完全一致。 */
typedef uint8_t rp_tile;

rp_tile rp_tile_from_str(const char *s);       /* "5mr" -> 34，非法返回 37 */
const char *rp_tile_to_str(rp_tile t);
uint8_t rp_tile_deaka(uint8_t t);              /* 赤五 -> 普通五 */
uint8_t rp_tile_next(uint8_t t);               /* 宝牌指示牌的下一张 */
uint8_t rp_tile_prev(uint8_t t);
int rp_tile_is_aka(uint8_t t);
int rp_tile_is_jihai(uint8_t t);               /* 字牌 */
int rp_tile_is_yaokyuu(uint8_t t);             /* 幺九牌 */

/* ---- mjai 事件 ----------------------------------------------------- */

/* 只保留环境器真正需要的事件；meta 等字段在解析时忽略。 */
typedef enum rp_event_type {
    RP_EV_NONE = 0,
    RP_EV_START_GAME,
    RP_EV_START_KYOKU,
    RP_EV_TSUMO,
    RP_EV_DAHAI,
    RP_EV_CHI,
    RP_EV_PON,
    RP_EV_DAIMINKAN,
    RP_EV_KAKAN,
    RP_EV_ANKAN,
    RP_EV_DORA,
    RP_EV_REACH,
    RP_EV_REACH_ACCEPTED,
    RP_EV_HORA,
    RP_EV_RYUKYOKU,
    RP_EV_END_KYOKU,
    RP_EV_END_GAME
} rp_event_type;

typedef struct rp_event {
    uint8_t type;      /* rp_event_type */
    uint8_t actor;     /* 0xff = 无 */
    uint8_t target;
    uint8_t pai;
    uint8_t consumed[4];
    uint8_t n_consumed;
    uint8_t bakaze;
    uint8_t dora_marker;
    uint8_t kyoku;     /* mjai 语义：从 1 开始 */
    uint8_t honba;
    uint8_t kyotaku;
    uint8_t oya;
    uint8_t tsumogiri;
    int32_t scores[4];
    uint8_t tehais[4][13];
    uint64_t seed_nonce; /* start_game 的 seed，仅记录用 */
    uint64_t seed_key;
    uint8_t has_seed;    /* start_game: seed 是否存在 */
    uint8_t n_names;     /* start_game: 实际写出的名字数（通常 4） */
    char names[4][32];
    uint8_t has_deltas;  /* hora / ryukyoku: deltas 是否存在 */
    int32_t deltas[4];
    uint8_t n_ura;       /* hora: ura_markers 张数 */
    uint8_t has_ura;     /* hora: ura_markers 字段是否存在（空数组也算存在） */
    uint8_t ura[RP_MAX_DORA];
} rp_event;

/* 解析一行 mjai JSON；未知 type 返回 RP_EV_NONE（与 Rust 的 Event::None 一致）。 */
int rp_mjai_parse(const char *json, rp_event *out, char *err, size_t errlen);

/* ---- 状态 ---------------------------------------------------------- */

typedef struct rp_sutehai {
    uint8_t tile;
    uint8_t is_dora;    /* 是否宝牌（仅普通牌面，赤五不算） */
    uint8_t is_tedashi; /* 手切（非摸切） */
    uint8_t is_riichi;  /* 这张是立直宣言牌 */
} rp_sutehai;

typedef struct rp_chipon {
    uint8_t consumed[2];
    uint8_t target;
} rp_chipon;

/* 河里的一个位置。一次鸣牌会先产生一个空的 kawa 位（chi_pon/kan 记录在
 * 下一张打出的牌上），因此 kawa 项允许为空。 */
typedef struct rp_kawa_item {
    uint8_t present;      /* 0 = 占位（鸣牌后空出的位置） */
    uint8_t has_chipon;
    rp_chipon chipon;
    uint8_t kan_len;      /* 0 或 1..4 */
    uint8_t kan[4];
    rp_sutehai sutehai;
} rp_kawa_item;

/* 一组副露，0..4 张。 */
typedef struct rp_set {
    uint8_t len;
    uint8_t tiles[RP_MAX_FURO_TILES];
} rp_set;

struct rp_ctx;

struct rp_ps {
    struct rp_ctx *ctx;
    uint8_t player_id; /* 0..3，绝对座位 */

    /* 手牌（34 种计数，不含赤五；赤五信息在 akas_in_hand）。 */
    uint8_t tehai[34];
    /* 听牌（是否和牌可成，不含役种检查）。 */
    uint8_t waits[34];
    /* 每种牌当前是几张宝牌（指示牌 -> 下一张的映射）。 */
    uint8_t dora_factor[34];
    /* 见过几张（河、副露、宝牌指示牌，自己手牌也算）。 */
    uint8_t tiles_seen[34];
    uint8_t akas_seen[3];

    /* 打牌后 shanten 变化的缓存，用于快速判断切哪张不退向听。 */
    uint8_t keep_shanten_discards[34];
    uint8_t next_shanten_discards[34];
    /* 吃牌后的喰い替え禁止。 */
    uint8_t forbidden_tiles[34];
    /* 自己打过的牌（振听判定）。 */
    uint8_t discarded_tiles[34];

    uint8_t bakaze; /* 场风，27..30 */
    uint8_t jikaze; /* 自风 */
    uint8_t kyoku;  /* 从 0 开始（与 mjai 的 1 起不同） */
    uint8_t honba;
    uint8_t kyotaku;
    int32_t scores[4]; /* 相对座位：scores[0] 是自己 */
    uint8_t rank;      /* 0 = 一位 */
    uint8_t oya;       /* 相对座位 */
    uint8_t is_all_last;
    uint8_t dora_indicators[RP_MAX_DORA];
    uint8_t n_dora_indicators;

    /* 四家的河。kawa_len 与 kawa_overview_len 同步。 */
    rp_kawa_item kawa[4][RP_MAX_KAWA];
    uint8_t kawa_len[4];
    rp_sutehai last_tedashis[4];
    uint8_t has_last_tedashi[4];
    rp_sutehai riichi_sutehais[4];
    uint8_t has_riichi_sutehai[4];

    /* 仅牌面（含赤五）的河流概览；用于观测编码。 */
    uint8_t kawa_overview[4][RP_MAX_KAWA];
    uint8_t kawa_overview_len[4];

    /* 副露概览：每组 0..4 张。 */
    rp_set fuuro_overview[4][RP_MAX_FURO];
    uint8_t fuuro_len[4];
    /* 暗杠：每家最多 4 个，每个记一张牌（已去赤）。 */
    uint8_t ankan_overview[4][4];
    uint8_t ankan_len[4];

    uint8_t riichi_declared[4];
    uint8_t riichi_accepted[4];

    uint8_t at_turn;    /* 自己摸牌次数，用来算巡目 */
    uint8_t tiles_left; /* 剩余自摸牌数 */
    uint8_t intermediate_kan[4];
    uint8_t intermediate_kan_len;
    uint8_t has_intermediate_chipon;
    rp_chipon intermediate_chipon;

    int8_t shanten;

    int16_t last_self_tsumo; /* -1 = 无 */
    int16_t last_kawa_tile;  /* -1 = 无 */
    rp_cans last_cans;

    uint8_t ankan_candidates[RP_MAX_KAN_CANDS];
    uint8_t n_ankan_candidates;
    uint8_t kakan_candidates[RP_MAX_KAN_CANDS];
    uint8_t n_kakan_candidates;
    uint8_t has_chankan_chance;

    uint8_t can_w_riichi;
    uint8_t is_w_riichi;
    uint8_t at_rinshan;
    uint8_t at_ippatsu;
    uint8_t at_furiten;
    uint8_t to_mark_same_cycle_furiten;

    uint8_t kans_on_board;
    uint8_t is_menzen;

    /* 用于和牌役种计算（全部去赤）。 */
    uint8_t chis[4];
    uint8_t n_chis;
    uint8_t pons[4];
    uint8_t n_pons;
    uint8_t minkans[4];
    uint8_t n_minkans;
    uint8_t ankans[4];
    uint8_t n_ankans;

    uint8_t doras_owned[4]; /* 每家持有的宝牌数（赤五也计入） */
    uint8_t doras_seen;
    uint8_t akas_in_hand[3];

    uint8_t tehai_len_div3; /* 手牌组数，4 = 门前 13 张 */
    uint8_t has_next_shanten_discard;
};

/* ---- 对外接口（内部的，供 ps.c / update.c / obs.c 用） -------------- */

struct rp_ps *rp_ps_alloc(struct rp_ctx *ctx, uint8_t seat);
void rp_ps_reset(struct rp_ps *ps);

/* 喂一条已解析事件；cans 可为 NULL。返回错误码。 */
int rp_ps_apply(struct rp_ps *ps, const rp_event *ev, rp_cans *cans);

/* 动作掩码（obs.c，M2a 已实现；观测张量 M2b）。 */
void rp_ps_mask(const rp_ps *ps, int at_kan_select, uint8_t *mask);

/* 观测编码（obs.c，M2b 实现）。 */
int rp_ps_encode(struct rp_ps *ps, int at_kan_select, float *obs, uint8_t *mask);
int rp__ps_agari_points(const struct rp_ps *ps, int is_ron, const uint8_t *ura,
                        int n_ura, rp_point *out);

#ifdef __cplusplus
}
#endif

#endif /* RP_STATE_INTERNAL_H */
