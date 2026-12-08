/* arena.h —— 锁步对局状态机（BoardState + Game 的 C 移植）。
 *
 * 上游对应 libriichi/src/arena/{board,game}.rs。这一层只负责"规则流程"：
 * 发牌、摸打、鸣牌、立直、和牌结算、流局、连庄/进局，以及把每个事件
 * 广播给四家的 PlayerState。策略（选哪个动作）由调用方在 commit 阶段
 * 通过 rp_decision / rp_reaction 喂回来。
 *
 * 设计要点：
 *   - 一次 poll 返回"所有能行动座位"的观测和掩码；调用方对这些座位
 *     做一次批量推理，再 commit 回动作；
 *   - 日志是流式写出的（gzip JSONL），与上游 dump_json_log 的行序一致；
 *   - 不做 oracle 观测（invisible state），这是给分布式训练用的，M6 不需要。
 */
#ifndef RP_ARENA_H
#define RP_ARENA_H

#include "internal.h"
#include "mjaiw.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum rp_arena_result {
    RP_ARENA_IN_GAME = 0,
    RP_ARENA_END = 1,
    RP_ARENA_ERROR = -1
} rp_arena_result;

typedef struct rp_game rp_game;
typedef struct rp_board rp_board;

/* 一个座位的决策输入。obs/mask 指向 game 内部的缓冲，下一次 poll 前有效。
 * kan_obs/kan_mask 只在“可暗杠或可加杠”时非 NULL，语义是 0..33 选杠牌。 */
typedef struct rp_decision {
    int seat;
    const float *obs;   /* RP_OBS_H * RP_OBS_W */
    const uint8_t *mask; /* RP_ACTION_SPACE */
    const float *kan_obs;
    const uint8_t *kan_mask;
    int last_self_tsumo; /* -1 = 无摸牌 */
    int shanten;
    int at_furiten;
    rp_cans cans;        /* 本座位的候选动作，供脚本策略/调试使用 */
    int last_kawa_tile;  /* -1 = 无 */
    uint8_t akas_in_hand[3];
    uint8_t ankan[4];
    int n_ankan;
    uint8_t kakan[4];
    int n_kakan;
} rp_decision;

/* 一个座位的动作。meta 可空；has_meta=0 表示写日志时不带 meta（如 tsumogiri）。
 * kan_meta 用于杠选择时的嵌套 meta。 */
typedef struct rp_reaction {
    int seat;
    rp_event ev;
    int has_meta;
    rp_meta meta;
    int has_kan_meta;
    rp_meta kan_meta;
} rp_reaction;

/* 用动作下标（0..45）表达的一个座位动作。kan_tile 只在杠选择时用（否则 -1）。 */
typedef struct rp_action {
    int game;   /* session 用；单局接口忽略 */
    int seat;
    int action;
    int kan_tile;
} rp_action;

/* 新建一局（天凤半庄：length=8，初始 25000）。obs_version 决定观测行数。
 * names 可为 NULL（写日志时用 "p0".."p3"）。 */
rp_game *rp_game_new(char names[4][32], int obs_version,
                     char *err, size_t errlen);
void rp_game_free(rp_game *g);

/* 深拷贝当前对局状态（搜索用）。clone 共享 ctx、不写日志，
 * 由 rp_game_free 释放。 */
int rp_game_clone(const rp_game *src, rp_game **out, char *err, size_t errlen);

/* gzip 级别 1..9（默认 9）。训练日志可用 3 左右换吞吐。 */
void rp_game_set_gzip_level(rp_game *g, int level);

/* need=0 时 poll 只算掩码、不编码观测（策略只看掩码时用，省一遍张量）。 */
void rp_game_set_need_obs(rp_game *g, int need);

/* 开始一局：写 start_game，按 seed 发第一局的牌。
 * log_path 为 gzip 日志路径；传 NULL 表示只序列化、不压缩落盘（基准测试用）。 */
int rp_game_start(rp_game *g, uint64_t seed_nonce, uint64_t seed_key,
                  const char *log_path, char *err, size_t errlen);

/* 推进到下一个决策点。
 * 返回 IN_GAME 时 dec[0..*n_dec) 有效；END 时本局已结束（需要再调用
 * rp_game_commit 做最终结算）；ERROR 时 err 有信息。 */
rp_arena_result rp_game_poll(rp_game *g, rp_decision *dec, int *n_dec,
                             char *err, size_t errlen);

/* 提交决策点上各座位的动作。下一次 poll 会应用这些动作。
 * 只在 IN_GAME 之后调用；actions 数量应与上一轮 *n_dec 一致。 */
int rp_game_commit(rp_game *g, const rp_reaction *react, int n,
                   char *err, size_t errlen);

/* 按动作下标提交（内部调用 rp_action_to_event），用于搜索/评测驱动。
 * 每个 seat 必须出现在上一轮 poll 的决策里。 */
int rp_game_commit_actions(rp_game *g, const rp_action *acts, int n,
                           char *err, size_t errlen);

int rp_game_ended(const rp_game *g);
int rp_game_kyoku(const rp_game *g);
const int32_t *rp_game_scores(const rp_game *g); /* 终局得分（END 后有效） */
/* 当前分数（进行中为实时分数，结束后为终局分数）。 */
void rp_game_live_scores(const rp_game *g, int32_t out[4]);

/* 0..45 动作下标 -> mjai 事件（语义见 agent/mortal.rs）。
 * 返回 1 表示事件有效，0 表示该动作在当前状态下非法（out 置为 RP_EV_NONE）。
 * 与 tools/selfplay.c 的 ONNX 路径共用同一份映射。 */
int rp_action_to_event(const rp_decision *d, int action, int kan_tile,
                       rp_event *out);

#ifdef __cplusplus
}
#endif

#endif /* RP_ARENA_H */
