/* session.h —— 向量化对局环境（N 局锁步），给强化学习采样用。
 *
 * 设计：
 *   - 一个 session 持有 N 个独立的 rp_game，每个 game 有独立的种子和日志；
 *   - poll 一次返回“所有并行局当前能行动座位”的决策，调用方拼成一个
 *     大 batch 送 GPU 推理；
 *   - commit 把动作按 game 分组写回，继续推进；
 *   - 训练模式 refill=1：一局结束后自动用新种子补满，采样不中断；
 *   - 评测模式 refill=0：跑完所有初始局后 done。
 *
 * 这里不复制 obs：rp_decision.obs 直接指向对应 game 的内部缓冲，
 * 在下次 poll 之前有效。调用方（Python）应当立刻消费或复制。
 *
 * 与 libriichi/src/arena/game.rs 的 BatchGame 对应；区别是这里不做
 * Agent 抽象，策略由调用方在 poll/commit 之间决定。
 */
#ifndef RP_SESSION_H
#define RP_SESSION_H

#include "arena.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RP_SESSION_MAX_GAMES 256

typedef struct rp_session rp_session;

/* 提交给 session 的动作。game 来自 rp_session_game_of，seat 来自
 * rp_decision.seat，action 是 0..45，kan_tile 只在杠选择时用（否则 -1）。 */
typedef struct rp_action {
    int game;
    int seat;
    int action;
    int kan_tile;
} rp_action;

/* 新建 session。refill=1 时局结束后自动补新局；refill=0 时跑完即 done。 */
rp_session *rp_session_new(int n_games, int obs_version, int refill,
                           char names[4][32], char *err, size_t errlen);
void rp_session_free(rp_session *s);

void rp_session_set_need_obs(rp_session *s, int need);
void rp_session_set_gzip_level(rp_session *s, int level);

/* 开始采样。第 i 局用 (nonce_base + i, key_base)。
 * log_template 为 NULL 表示不写日志；含一个 "%d" 时按“局序号”展开。 */
int rp_session_start(rp_session *s, uint64_t nonce_base, uint64_t key_base,
                     const char *log_template, char *err, size_t errlen);

/* 推进到下一批决策点。返回本轮决策数（>=0，0 表示所有局都结束了），
 * 负数表示错误（err 有信息）。决策数组在下次 poll/commit 前有效。 */
int rp_session_poll(rp_session *s, char *err, size_t errlen);

/* 上一轮 poll 的决策数组；*n 返回数量。 */
const rp_decision *rp_session_decisions(const rp_session *s, int *n);

/* 第 i 个决策属于哪个 game（0..n_games-1）。 */
int rp_session_game_of(const rp_session *s, int i);

/* 提交动作；n 必须等于上一轮 poll 的决策数，且逐个对应。 */
int rp_session_commit(rp_session *s, const rp_action *acts, int n,
                      char *err, size_t errlen);

/* refill=0 时全部结束返回 1。 */
int rp_session_done(const rp_session *s);

/* 已完成局数、以及第 idx 个完成局的终局分数（idx < finished）。 */
int rp_session_finished(const rp_session *s);
int rp_session_result(const rp_session *s, int idx, int32_t scores[4]);

/* 清空已记录的结果（不影响正在跑的对局）。 */
void rp_session_clear_results(rp_session *s);

#ifdef __cplusplus
}
#endif

#endif /* RP_SESSION_H */
