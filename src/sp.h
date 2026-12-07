/* sp.h —— 单机（single-player）麻将期望值计算器。
 *
 * 对应 libriichi/src/algo/sp/{calc,state,candidate,tile}.rs，算法本身是
 * nekobean 的 mahjong-cpp 的 Rust 移植。它在「只有自己、其余三家只提供
 * 已见牌」的假设下，枚举未来 1..17 巡的摸牌/打牌，给出每个候选打法的：
 *
 *   - tenpai_probs[t]  第 t 巡听牌的概率
 *   - win_probs[t]     第 t 巡和了的概率
 *   - exp_values[t]    第 t 巡和了时的期望点数
 *   - required_tiles   进张（能降向听的牌）及剩余枚数
 *
 * 用途：观测 v4 末尾的 SP 段（encode_ev + 进张表 + 51 行概率表）。上游在
 * `single_player_tables()` 里固定用 calc_tegawari=false、calc_shanten_down=false，
 * 因此这里只移植无手变/无向听落し的路径。
 */
#ifndef RP_SP_H
#define RP_SP_H

#include <stdint.h>

struct rp_ps;

#define RP_SP_MAX_TSUMO 17       /* MAX_TSUMOS_LEFT（非 reproduce 版） */
#define RP_SP_MAX_TILES_LEFT 122 /* 34*4-1-13：第一巡已经摸过 1 张 */
#define RP_SP_MAX_CANDS 14       /* 最多 14 种打法 */

typedef struct {
    uint8_t tile;                           /* 打出的牌（可能是赤五 34..36） */
    float tenpai_probs[RP_SP_MAX_TSUMO];
    float win_probs[RP_SP_MAX_TSUMO];
    float exp_values[RP_SP_MAX_TSUMO];
    uint8_t req_tiles[34];                  /* 进张（已 deaka） */
    uint8_t req_counts[34];                 /* 对应剩余枚数 */
    int8_t n_req;                           /* 进张种类数 */
    uint8_t num_required_tiles;             /* 进张总枚数 */
    uint8_t shanten_down;                   /* 是否向听落し */
} rp_sp_cand;

/* 计算当前状态的 SP 表（等价 single_player_tables）。
 * 返回 0 成功；-1 表示上游会返回 Err（tiles_left<4 / 和了形 / 无可摸牌），
 * 此时观测走 fallback 分支。
 * `is_discard_after_riichi` 非空时写 1/0：立直成立后刚摸牌、按已打出该牌处理。 */
int rp_sp_tables(const struct rp_ps *ps, rp_sp_cand *out, int max_out,
                 int *n_out, int *is_discard_after_riichi);

/* 在候选里按 CandidateColumn::NotShantenDown 取最大者的牌 id（已 deaka）。
 * 候选为空时返回 0。 */
int rp_sp_max_required_discard(const rp_sp_cand *c, int n);

/* 里宝牌统计表自检（5×13 个 f32 = 260 字节）。 */
int rp_sp_uradora_ok(void);

#endif /* RP_SP_H */
