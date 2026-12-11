/* rp.h —— libriichi 环境器的 C11 公共 API。
 *
 * 这个头文件是 C 实现（rp = riichi player）与调用方（自对弈驱动、ONNX
 * Runtime 推理、测试工具）之间唯一的契约。约定：
 *
 *   - 所有函数默认线程安全（v1 用 ctx 内全局锁；调用方无需自己加锁）。
 *   - 出错返回负的错误码，人读信息由 rp_last_error() 取；成功返回 0 或正数。
 *   - 调用方提供输出缓冲区，库内不做隐式分配（除了 rp_ctx / rp_ps 本身）。
 *   - 浮点按 IEEE-754 binary32、逐位可复现：编译时 -ffp-contract=off。
 */
#ifndef RP_H
#define RP_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---- 维度常量（与 libriichi/consts.rs 一致）--------------------------- */

#define RP_PLAYERS 4
/* 观测：v4 是 1012 行 × 34 列，行主序。v1/v2/v3 见 rp_obs_shape()。 */
#define RP_OBS_H 1012
#define RP_OBS_W 34
#define RP_OBS_LEN (RP_OBS_H * RP_OBS_W)
/* 动作空间：0-33 弃牌、34-36 赤五弃牌、37 立直、38-40 吃、41 碰、
 * 42 杠、43 和、44 九种九牌、45 pass。 */
#define RP_ACTION_SPACE 46
/* 完整牌山：起手 52 + 岭上 4 + 宝牌指示 5 + 里宝 5 + 牌墙 70 */
#define RP_WALL_LEN 136

/* ---- 错误码 --------------------------------------------------------- */

enum rp_errno {
    RP_OK = 0,
    RP_ERR_INVALID_ARG = -1,
    RP_ERR_STATE = -2,      /* 当前状态不允许该操作 */
    RP_ERR_OOM = -3,
    RP_ERR_PARSE = -4,      /* mjai JSON 解析失败 */
    RP_ERR_UNSUPPORTED = -5,
    RP_ERR_IO = -6,
    RP_ERR_INTERNAL = -7
};

/* ---- 不透明句柄 ----------------------------------------------------- */

typedef struct rp_ctx rp_ctx;
typedef struct rp_ps rp_ps; /* 单个座位的 PlayerState */

/* ---- 配置 ----------------------------------------------------------- */

typedef struct rp_config {
    uint32_t obs_version; /* 1..4，0 表示默认 4 */
    uint32_t flags;       /* 保留，必须为 0 */
} rp_config;

typedef struct rp_cans {
    uint8_t can_discard, can_chi_low, can_chi_mid, can_chi_high;
    uint8_t can_pon, can_daiminkan, can_kakan, can_ankan;
    uint8_t can_riichi, can_tsumo_agari, can_ron_agari, can_ryukyoku;
    uint8_t target_actor; /* 0xff 表示无 */
} rp_cans;

/* ---- 版本 / 能力查询 ------------------------------------------------ */

uint32_t rp_abi_version(void);
const char *rp_version_string(void);
/* 返回该观测版本的行列数；version 非法返回 0。 */
uint32_t rp_obs_shape(uint32_t version, uint32_t *h, uint32_t *w);

/* ---- 上下文 --------------------------------------------------------- */

int rp_init(rp_ctx **out, const rp_config *cfg);
void rp_free(rp_ctx *ctx);
/* 最近一次失败的描述（ctx 为空时返回静态串）。调用方不得释放。 */
const char *rp_last_error(const rp_ctx *ctx);

/* ---- 牌山 ----------------------------------------------------------- */

/* 复现 Board::init_from_seed。布局见 docs / oracle/FORMAT.md：
 * [0,52) 起手；[52,56) 岭上（尾部先弹）；[56,61) 宝牌指示（尾部先弹）；
 * [61,66) 里宝；[66,136) 牌墙（尾部先弹）。 */
int rp_deal_from_seed(uint64_t nonce, uint64_t key, uint8_t kyoku,
                      uint8_t honba, uint8_t wall[RP_WALL_LEN]);

/* ---- PlayerState ---------------------------------------------------- */

int rp_ps_new(rp_ctx *ctx, uint8_t seat, rp_ps **out);
void rp_ps_free(rp_ps *ps);

/* 喂一条 mjai 事件（单行 JSON）。cans 可为 NULL。 */
int rp_ps_update(rp_ps *ps, const char *mjai_json, rp_cans *cans);

/* 一次解析、多座位应用：n 个 PlayerState 必须来自同一个 ctx。
 * 自对弈里 4 个座位吃的是同一条事件，用这个入口可省掉 3/4 的 JSON 解析，
 * 并且只加一次锁。cans 若不为 NULL，长度须为 n。 */
int rp_ps_update_n(rp_ps *const *ps, int n, const char *mjai_json,
                   rp_cans *cans);

/* 编码观测。obs 长度必须是 RP_OBS_LEN，mask 长度 RP_ACTION_SPACE。
 * 只有当前可行动的座位才允许调用（否则 RP_ERR_STATE）。 */
int rp_ps_encode_obs(rp_ps *ps, int at_kan_select,
                     float *obs, uint8_t *mask);

/* ---- 对局日志输出（M4）--------------------------------------------- */

typedef struct rp_log rp_log;

/* 打开一个 .json.gz 日志文件。成功返回句柄，失败返回 NULL 并写 err。
 * 写出的内容是一行一个 mjai 事件的 gzip 流，可直接被 Mortal 的 dataset 读取。 */
rp_log *rp_log_open(const char *path, char *err, size_t errlen);
/* gzip 压缩级别 1..9（1 最快、9 最小）；不传则用 9，与上游 Compression::best 对齐。 */
rp_log *rp_log_open_level(const char *path, int level, char *err, size_t errlen);

/* 追加一行（会自动补 '\n'）。返回 0 或负错误码。 */
int rp_log_write(rp_log *log, const char *line, size_t len);

/* flush + 关闭；句柄总是被释放。返回 0 或负错误码。 */
int rp_log_close(rp_log *log);

/* ---- 快照（截图/人工标注 → 观测向量用）----------------------------- *
 *
 * 对局中的 PlayerState 是从 mjai 事件流增量推出来的；截图工具只有"当前局面"。
 * 这组接口让人工确认后的局面直接构造出 PlayerState，再走同一个 encode，
 * 保证向量与自对弈里看到的一致。
 *
 * 约定：
 *   - 座位一律"相对"：0=自家，1=下家，2=对家，3=上家。
 *   - 牌面用 0..33（去赤）+ 3 个赤五标记；河流/副露里允许 34..36 表示赤五。
 *   - phase：0=自己摸牌后打牌，1=鸣牌后打牌，2=杠选择，3=别人打牌后的反应（吃碰杠和）。
 */
typedef struct rp_snap_kawa {
    uint8_t tile;        /* 0..36，含赤 */
    uint8_t tsumogiri;   /* 1 = 摸切 */
    uint8_t riichi;      /* 1 = 立直宣言牌 */
    uint8_t called;      /* 1 = 这张被鸣走（河位保留） */
    uint8_t consumed[2]; /* 鸣牌时被吃/碰的两张（含赤，0xff 空） */
    uint8_t kan_len;     /* 0 或 1..4（大明杠时记录杠的 4 张） */
    uint8_t kan[4];
} rp_snap_kawa;

typedef struct rp_snap_meld {
    uint8_t type;        /* 0=吃 1=碰 2=大明杠 3=暗杠 4=加杠 */
    uint8_t from;        /* 来源座位（相对），未知 0xff */
    uint8_t len;
    uint8_t tiles[4];    /* 含赤 */
} rp_snap_meld;

typedef struct rp_snapshot {
    uint8_t bakaze;      /* 27..30 */
    uint8_t jikaze;      /* 27..30 */
    uint8_t kyoku;       /* 1..4（与 mjai 一致） */
    uint8_t honba;
    uint8_t kyotaku;
    int32_t scores[4];   /* 相对座位：scores[0]=自家 */
    uint8_t hand[34];    /* 自家手牌计数（不含赤；赤五按普通五计） */
    uint8_t hand_aka[3]; /* 自家赤五张数 */
    uint8_t n_melds[4];  /* 各家副露数（含暗杠） */
    rp_snap_meld melds[4][4]; /* melds[p][m]；p=0 是自家 */
    uint8_t n_kawa[4];
    rp_snap_kawa kawa[4][40];
    uint8_t dora[5];     /* 宝牌指示牌（可见） */
    uint8_t n_dora;
    uint8_t ura[5];      /* 里宝指示牌（和牌时才有意义） */
    uint8_t n_ura;
    uint8_t wall_left;   /* 剩余壁牌 0..70 */
    uint8_t phase;       /* 0/1/2/3，见上 */
    uint8_t last_tsumo;  /* 刚摸到的牌（含赤），0xff 无 */
    uint8_t last_discard;     /* 反应阶段：别人刚打的牌（含赤），0xff 无 */
    uint8_t last_discard_seat;/* 反应阶段：打牌者相对座位，0xff 无 */
    uint8_t riichi[4];   /* 立直已宣告 */
    uint8_t riichi_accepted[4]; /* 立直已成立 */
    uint8_t doras_seen;  /* 已经见过的宝牌数（含赤），由增量状态保存 */
    uint8_t keep_discards[34]; /* 保持向听的最优切牌（立直后为冻结值） */
    uint8_t next_discards[34]; /* 进向听的最优切牌（立直后为冻结值） */
    uint8_t ippatsu;
} rp_snapshot;

/* 快照 → PlayerState（会重置 ps；cans 返回该时间点的可行动作）。 */
int rp_ps_from_snapshot(rp_ps *ps, const rp_snapshot *s, rp_cans *cans);
/* PlayerState → 快照（用于自检/回放对拍）。 */
int rp_ps_to_snapshot(const rp_ps *ps, rp_snapshot *s);

#ifdef __cplusplus
}
#endif

#endif /* RP_H */
