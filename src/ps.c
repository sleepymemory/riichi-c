/* ps.c —— PlayerState 的生命周期与 JSON -> 事件的粘合层。
 *
 * 状态机本身在 update.c，观测编码在 obs.c（M2 后半段）。这一层只做：
 *   1) calloc / 重置，保证「新的一局」从确定的零态开始；
 *   2) 把一行 mjai JSON 解析成 rp_event，再交给 rp_ps_apply。
 *
 * 为什么不在 update.c 里直接解析 JSON：Rust 版本用 serde 反序列化后走
 * `update_json`，解析失败与状态非法是两类错误。拆开后 C 侧也能分别给出
 * RP_ERR_PARSE / RP_ERR_STATE，差分时更容易定位。
 */
#include "rp_internal.h"

#include <stdlib.h>

/* 新建一个座位状态。失败返回 NULL（calloc 失败）。 */
struct rp_ps *rp_ps_alloc(struct rp_ctx *ctx, uint8_t seat)
{
    if (seat >= RP_PLAYERS) {
        return NULL;
    }
    struct rp_ps *ps = (struct rp_ps *)calloc(1, sizeof(*ps));
    if (ps == NULL) {
        return NULL;
    }
    ps->ctx = ctx;
    ps->player_id = seat;
    rp_ps_reset(ps);
    return ps;
}

/* 回到「还没有 start_kyoku」的状态。
 *
 * 注意保留 ctx / player_id：它们是句柄身份，不属于对局状态。
 * last_self_tsumo / last_kawa_tile 用 -1 表示「无」，因为 0 也是合法牌。
 */
void rp_ps_reset(struct rp_ps *ps)
{
    struct rp_ctx *ctx = ps->ctx;
    uint8_t seat = ps->player_id;
    memset(ps, 0, sizeof(*ps));
    ps->ctx = ctx;
    ps->player_id = seat;
    ps->last_self_tsumo = -1;
    ps->last_kawa_tile = -1;
    ps->tehai_len_div3 = 4;
    ps->tiles_left = 70;
}

int rp_ps_new(rp_ctx *ctx, uint8_t seat, rp_ps **out)
{
    if (out == NULL) {
        return RP_ERR_INVALID_ARG;
    }
    *out = NULL;
    if (ctx == NULL || seat >= RP_PLAYERS) {
        return rp__fail(ctx, RP_ERR_INVALID_ARG,
                        "rp_ps_new: bad ctx or seat %u", (unsigned)seat);
    }
    struct rp_ps *ps = rp_ps_alloc(ctx, seat);
    if (ps == NULL) {
        return rp__fail(ctx, RP_ERR_OOM, "rp_ps_new: out of memory");
    }
    *out = ps;
    return RP_OK;
}

void rp_ps_free(rp_ps *ps)
{
    free(ps);
}

int rp_ps_update(rp_ps *ps, const char *mjai_json, rp_cans *cans)
{
    if (ps == NULL || mjai_json == NULL) {
        return RP_ERR_INVALID_ARG;
    }
    rp_event ev;
    memset(&ev, 0, sizeof(ev));
    char err[RP_ERRBUF_LEN];
    err[0] = '\0';

    pthread_mutex_lock(&ps->ctx->lock);
    if (rp_mjai_parse(mjai_json, &ev, err, sizeof(err)) != RP_OK) {
        pthread_mutex_unlock(&ps->ctx->lock);
        return rp__fail(ps->ctx, RP_ERR_PARSE, "mjai parse: %s", err);
    }
    int rc = rp_ps_apply(ps, &ev, cans);
    pthread_mutex_unlock(&ps->ctx->lock);
    return rc;
}

int rp_ps_update_n(rp_ps *const *ps, int n, const char *mjai_json,
                   rp_cans *cans)
{
    if (ps == NULL || n <= 0 || mjai_json == NULL) {
        return RP_ERR_INVALID_ARG;
    }
    rp_ctx *ctx = ps[0] != NULL ? ps[0]->ctx : NULL;
    if (ctx == NULL) {
        return RP_ERR_INVALID_ARG;
    }
    for (int i = 0; i < n; i++) {
        if (ps[i] == NULL || ps[i]->ctx != ctx) {
            return rp__fail(ctx, RP_ERR_INVALID_ARG,
                            "rp_ps_update_n: ps[%d] belongs to another ctx", i);
        }
    }

    /* 解析不依赖任何状态，放在锁外做。 */
    rp_event ev;
    memset(&ev, 0, sizeof(ev));
    char err[RP_ERRBUF_LEN];
    err[0] = '\0';
    if (rp_mjai_parse(mjai_json, &ev, err, sizeof(err)) != RP_OK) {
        return rp__fail(ctx, RP_ERR_PARSE, "mjai parse: %s", err);
    }

    pthread_mutex_lock(&ctx->lock);
    for (int i = 0; i < n; i++) {
        int rc = rp_ps_apply(ps[i], &ev, cans != NULL ? &cans[i] : NULL);
        if (rc != RP_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return rc;
        }
    }
    pthread_mutex_unlock(&ctx->lock);
    return RP_OK;
}
