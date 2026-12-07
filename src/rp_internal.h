/* rp_internal.h —— 库内部共享定义，不对外暴露。 */
#ifndef RP_INTERNAL_H
#define RP_INTERNAL_H

#include <pthread.h>
#include <stdarg.h>
#include <stdint.h>

#include "rp.h"
#include "internal.h"

#define RP_ERRBUF_LEN 256

struct rp_ctx {
    uint32_t obs_version;
    char err[RP_ERRBUF_LEN];
    /* v1 采用全局锁：一个 ctx 同时只允许一个座位推进状态。
     * 自对弈时 4 个座位串行调用 update 即可，正确性优先；v2 再拆成
     * 每个 rp_ps 一把锁以支持并行。 */
    pthread_mutex_t lock;
};

/* 记录错误并返回 code（总是负值）。 */
int rp__fail(rp_ctx *ctx, int code, const char *fmt, ...);

#endif /* RP_INTERNAL_H */
