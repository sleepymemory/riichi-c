/* ctx.c —— 上下文、错误缓冲与版本查询。 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "rp.h"
#include "rp_internal.h"

#define RP_ABI_VERSION 1u
#define RP_LIB_VERSION "0.1.0"

static const char rp_err_none[] = "no error";
static const char rp_err_noctx[] = "rp_ctx is NULL";

int rp__fail(rp_ctx *ctx, int code, const char *fmt, ...)
{
    if (ctx != NULL) {
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(ctx->err, sizeof ctx->err, fmt, ap);
        va_end(ap);
    }
    return code;
}

uint32_t rp_abi_version(void) { return RP_ABI_VERSION; }

const char *rp_version_string(void) { return RP_LIB_VERSION; }

uint32_t rp_obs_shape(uint32_t version, uint32_t *h, uint32_t *w)
{
    /* 与 libriichi/consts.rs 的 obs_shape 一一对应。 */
    switch (version) {
    case 1:
        if (h) *h = 938;
        if (w) *w = 34;
        return 938 * 34;
    case 2:
        if (h) *h = 942;
        if (w) *w = 34;
        return 942 * 34;
    case 3:
        if (h) *h = 934;
        if (w) *w = 34;
        return 934 * 34;
    case 4:
        if (h) *h = 1012;
        if (w) *w = 34;
        return 1012 * 34;
    default:
        if (h) *h = 0;
        if (w) *w = 0;
        return 0;
    }
}

int rp_init(rp_ctx **out, const rp_config *cfg)
{
    if (out == NULL) return RP_ERR_INVALID_ARG;
    *out = NULL;

    uint32_t ver = 4;
    if (cfg != NULL) {
        if (cfg->flags != 0) return rp__fail(NULL, RP_ERR_INVALID_ARG,
                                             "rp_config.flags must be 0");
        if (cfg->obs_version != 0) ver = cfg->obs_version;
    }
    if (rp_obs_shape(ver, NULL, NULL) == 0)
        return rp__fail(NULL, RP_ERR_UNSUPPORTED,
                        "unsupported obs_version %u (expected 1..4)", ver);

    rp_ctx *ctx = calloc(1, sizeof *ctx);
    if (ctx == NULL) return rp__fail(NULL, RP_ERR_OOM, "calloc(rp_ctx) failed");
    if (pthread_mutex_init(&ctx->lock, NULL) != 0) {
        free(ctx);
        return rp__fail(NULL, RP_ERR_INTERNAL, "pthread_mutex_init failed");
    }
    ctx->obs_version = ver;
    snprintf(ctx->err, sizeof ctx->err, "%s", rp_err_none);
    *out = ctx;
    return RP_OK;
}

void rp_free(rp_ctx *ctx)
{
    if (ctx == NULL) {
        return;
    }
    pthread_mutex_destroy(&ctx->lock);
    free(ctx);
}

const char *rp_last_error(const rp_ctx *ctx)
{
    if (ctx == NULL) return rp_err_noctx;
    return ctx->err;
}
