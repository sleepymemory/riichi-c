/* log.c —— 见 log.h。 */
#include "log.h"

#include "rp.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* 最小 zlib 声明：避免依赖 zlib.h（机器上只有运行时库，没有 dev 头）。
 * libz 的 gz* ABI 十几年没变，直接链接 libz.so.1 即可。 */
typedef struct gzFile_s *rp_gzfile;
extern rp_gzfile gzopen(const char *path, const char *mode);
extern int gzwrite(rp_gzfile file, const void *buf, unsigned len);
extern int gzclose(rp_gzfile file);

struct rp_log {
    rp_gzfile gz;
};

rp_log *rp_log_open_level(const char *path, int level, char *err, size_t errlen)
{
    rp_log *log;

    if (path == NULL) {
        if (err != NULL && errlen > 0) {
            (void)snprintf(err, errlen, "log path is NULL");
        }
        return NULL;
    }
    log = (rp_log *)calloc(1, sizeof(*log));
    if (log == NULL) {
        if (err != NULL && errlen > 0) {
            (void)snprintf(err, errlen, "out of memory");
        }
        return NULL;
    }
    /* 默认 9 = 上游 Compression::best；训练日志可用 1..6 换吞吐。 */
    {
        char mode[8];
        if (level < 1) {
            level = 1;
        }
        if (level > 9) {
            level = 9;
        }
        (void)snprintf(mode, sizeof(mode), "wb%d", level);
        log->gz = gzopen(path, mode);
    }
    if (log->gz == NULL) {
        if (err != NULL && errlen > 0) {
            (void)snprintf(err, errlen, "cannot open %s", path);
        }
        free(log);
        return NULL;
    }
    return log;
}

rp_log *rp_log_open(const char *path, char *err, size_t errlen)
{
    return rp_log_open_level(path, 9, err, errlen);
}

int rp_log_write(rp_log *log, const char *line, size_t len)
{
    /* log == NULL 表示“只序列化、不落盘”（基准测试用）。 */
    if (log == NULL) {
        return RP_OK;
    }
    if (line == NULL) {
        return RP_ERR_INVALID_ARG;
    }
    if (len > 0 && gzwrite(log->gz, line, (unsigned)len) != (int)len) {
        return RP_ERR_IO;
    }
    if (gzwrite(log->gz, "\n", 1) != 1) {
        return RP_ERR_IO;
    }
    return RP_OK;
}

int rp_log_close(rp_log *log)
{
    int rc;

    if (log == NULL) {
        return RP_OK;
    }
    rc = gzclose(log->gz);
    free(log);
    return rc == 0 ? RP_OK : RP_ERR_IO;
}
