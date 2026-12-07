/* log.h —— 对局日志写出（gzip 压缩的 JSONL）。
 *
 * 一行一个 mjai 事件，和上游 `GameResult::dump_json_log` +
 * `GzEncoder(Compression::best)` 的产物同构：gunzip 后可以直接喂
 * Mortal 的 dataset。压缩用系统 zlib 的 gz* 接口（运行时通常都有
 * libz.so.1；开发环境不需要 zlib.h，这里自带最小声明）。
 */
#ifndef RP_LOG_H
#define RP_LOG_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct rp_log rp_log;

/* 打开 path 写 gzip 流。成功返回句柄；失败返回 NULL 并写 err。 */
rp_log *rp_log_open(const char *path, char *err, size_t errlen);
/* level 1..9；1 最快、9 最小。默认 rp_log_open 用 9。 */
rp_log *rp_log_open_level(const char *path, int level, char *err, size_t errlen);

/* 追加一行（line 可以不含 '\n'，本函数补上）。返回 0 成功，负数为错误码。 */
int rp_log_write(rp_log *log, const char *line, size_t len);

/* 关闭并 flush。返回 0 成功，负数为错误码；句柄总是被释放。 */
int rp_log_close(rp_log *log);

#ifdef __cplusplus
}
#endif

#endif /* RP_LOG_H */
