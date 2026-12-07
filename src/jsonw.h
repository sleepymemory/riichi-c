/* jsonw.h —— 极简 JSON 输出缓冲。
 *
 * 只服务于「把 rp_event 写成一行 mjai JSON」和日志元数据，不做通用 JSON
 * 序列化。设计：
 *   - 动态字符串缓冲（rp_buf），失败后置 oom，后续写入全部变成 no-op，
 *     调用方只需在最后检查一次；
 *   - 数字用最短可解析形式（int64 / u64 / double 用 "%.9g"），不追求和
 *     serde_json 的浮点排版逐字节一致（meta 不参与差分）；
 *   - 字符串按 JSON 规则转义控制字符。
 */
#ifndef RP_JSONW_H
#define RP_JSONW_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct rp_buf {
    char *data;
    size_t len;
    size_t cap;
    int oom; /* 1 = 之前某次扩容失败，内容不可信 */
} rp_buf;

void rp_buf_init(rp_buf *b);
void rp_buf_free(rp_buf *b);
int rp_buf_reserve(rp_buf *b, size_t extra);

void rp_buf_putc(rp_buf *b, char c);
void rp_buf_puts(rp_buf *b, const char *s);
void rp_buf_put_int(rp_buf *b, int64_t v);
void rp_buf_put_u64(rp_buf *b, uint64_t v);
void rp_buf_put_f32(rp_buf *b, float v); /* 适应 JSON 的十进制，非 0 时带小数点 */
void rp_buf_json_str(rp_buf *b, const char *s); /* 带引号并转义 */
void rp_buf_tile(rp_buf *b, uint8_t tile);      /* 带引号的 "5mr" 之类 */

#ifdef __cplusplus
}
#endif

#endif /* RP_JSONW_H */
