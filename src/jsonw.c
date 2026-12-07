/* jsonw.c —— 见 jsonw.h。 */
#include "jsonw.h"

#include "internal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void rp_buf_init(rp_buf *b)
{
    b->data = NULL;
    b->len = 0;
    b->cap = 0;
    b->oom = 0;
}

void rp_buf_free(rp_buf *b)
{
    free(b->data);
    rp_buf_init(b);
}

int rp_buf_reserve(rp_buf *b, size_t extra)
{
    size_t need;
    size_t cap;
    char *p;

    if (b->oom) {
        return -1;
    }
    /* +1 留给结尾的 NUL，调用方可以直接当 C 字符串用。 */
    need = b->len + extra + 1;
    if (need <= b->cap) {
        return 0;
    }
    cap = b->cap != 0 ? b->cap : 256;
    while (cap < need) {
        cap *= 2;
    }
    p = (char *)realloc(b->data, cap);
    if (p == NULL) {
        b->oom = 1;
        return -1;
    }
    b->data = p;
    b->cap = cap;
    return 0;
}

void rp_buf_putc(rp_buf *b, char c)
{
    if (rp_buf_reserve(b, 1) != 0) {
        return;
    }
    b->data[b->len++] = c;
    b->data[b->len] = '\0';
}

void rp_buf_puts(rp_buf *b, const char *s)
{
    size_t n = strlen(s);

    if (rp_buf_reserve(b, n) != 0) {
        return;
    }
    memcpy(b->data + b->len, s, n);
    b->len += n;
    b->data[b->len] = '\0';
}

void rp_buf_put_int(rp_buf *b, int64_t v)
{
    char tmp[32];

    (void)snprintf(tmp, sizeof(tmp), "%lld", (long long)v);
    rp_buf_puts(b, tmp);
}

void rp_buf_put_u64(rp_buf *b, uint64_t v)
{
    char tmp[32];

    (void)snprintf(tmp, sizeof(tmp), "%llu", (unsigned long long)v);
    rp_buf_puts(b, tmp);
}

void rp_buf_put_f32(rp_buf *b, float v)
{
    char tmp[40];
    char *e;
    size_t n;

    /* 9 位有效数字足够 f32 往返；后面补 ".0" 让它看起来仍像浮点。 */
    (void)snprintf(tmp, sizeof(tmp), "%.9g", (double)v);
    if (strchr(tmp, '.') == NULL && strchr(tmp, 'e') == NULL &&
        strchr(tmp, 'E') == NULL && strcmp(tmp, "nan") != 0 &&
        strcmp(tmp, "inf") != 0 && strcmp(tmp, "-inf") != 0) {
        n = strlen(tmp);
        if (n + 3 < sizeof(tmp)) {
            tmp[n] = '.';
            tmp[n + 1] = '0';
            tmp[n + 2] = '\0';
        }
    }
    e = tmp;
    rp_buf_puts(b, e);
}

void rp_buf_json_str(rp_buf *b, const char *s)
{
    static const char hex[] = "0123456789abcdef";

    rp_buf_putc(b, '"');
    if (s != NULL) {
        for (; *s != '\0'; s++) {
            unsigned char c = (unsigned char)*s;

            switch (c) {
            case '"': rp_buf_puts(b, "\\\""); break;
            case '\\': rp_buf_puts(b, "\\\\"); break;
            case '\n': rp_buf_puts(b, "\\n"); break;
            case '\r': rp_buf_puts(b, "\\r"); break;
            case '\t': rp_buf_puts(b, "\\t"); break;
            case '\b': rp_buf_puts(b, "\\b"); break;
            case '\f': rp_buf_puts(b, "\\f"); break;
            default:
                if (c < 0x20) {
                    char esc[7] = {'\\', 'u', '0', '0', hex[c >> 4],
                                   hex[c & 0xF], '\0'};
                    rp_buf_puts(b, esc);
                } else {
                    rp_buf_putc(b, (char)c);
                }
                break;
            }
        }
    }
    rp_buf_putc(b, '"');
}

void rp_buf_tile(rp_buf *b, uint8_t tile)
{
    rp_buf_json_str(b, rp_tile_to_str(tile));
}
