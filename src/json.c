/* json.c —— 递归下降的极简 JSON 解析器。
 *
 * 语法覆盖 RFC 8259 的常用子集：object / array / string / number /
 * true / false / null。字符串支持 \" \\ \/ \b \f \n \r \t 和 \uXXXX
 * （转成 UTF-8）。错误信息写回 err，方便定位坏日志行。
 */
#include "json.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define JSON_MAX_DEPTH 64

typedef struct json_parser {
    const char *begin;
    const char *p;
    const char *end;
    char *err;
    size_t errlen;
    int depth;
} json_parser;

static void set_err(json_parser *ps, const char *msg)
{
    if (ps->err != NULL && ps->errlen > 0 && ps->err[0] == '\0') {
        (void)snprintf(ps->err, ps->errlen, "%s at offset %ld", msg,
                       (long)(ps->p - ps->begin));
    }
}

static void skip_ws(json_parser *ps)
{
    while (ps->p < ps->end) {
        char c = *ps->p;
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
            ps->p++;
        } else {
            break;
        }
    }
}

static json_val *new_val(uint8_t type)
{
    json_val *v = (json_val *)calloc(1, sizeof(*v));
    if (v != NULL) {
        v->type = type;
    }
    return v;
}

static json_val *parse_value(json_parser *ps);

/* 把 \uXXXX 码点编码成 UTF-8，返回写入字节数。 */
static size_t utf8_encode(uint32_t cp, char *out)
{
    if (cp < 0x80) {
        out[0] = (char)cp;
        return 1;
    }
    if (cp < 0x800) {
        out[0] = (char)(0xC0 | (cp >> 6));
        out[1] = (char)(0x80 | (cp & 0x3F));
        return 2;
    }
    if (cp < 0x10000) {
        out[0] = (char)(0xE0 | (cp >> 12));
        out[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
        out[2] = (char)(0x80 | (cp & 0x3F));
        return 3;
    }
    out[0] = (char)(0xF0 | (cp >> 18));
    out[1] = (char)(0x80 | ((cp >> 12) & 0x3F));
    out[2] = (char)(0x80 | ((cp >> 6) & 0x3F));
    out[3] = (char)(0x80 | (cp & 0x3F));
    return 4;
}

static int hex4(const char *p, uint32_t *out)
{
    uint32_t v = 0;
    for (int i = 0; i < 4; i++) {
        char c = p[i];
        uint32_t d;
        if (c >= '0' && c <= '9') {
            d = (uint32_t)(c - '0');
        } else if (c >= 'a' && c <= 'f') {
            d = (uint32_t)(c - 'a' + 10);
        } else if (c >= 'A' && c <= 'F') {
            d = (uint32_t)(c - 'A' + 10);
        } else {
            return 0;
        }
        v = (v << 4) | d;
    }
    *out = v;
    return 1;
}

/* 解析字符串字面量（当前位置必须是 '"'）。返回 malloc 的 C 字符串。 */
static char *parse_string_raw(json_parser *ps, size_t *out_len)
{
    if (ps->p >= ps->end || *ps->p != '"') {
        set_err(ps, "expected string");
        return NULL;
    }
    ps->p++;
    /* 先按剩余长度分配，最坏情况和原始一样长；\u 转 UTF-8 不会变长超过
     * 6 字节，但原 6 字节 -> 最多 4 字节，所以够用。 */
    size_t cap = (size_t)(ps->end - ps->p) + 1;
    char *buf = (char *)malloc(cap);
    if (buf == NULL) {
        set_err(ps, "out of memory");
        return NULL;
    }
    size_t n = 0;
    while (ps->p < ps->end) {
        unsigned char c = (unsigned char)*ps->p++;
        if (c == '"') {
            buf[n] = '\0';
            if (out_len != NULL) {
                *out_len = n;
            }
            return buf;
        }
        if (c == '\\') {
            if (ps->p >= ps->end) {
                break;
            }
            char e = *ps->p++;
            switch (e) {
            case '"': buf[n++] = '"'; break;
            case '\\': buf[n++] = '\\'; break;
            case '/': buf[n++] = '/'; break;
            case 'b': buf[n++] = '\b'; break;
            case 'f': buf[n++] = '\f'; break;
            case 'n': buf[n++] = '\n'; break;
            case 'r': buf[n++] = '\r'; break;
            case 't': buf[n++] = '\t'; break;
            case 'u': {
                if ((size_t)(ps->end - ps->p) < 4) {
                    free(buf);
                    set_err(ps, "truncated \\u escape");
                    return NULL;
                }
                uint32_t cp = 0;
                if (!hex4(ps->p, &cp)) {
                    free(buf);
                    set_err(ps, "invalid \\u escape");
                    return NULL;
                }
                ps->p += 4;
                /* 代理对：当作普通码点处理（mjai 日志里不会出现）。 */
                n += utf8_encode(cp, buf + n);
                break;
            }
            default:
                free(buf);
                set_err(ps, "invalid escape");
                return NULL;
            }
            continue;
        }
        buf[n++] = (char)c;
    }
    free(buf);
    set_err(ps, "unterminated string");
    return NULL;
}

static json_val *parse_number(json_parser *ps)
{
    const char *start = ps->p;
    if (ps->p < ps->end && *ps->p == '-') {
        ps->p++;
    }
    int is_int = 1;
    while (ps->p < ps->end) {
        char c = *ps->p;
        if (c >= '0' && c <= '9') {
            ps->p++;
        } else if (c == '.' || c == 'e' || c == 'E' || c == '+' || c == '-') {
            is_int = 0;
            ps->p++;
        } else {
            break;
        }
    }
    if (ps->p == start) {
        set_err(ps, "invalid number");
        return NULL;
    }
    char tmp[64];
    size_t n = (size_t)(ps->p - start);
    if (n >= sizeof(tmp)) {
        set_err(ps, "number too long");
        return NULL;
    }
    memcpy(tmp, start, n);
    tmp[n] = '\0';
    json_val *v = new_val(JSON_NUM);
    if (v == NULL) {
        set_err(ps, "out of memory");
        return NULL;
    }
    v->u.num.d = strtod(tmp, NULL);
    v->u.num.i = (int64_t)v->u.num.d;
    v->u.num.is_int = is_int;
    return v;
}

static json_val *parse_array(json_parser *ps)
{
    ps->p++; /* '[' */
    json_val *v = new_val(JSON_ARR);
    if (v == NULL) {
        set_err(ps, "out of memory");
        return NULL;
    }
    size_t cap = 4;
    v->u.arr.items = (json_val **)malloc(cap * sizeof(json_val *));
    if (v->u.arr.items == NULL) {
        free(v);
        set_err(ps, "out of memory");
        return NULL;
    }
    skip_ws(ps);
    if (ps->p < ps->end && *ps->p == ']') {
        ps->p++;
        return v;
    }
    for (;;) {
        json_val *item = parse_value(ps);
        if (item == NULL) {
            json_free(v);
            return NULL;
        }
        if (v->u.arr.len == cap) {
            cap *= 2;
            json_val **grown = (json_val **)realloc(v->u.arr.items,
                                                     cap * sizeof(json_val *));
            if (grown == NULL) {
                json_free(item);
                json_free(v);
                set_err(ps, "out of memory");
                return NULL;
            }
            v->u.arr.items = grown;
        }
        v->u.arr.items[v->u.arr.len++] = item;
        skip_ws(ps);
        if (ps->p < ps->end && *ps->p == ',') {
            ps->p++;
            skip_ws(ps);
            continue;
        }
        if (ps->p < ps->end && *ps->p == ']') {
            ps->p++;
            return v;
        }
        json_free(v);
        set_err(ps, "expected ',' or ']'");
        return NULL;
    }
}

static json_val *parse_object(json_parser *ps)
{
    ps->p++; /* '{' */
    json_val *v = new_val(JSON_OBJ);
    if (v == NULL) {
        set_err(ps, "out of memory");
        return NULL;
    }
    size_t cap = 8;
    v->u.obj.keys = (char **)calloc(cap, sizeof(char *));
    v->u.obj.vals = (json_val **)calloc(cap, sizeof(json_val *));
    if (v->u.obj.keys == NULL || v->u.obj.vals == NULL) {
        json_free(v);
        set_err(ps, "out of memory");
        return NULL;
    }
    skip_ws(ps);
    if (ps->p < ps->end && *ps->p == '}') {
        ps->p++;
        return v;
    }
    for (;;) {
        skip_ws(ps);
        size_t klen = 0;
        char *key = parse_string_raw(ps, &klen);
        (void)klen;
        if (key == NULL) {
            json_free(v);
            return NULL;
        }
        skip_ws(ps);
        if (ps->p >= ps->end || *ps->p != ':') {
            free(key);
            json_free(v);
            set_err(ps, "expected ':'");
            return NULL;
        }
        ps->p++;
        json_val *val = parse_value(ps);
        if (val == NULL) {
            free(key);
            json_free(v);
            return NULL;
        }
        if (v->u.obj.len == cap) {
            cap *= 2;
            char **gk = (char **)realloc(v->u.obj.keys, cap * sizeof(char *));
            json_val **gv = (json_val **)realloc(v->u.obj.vals,
                                                 cap * sizeof(json_val *));
            if (gk == NULL || gv == NULL) {
                free(key);
                json_free(val);
                json_free(v);
                set_err(ps, "out of memory");
                return NULL;
            }
            v->u.obj.keys = gk;
            v->u.obj.vals = gv;
        }
        v->u.obj.keys[v->u.obj.len] = key;
        v->u.obj.vals[v->u.obj.len] = val;
        v->u.obj.len++;
        skip_ws(ps);
        if (ps->p < ps->end && *ps->p == ',') {
            ps->p++;
            continue;
        }
        if (ps->p < ps->end && *ps->p == '}') {
            ps->p++;
            return v;
        }
        json_free(v);
        set_err(ps, "expected ',' or '}'");
        return NULL;
    }
}

static int match_lit(json_parser *ps, const char *lit)
{
    size_t n = strlen(lit);
    if ((size_t)(ps->end - ps->p) < n) {
        return 0;
    }
    if (memcmp(ps->p, lit, n) != 0) {
        return 0;
    }
    ps->p += n;
    return 1;
}

static json_val *parse_value(json_parser *ps)
{
    skip_ws(ps);
    if (ps->p >= ps->end) {
        set_err(ps, "unexpected end of input");
        return NULL;
    }
    if (ps->depth++ > JSON_MAX_DEPTH) {
        set_err(ps, "nesting too deep");
        return NULL;
    }
    json_val *v = NULL;
    char c = *ps->p;
    if (c == '{') {
        v = parse_object(ps);
    } else if (c == '[') {
        v = parse_array(ps);
    } else if (c == '"') {
        size_t len = 0;
        char *s = parse_string_raw(ps, &len);
        if (s != NULL) {
            v = new_val(JSON_STR);
            if (v == NULL) {
                free(s);
                set_err(ps, "out of memory");
            } else {
                v->u.str.s = s;
                v->u.str.len = len;
            }
        }
    } else if (c == 't' && match_lit(ps, "true")) {
        v = new_val(JSON_BOOL);
        if (v != NULL) {
            v->u.b = 1;
        }
    } else if (c == 'f' && match_lit(ps, "false")) {
        v = new_val(JSON_BOOL);
        if (v != NULL) {
            v->u.b = 0;
        }
    } else if (c == 'n' && match_lit(ps, "null")) {
        v = new_val(JSON_NULL);
    } else {
        v = parse_number(ps);
    }
    ps->depth--;
    return v;
}

json_val *json_parse(const char *text, char *err, size_t errlen)
{
    json_parser ps;
    ps.begin = text;
    ps.p = text;
    ps.end = text + strlen(text);
    ps.err = err;
    ps.errlen = errlen;
    ps.depth = 0;
    if (err != NULL && errlen > 0) {
        err[0] = '\0';
    }
    json_val *v = parse_value(&ps);
    if (v == NULL) {
        return NULL;
    }
    skip_ws(&ps);
    if (ps.p != ps.end) {
        /* 允许尾随空白之外的垃圾吗？不允许，避免静默吞错。 */
        json_free(v);
        set_err(&ps, "trailing characters");
        return NULL;
    }
    return v;
}

void json_free(json_val *v)
{
    if (v == NULL) {
        return;
    }
    switch (v->type) {
    case JSON_STR:
        free(v->u.str.s);
        break;
    case JSON_ARR:
        for (size_t i = 0; i < v->u.arr.len; i++) {
            json_free(v->u.arr.items[i]);
        }
        free(v->u.arr.items);
        break;
    case JSON_OBJ:
        for (size_t i = 0; i < v->u.obj.len; i++) {
            free(v->u.obj.keys[i]);
            json_free(v->u.obj.vals[i]);
        }
        free(v->u.obj.keys);
        free(v->u.obj.vals);
        break;
    default:
        break;
    }
    free(v);
}

const json_val *json_obj_get(const json_val *obj, const char *key)
{
    if (obj == NULL || obj->type != JSON_OBJ) {
        return NULL;
    }
    for (size_t i = 0; i < obj->u.obj.len; i++) {
        if (strcmp(obj->u.obj.keys[i], key) == 0) {
            return obj->u.obj.vals[i];
        }
    }
    return NULL;
}

const char *json_str(const json_val *v)
{
    if (v == NULL || v->type != JSON_STR) {
        return NULL;
    }
    return v->u.str.s;
}

int64_t json_int(const json_val *v, int64_t dflt)
{
    if (v == NULL || v->type != JSON_NUM) {
        return dflt;
    }
    return v->u.num.i;
}

double json_num(const json_val *v, double dflt)
{
    if (v == NULL || v->type != JSON_NUM) {
        return dflt;
    }
    return v->u.num.d;
}

int json_bool(const json_val *v, int dflt)
{
    if (v == NULL || v->type != JSON_BOOL) {
        return dflt;
    }
    return v->u.b;
}

size_t json_arr_len(const json_val *v)
{
    if (v == NULL || v->type != JSON_ARR) {
        return 0;
    }
    return v->u.arr.len;
}

const json_val *json_arr_at(const json_val *v, size_t i)
{
    if (v == NULL || v->type != JSON_ARR || i >= v->u.arr.len) {
        return NULL;
    }
    return v->u.arr.items[i];
}
