/* json.h —— 极简 JSON DOM，只为解析 mjai 事件行。
 *
 * 不追求通用：不支持注释、不做数字精度优化、不保留键顺序。事件对象很小
 * （一般 < 1KB），递归分配/释放足够快。若将来要处理整局日志流，可在
 * M5 换成流式 parser。
 */
#ifndef RP_JSON_H
#define RP_JSON_H

#include <stddef.h>
#include <stdint.h>

typedef enum json_type {
    JSON_NULL = 0,
    JSON_BOOL,
    JSON_NUM,
    JSON_STR,
    JSON_ARR,
    JSON_OBJ
} json_type;

typedef struct json_val json_val;

struct json_val {
    uint8_t type;
    union {
        int b;
        struct {
            double d;
            int64_t i;
            int is_int;
        } num;
        struct {
            char *s;
            size_t len;
        } str;
        struct {
            json_val **items;
            size_t len;
        } arr;
        struct {
            char **keys;
            json_val **vals;
            size_t len;
        } obj;
    } u;
};

/* 解析失败返回 NULL，err 里写入人类可读原因。 */
json_val *json_parse(const char *text, char *err, size_t errlen);
void json_free(json_val *v);

const json_val *json_obj_get(const json_val *obj, const char *key);
const char *json_str(const json_val *v);          /* 非字符串返回 NULL */
int64_t json_int(const json_val *v, int64_t dflt);
double json_num(const json_val *v, double dflt);
int json_bool(const json_val *v, int dflt);
size_t json_arr_len(const json_val *v);
const json_val *json_arr_at(const json_val *v, size_t i);

#endif /* RP_JSON_H */
