/* mjaiw.h —— rp_event ➜ 一行 mjai JSON。
 *
 * 输出格式对齐 libriichi/src/mjai/event.rs 的 serde 序列化（字段顺序、
 * 可选字段的取舍）。`meta` 是上游的扩展字段，只在自对弈时记录推理结果，
 * 不影响协议本身。
 */
#ifndef RP_MJAIW_H
#define RP_MJAIW_H

#include "jsonw.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct rp_event;

/* 一条事件的元数据（上游 EventExt.meta）。全部可选，用 has_* 控制是否写出。 */
typedef struct rp_meta {
    int n_q; /* 0 = 不写 q_values */
    const float *q;
    int has_mask;
    uint64_t mask_bits;
    int has_greedy;
    int is_greedy;
    int has_batch;
    int batch_size;
    int has_eval;
    uint64_t eval_time_ns;
    int has_shanten;
    int shanten;
    int has_furiten;
    int at_furiten;
    const struct rp_meta *kan_select; /* 杠选择时的第二层 meta，可为 NULL */
} rp_meta;

/* 写一条事件（不含 meta）。返回 0 成功，-1 = 内存不足 / 未知事件。 */
int rp_mjai_write_event(rp_buf *b, const struct rp_event *ev);

/* 在已写好的事件尾部追加 ,"meta":{...}。必须在事件的 '}' 之前调用；
 * 这里直接写 ",meta":{...} 片段，由调用方负责拼接顺序。 */
void rp_mjai_write_meta(rp_buf *b, const rp_meta *meta);

#ifdef __cplusplus
}
#endif

#endif /* RP_MJAIW_H */
