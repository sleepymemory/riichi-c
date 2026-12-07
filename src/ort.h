/* ort.h —— ONNX Runtime 推理接入（M5）。
 *
 * 约定：模型输入是一个 f32 张量 [N, obs_h, 34]（obs_h = 1012/934/942/938），
 * 输出里必须有一个最后一维为 46 的张量（q_values / logits），C 侧取该输出
 * 的 argmax（在外层按 mask 过滤）。
 *
 * 上游 Mortal 的权重是 PyTorch checkpoint，需要先导出 ONNX（见 README 的
 * 「ONNX 导出」一节）。本模块用 dlopen 加载 libonnxruntime，因此 librp.a
 * 本身不依赖 ORT，只有真正调用推理时才会加载。
 */
#ifndef RP_ORT_H
#define RP_ORT_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct rp_ort rp_ort;

typedef struct rp_ort_config {
    const char *model_path; /* 必填 */
    int obs_h;              /* 输入行数；0 = 1012（v4） */
    int intra_threads;      /* 每个 session 的线程数；0 = ORT 默认 */
    const char *lib_path;   /* libonnxruntime.so 路径；NULL = 默认查找 */
} rp_ort_config;

/* 打开模型。失败返回负错误码并写 err。 */
int rp_ort_open(rp_ort **out, const rp_ort_config *cfg, char *err, size_t errlen);

/* 对 n 条观测跑一次推理，写出 n×46 的 q 值（调用方分配 q）。
 * obs 是 n 个 [obs_h,34] 连续 f32。返回 0 或负错误码。
 * 若模型只有一个 obs 输入（我们自导出的模型），用这个函数即可。 */
int rp_ort_q_values(rp_ort *o, const float *obs, int n, float *q,
                    char *err, size_t errlen);

/* 带 mask 输入的版本：社区导出的 Mortal ONNX（obs + mask bool[N,46]）用这个。
 * mask 是 n×46 的 0/1 字节；模型没有 mask 输入时 mask 可为 NULL。
 * 模型要求 mask 而 mask==NULL，返回 RP_ERR_INVALID_ARG。 */
int rp_ort_q_values_masked(rp_ort *o, const float *obs, const unsigned char *mask,
                           int n, float *q, char *err, size_t errlen);

/* 模型是否需要 mask 输入（1 = 需要）。 */
int rp_ort_has_mask(const rp_ort *o);

void rp_ort_close(rp_ort *o);

#ifdef __cplusplus
}
#endif

#endif /* RP_ORT_H */
