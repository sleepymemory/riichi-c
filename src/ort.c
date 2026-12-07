/* ort.c —— ONNX Runtime C API 推理封装（M5）。
 *
 * 用 dlopen 加载 libonnxruntime.so，所以 librp.a 不产生硬依赖；只有真正
 * 调用 rp_ort_open 时才需要 .so 存在。
 *
 * 模型约定（见 ort.h）：
 *   输入  1 个 f32 张量，形状 [N, obs_h, 34]
 *   输出  至少一个 f32 张量，最后一维为 46（q_values）
 */
#include "ort.h"

#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "onnxruntime_c_api.h"
#include "rp.h"

struct rp_ort {
    void *dl;
    const OrtApi *api;
    OrtEnv *env;
    OrtSessionOptions *opts;
    OrtSession *sess;
    OrtMemoryInfo *mem;
    OrtAllocator *alloc;
    int obs_h;
    char in_name[128];
    char mask_name[128];
    int has_mask;
    char out_name[128];
};

/* ------------------------------------------------------------------ */
/* 错误处理                                                            */
/* ------------------------------------------------------------------ */

static int ort_fail(struct rp_ort *o, char *err, size_t errlen,
                    const char *what, OrtStatus *st) {
    if (st) {
        const char *msg = o->api->GetErrorMessage(st);
        if (err && errlen) snprintf(err, errlen, "%s: %s", what, msg);
        o->api->ReleaseStatus(st);
    } else if (err && errlen) {
        snprintf(err, errlen, "%s", what);
    }
    return RP_ERR_INTERNAL;
}

static void ignore_status(OrtStatus *st) { (void)st; }

#define ORT_CHECK(o, call, what)                    \
    do {                                            \
        OrtStatus *st_ = (call);                    \
        if (st_) return ort_fail((o), err, errlen, (what), st_); \
    } while (0)

/* ------------------------------------------------------------------ */
/* 加载 onnxruntime                                                    */
/* ------------------------------------------------------------------ */

static void *open_lib(const char *path) {
    static const char *fallbacks[] = {
        "third_party/onnxruntime/lib/libonnxruntime.so",
        "libonnxruntime.so",
        "libonnxruntime.so.1",
        NULL,
    };
    if (path) return dlopen(path, RTLD_NOW | RTLD_LOCAL);
    for (int i = 0; fallbacks[i]; i++) {
        void *h = dlopen(fallbacks[i], RTLD_NOW | RTLD_LOCAL);
        if (h) return h;
    }
    return NULL;
}

/* ------------------------------------------------------------------ */
/* 打开                                                                */
/* ------------------------------------------------------------------ */

static int find_output(rp_ort *o, char *err, size_t errlen) {
    const OrtApi *api = o->api;
    size_t n_out = 0;
    OrtStatus *st = api->SessionGetOutputCount(o->sess, &n_out);
    if (st) return ort_fail(o, err, errlen, "SessionGetOutputCount", st);
    if (n_out == 0) {
        snprintf(err, errlen, "model has no outputs");
        return RP_ERR_INTERNAL;
    }

    for (size_t i = 0; i < n_out; i++) {
        char *name = NULL;
        if (api->SessionGetOutputName(o->sess, i, o->alloc, &name) != NULL) continue;

        OrtTypeInfo *ti = NULL;
        if (api->SessionGetOutputTypeInfo(o->sess, i, &ti) != NULL) {
            ignore_status(api->AllocatorFree(o->alloc, name));
            continue;
        }

        const OrtTensorTypeAndShapeInfo *ts = NULL;
        if (api->CastTypeInfoToTensorInfo(ti, &ts) == NULL && ts) {
            size_t rank = 0;
            if (api->GetDimensionsCount(ts, &rank) == NULL && rank == 2) {
                int64_t dims[2] = {0, 0};
                if (api->GetDimensions(ts, dims, 2) == NULL && dims[1] == 46) {
                    snprintf(o->out_name, sizeof o->out_name, "%s", name);
                    api->ReleaseTypeInfo(ti);
                    ignore_status(api->AllocatorFree(o->alloc, name));
                    return 0;
                }
            }
        }
        api->ReleaseTypeInfo(ti);
        ignore_status(api->AllocatorFree(o->alloc, name));
    }
    snprintf(err, errlen, "no output tensor with last dim 46");
    return RP_ERR_INTERNAL;
}

int rp_ort_open(rp_ort **out, const rp_ort_config *cfg, char *err, size_t errlen) {
    if (!out || !cfg || !cfg->model_path) {
        if (err && errlen) snprintf(err, errlen, "bad args");
        return RP_ERR_INVALID_ARG;
    }
    *out = NULL;

    rp_ort *o = calloc(1, sizeof *o);
    if (!o) return RP_ERR_OOM;
    o->obs_h = cfg->obs_h > 0 ? cfg->obs_h : 1012;

    o->dl = open_lib(cfg->lib_path);
    if (!o->dl) {
        snprintf(err, errlen, "cannot load libonnxruntime: %s", dlerror());
        free(o);
        return RP_ERR_IO;
    }

    const OrtApiBase *(*get_base)(void);
    *(void **)(&get_base) = dlsym(o->dl, "OrtGetApiBase");
    if (!get_base) {
        snprintf(err, errlen, "OrtGetApiBase not found");
        dlclose(o->dl);
        free(o);
        return RP_ERR_IO;
    }
    const OrtApiBase *base = get_base();
    o->api = base->GetApi(ORT_API_VERSION);
    if (!o->api) {
        snprintf(err, errlen, "onnxruntime lib does not support API v%d (lib %s)",
                 ORT_API_VERSION, base->GetVersionString());
        dlclose(o->dl);
        free(o);
        return RP_ERR_STATE;
    }

    const OrtApi *api = o->api;
    ORT_CHECK(o, api->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "mortal-c", &o->env), "CreateEnv");
    ORT_CHECK(o, api->CreateSessionOptions(&o->opts), "CreateSessionOptions");
    if (cfg->intra_threads > 0)
        ORT_CHECK(o, api->SetIntraOpNumThreads(o->opts, cfg->intra_threads),
                  "SetIntraOpNumThreads");
    ORT_CHECK(o, api->SetSessionGraphOptimizationLevel(o->opts, ORT_ENABLE_ALL),
              "SetSessionGraphOptimizationLevel");
    ORT_CHECK(o, api->CreateSession(o->env, cfg->model_path, o->opts, &o->sess),
              "CreateSession");
    ORT_CHECK(o, api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &o->mem),
              "CreateCpuMemoryInfo");
    ORT_CHECK(o, api->GetAllocatorWithDefaultOptions(&o->alloc),
              "GetAllocatorWithDefaultOptions");

    /* 输入：obs = 3 维、最后一维 34；mask（可选）= 2 维、最后一维 46 */
    size_t n_in = 0;
    ORT_CHECK(o, api->SessionGetInputCount(o->sess, &n_in), "SessionGetInputCount");
    int got_in = 0;
    for (size_t i = 0; i < n_in; i++) {
        char *name = NULL;
        OrtTypeInfo *ti = NULL;
        if (api->SessionGetInputName(o->sess, i, o->alloc, &name) != NULL) continue;
        if (api->SessionGetInputTypeInfo(o->sess, i, &ti) != NULL) {
            ignore_status(api->AllocatorFree(o->alloc, name));
            continue;
        }
        const OrtTensorTypeAndShapeInfo *ts = NULL;
        if (api->CastTypeInfoToTensorInfo(ti, &ts) == NULL && ts) {
            size_t rank = 0;
            OrtStatus *st2 = api->GetDimensionsCount(ts, &rank);
            if (st2) { api->ReleaseStatus(st2); }
            if (rank == 3) {
                int64_t dims[3] = {0, 0, 0};
                if (api->GetDimensions(ts, dims, 3) == NULL && dims[2] == 34) {
                    snprintf(o->in_name, sizeof o->in_name, "%s", name);
                    got_in = 1;
                }
            } else if (rank == 2) {
                int64_t dims[2] = {0, 0};
                if (api->GetDimensions(ts, dims, 2) == NULL && dims[1] == 46) {
                    snprintf(o->mask_name, sizeof o->mask_name, "%s", name);
                    o->has_mask = 1;
                }
            }
        }
        api->ReleaseTypeInfo(ti);
        ignore_status(api->AllocatorFree(o->alloc, name));
    }
    if (!got_in) {
        snprintf(err, errlen, "no input tensor [N, obs_h, 34]");
        rp_ort_close(o);
        return RP_ERR_STATE;
    }


    int rc = find_output(o, err, errlen);
    if (rc != 0) {
        rp_ort_close(o);
        return rc;
    }

    *out = o;
    return RP_OK;
}

/* ------------------------------------------------------------------ */
/* 推理                                                                */
/* ------------------------------------------------------------------ */

int rp_ort_q_values_masked(rp_ort *o, const float *obs, const unsigned char *mask,
                           int n, float *q, char *err, size_t errlen) {
    if (!o || !obs || !q || n <= 0) {
        if (err && errlen) snprintf(err, errlen, "bad args");
        return RP_ERR_INVALID_ARG;
    }
    if (o->has_mask && !mask) {
        if (err && errlen) snprintf(err, errlen, "model requires a mask input");
        return RP_ERR_INVALID_ARG;
    }
    const OrtApi *api = o->api;
    int64_t dims[3] = {n, o->obs_h, 34};
    OrtValue *in = NULL, *min = NULL, *outv = NULL;

    OrtStatus *st = api->CreateTensorWithDataAsOrtValue(
        o->mem, (void *)obs, (size_t)n * (size_t)o->obs_h * 34u * sizeof(float),
        dims, 3, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &in);
    if (st) return ort_fail(o, err, errlen, "CreateTensor(input)", st);

    const char *in_names[2] = {o->in_name, o->mask_name};
    const OrtValue *in_vals[2] = {in, NULL};
    size_t n_feed = 1;
    if (o->has_mask) {
        int64_t mdims[2] = {n, 46};
        st = api->CreateTensorWithDataAsOrtValue(
            o->mem, (void *)mask, (size_t)n * 46u,
            mdims, 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL, &min);
        if (st) {
            api->ReleaseValue(in);
            return ort_fail(o, err, errlen, "CreateTensor(mask)", st);
        }
        in_vals[1] = min;
        n_feed = 2;
    }

    const char *out_names[1] = {o->out_name};
    st = api->Run(o->sess, NULL, in_names, in_vals, n_feed,
                  out_names, 1, &outv);
    api->ReleaseValue(in);
    if (min) api->ReleaseValue(min);
    if (st) return ort_fail(o, err, errlen, "Run", st);

    OrtTensorTypeAndShapeInfo *ts = NULL;
    st = api->GetTensorTypeAndShape(outv, &ts);
    if (st) { api->ReleaseValue(outv); return ort_fail(o, err, errlen, "GetTensorTypeAndShape", st); }

    size_t rank = 0;
    st = api->GetDimensionsCount(ts, &rank);
    if (st) { api->ReleaseTensorTypeAndShapeInfo(ts); api->ReleaseValue(outv); return ort_fail(o, err, errlen, "GetDimensionsCount", st); }
    int64_t odims[4] = {0, 0, 0, 0};
    if (rank > 4 || rank < 1) {
        api->ReleaseTensorTypeAndShapeInfo(ts);
        api->ReleaseValue(outv);
        snprintf(err, errlen, "unexpected output rank %zu", rank);
        return RP_ERR_INTERNAL;
    }
    st = api->GetDimensions(ts, odims, rank);
    if (st) { api->ReleaseTensorTypeAndShapeInfo(ts); api->ReleaseValue(outv); return ort_fail(o, err, errlen, "GetDimensions", st); }
    api->ReleaseTensorTypeAndShapeInfo(ts);

    if (odims[rank - 1] != 46) {
        api->ReleaseValue(outv);
        snprintf(err, errlen, "output last dim %lld != 46", (long long)odims[rank - 1]);
        return RP_ERR_STATE;
    }
    for (size_t i = 0; i + 1 < rank; i++) {
        if (odims[i] != (int64_t)n) {
            api->ReleaseValue(outv);
            snprintf(err, errlen, "output batch dim %lld != %d",
                     (long long)odims[i], n);
            return RP_ERR_STATE;
        }
    }

    void *data = NULL;
    st = api->GetTensorMutableData(outv, &data);
    if (st) { api->ReleaseValue(outv); return ort_fail(o, err, errlen, "GetTensorMutableData", st); }
    memcpy(q, data, (size_t)n * 46u * sizeof(float));
    api->ReleaseValue(outv);
    return RP_OK;
}

int rp_ort_q_values(rp_ort *o, const float *obs, int n, float *q,
                    char *err, size_t errlen) {
    if (o && o->has_mask) {
        if (err && errlen) snprintf(err, errlen, "model requires a mask input; use rp_ort_q_values_masked");
        return RP_ERR_INVALID_ARG;
    }
    return rp_ort_q_values_masked(o, obs, NULL, n, q, err, errlen);
}

int rp_ort_has_mask(const rp_ort *o) { return o ? o->has_mask : 0; }

void rp_ort_close(rp_ort *o) {
    if (!o) return;
    if (o->sess) o->api->ReleaseSession(o->sess);
    if (o->opts) o->api->ReleaseSessionOptions(o->opts);
    if (o->mem) o->api->ReleaseMemoryInfo(o->mem);
    if (o->env) o->api->ReleaseEnv(o->env);
    if (o->dl) dlclose(o->dl);
    free(o);
}
