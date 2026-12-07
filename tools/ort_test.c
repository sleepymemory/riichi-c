// ort_test —— 用导出的 ONNX 模型对拍 q_values（M5 自检）
//
// 用法: ort_test <model.onnx> <obs.bin> <n> <expect.bin> [libonnxruntime.so]
//   obs.bin    n * obs_h * 34 个 f32
//   expect.bin n * 46 个 f32
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "ort.h"

static int read_all(const char *path, void **buf, size_t *len) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    void *p = malloc((size_t)n);
    if (!p) { fclose(f); return -1; }
    if (fread(p, 1, (size_t)n, f) != (size_t)n) { fclose(f); free(p); return -1; }
    fclose(f);
    *buf = p;
    *len = (size_t)n;
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: %s model.onnx obs.bin n expect.bin [lib]\n", argv[0]);
        return 2;
    }
    const char *model = argv[1];
    int n = atoi(argv[3]);
    double t0 = 0;
    (void)t0;

    void *obs = NULL, *expect = NULL;
    size_t obs_len = 0, exp_len = 0;
    if (read_all(argv[2], &obs, &obs_len) || read_all(argv[4], &expect, &exp_len)) {
        fprintf(stderr, "read failed\n");
        return 1;
    }
    if (obs_len % ((size_t)n * 34u * sizeof(float)) != 0) {
        fprintf(stderr, "obs size %zu not divisible by n*34*4\n", obs_len);
        return 1;
    }
    int obs_h = (int)(obs_len / ((size_t)n * 34u * sizeof(float)));
    if (exp_len != (size_t)n * 46u * sizeof(float)) {
        fprintf(stderr, "expect size %zu != %d*46*4\n", exp_len, n);
        return 1;
    }

    char err[512] = {0};
    rp_ort *o = NULL;
    rp_ort_config cfg = {model, obs_h, 0, argc > 5 ? argv[5] : NULL};
    int rc = rp_ort_open(&o, &cfg, err, sizeof err);
    if (rc != 0) {
        fprintf(stderr, "open failed (%d): %s\n", rc, err);
        return 1;
    }

    float *q = malloc((size_t)n * 46u * sizeof(float));
    unsigned char *mask = malloc((size_t)n * 46u);
    if (!q || !mask) { fprintf(stderr, "oom\n"); return 1; }
    memset(mask, 1, (size_t)n * 46u);
    rc = rp_ort_q_values_masked(o, (const float *)obs, mask, n, q, err, sizeof err);
    if (rc != 0) {
        fprintf(stderr, "run failed (%d): %s\n", rc, err);
        return 1;
    }

    const float *e = (const float *)expect;
    double maxd = 0.0;
    int bad = 0;
    for (size_t i = 0; i < (size_t)n * 46u; i++) {
        double d = fabs((double)q[i] - (double)e[i]);
        if (d > maxd) maxd = d;
        if (d > 1e-4) bad++;
    }
    printf("ort_test: n=%d obs_h=%d max_abs_diff=%.3g bad=%d\n", n, obs_h, maxd, bad);

    free(q);
    free(mask);
    rp_ort_close(o);
    free(obs);
    free(expect);
    return bad == 0 ? 0 : 1;
}
