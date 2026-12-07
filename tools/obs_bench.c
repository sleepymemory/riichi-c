/* obs_bench —— 观测编码吞吐基准。
 *
 * 与 bench 一样读 vectors/index.txt + corpus/raw 的明文日志、重放进
 * PlayerState，但计时的是 rp_ps_encode_obs（不含哈希、不含读盘）。
 * 用于对比 v1/v2/v3（纯特征填充）与 v4（额外跑 SP 表）的开销。
 *
 * 用法: obs_bench --dir . [--games N] [--version 4] [--threads T]
 */
#define _POSIX_C_SOURCE 200809L

#include "rp.h"
#include "internal.h"

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define MAX_GAMES 1024

static char *load(const char *path)
{
    FILE *f = fopen(path, "rb");
    if (f == NULL) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long n = ftell(f);
    rewind(f);
    char *buf = malloc((size_t)n + 1);
    if (buf == NULL) { fclose(f); return NULL; }
    if (fread(buf, 1, (size_t)n, f) != (size_t)n) { free(buf); fclose(f); return NULL; }
    buf[n] = 0;
    fclose(f);
    return buf;
}

static double now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}

typedef struct {
    const char **log;
    int n;
    uint32_t version;
    int only_decision;
    long updates;
    long obs_count;
    double seconds;
} job;

static void *worker(void *arg)
{
    job *j = arg;
    rp_config cfg;
    rp_ctx *ctx = NULL;
    rp_ps *ps[4];
    double t0, t1;

    cfg.obs_version = j->version;
    cfg.flags = 0;
    if (rp_init(&ctx, &cfg) != RP_OK) return NULL;
    for (int s = 0; s < 4; s++) {
        if (rp_ps_new(ctx, (uint8_t)s, &ps[s]) != RP_OK) return NULL;
    }
    float *obs = malloc((size_t)RP_OBS_LEN * sizeof(float));
    uint8_t mask[RP_ACTION_SPACE];
    t0 = now();
    for (int g = 0; g < j->n; g++) {
        char *txt = load(j->log[g]);
        if (txt == NULL) continue;
        char *p = txt;
        while (*p) {
            char *e = strchr(p, '\n');
            if (e != NULL) *e = 0;
            int rc = rp_ps_update_n(ps, 4, p, NULL);
            const rp_cans *c0 = &ps[0]->last_cans;
            int decision = c0->can_discard || c0->can_chi_low || c0->can_chi_mid ||
                           c0->can_chi_high || c0->can_pon || c0->can_daiminkan ||
                           c0->can_kakan || c0->can_ankan || c0->can_riichi ||
                           c0->can_tsumo_agari || c0->can_ron_agari ||
                           c0->can_ryukyoku;

            if ((!j->only_decision || decision) &&
                rp_ps_encode_obs(ps[0], 0, obs, mask) == RP_OK) {
                j->obs_count++;
            }
            (void)rc;
            if (e == NULL) break;
            p = e + 1;
        }
        free(txt);
    }
    t1 = now();
    j->seconds = t1 - t0;
    free(obs);
    for (int s = 0; s < 4; s++) rp_ps_free(ps[s]);
    rp_free(ctx);
    return NULL;
}

int main(int argc, char **argv)
{
    const char *dir = ".";
    int games = 8;
    int threads = 1;
    uint32_t version = 4;
    int only_decision = 0;
    char index_path[1024];
    static const char *logs[MAX_GAMES];

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--dir") && i + 1 < argc) dir = argv[++i];
        else if (!strcmp(argv[i], "--games") && i + 1 < argc) games = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--version") && i + 1 < argc) version = (uint32_t)atoi(argv[++i]);
        else if (!strcmp(argv[i], "--decision")) only_decision = 1;
    }
    if (games > MAX_GAMES) games = MAX_GAMES;
    snprintf(index_path, sizeof(index_path), "%s/vectors/index.txt", dir);
    char *idx = load(index_path);
    if (idx == NULL) { fprintf(stderr, "cannot read %s\n", index_path); return 2; }
    int nlog = 0;
    for (char *p = idx; *p && nlog < games;) {
        char *e = strchr(p, '\n');
        if (e != NULL) *e = 0;
        char *log = strstr(p, "log=");
        if (log != NULL) {
            log += 4;
            size_t n = strlen(log);
            if (n > 8 && !strcmp(log + n - 8, ".json.gz")) n -= 8;
            char *buf = malloc(strlen(dir) + n + 32);
            snprintf(buf, strlen(dir) + n + 32, "%s/corpus/raw/%.*s.jsonl", dir, (int)n, log);
            logs[nlog++] = buf;
        }
        if (e == NULL) break;
        p = e + 1;
    }
    free(idx);
    if (nlog == 0) { fprintf(stderr, "no logs\n"); return 2; }

    pthread_t th[64];
    job jobs[64];
    if (threads > 64) threads = 64;
    if (threads > nlog) threads = nlog;
    int per = nlog / threads;
    for (int t = 0; t < threads; t++) {
        jobs[t].log = &logs[t * per];
        jobs[t].n = (t == threads - 1) ? nlog - t * per : per;
        jobs[t].version = version;
        jobs[t].only_decision = only_decision;
        jobs[t].obs_count = 0;
        jobs[t].seconds = 0;
        pthread_create(&th[t], NULL, worker, &jobs[t]);
    }
    long total = 0;
    double secs = 0;
    for (int t = 0; t < threads; t++) {
        pthread_join(th[t], NULL);
        total += jobs[t].obs_count;
        if (jobs[t].seconds > secs) secs = jobs[t].seconds;
    }
    for (int i = 0; i < nlog; i++) free((void *)logs[i]);
    printf("obs_bench: version=%u decision=%d games=%d threads=%d obs=%ld time=%.2fs "
           "%.0f obs/s %.1f us/obs\n", version, only_decision, nlog, threads, total, secs,
           (double)total / secs, secs * 1e6 / (double)total);
    return 0;
}
