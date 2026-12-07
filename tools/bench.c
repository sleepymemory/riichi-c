/* bench.c —— 状态机吞吐/扩展性基准。
 *
 * 用法：
 *   ./build/bench --dir . --games 384 --threads 8 --mode own
 *   ./build/bench --dir . --parse          # 只测 JSON 解析
 *
 * 模式：
 *   own     每个线程独立 rp_ctx（模拟"一个线程跑一批对局"）
 *   shared  所有线程共用同一个 rp_ctx（v1 全局锁，用来量化锁竞争）
 *
 * 指标：updates/s（一次 update = 一条 mjai 事件喂给一个座位）、ns/update、
 * 处理日志吞吐 MB/s。计时不含读盘（文件在计时前全部读入内存）。
 */
#define _POSIX_C_SOURCE 200809L

#include <dirent.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "rp_internal.h"

typedef struct {
    char **lines; /* 每行一条 mjai JSON（已去掉换行） */
    size_t n;
    size_t bytes;
    char *name;
} game_t;

typedef struct {
    game_t *games;
    int ngames;
    rp_ctx *ctx; /* shared 模式由主线程创建；own 模式为 NULL */
    int nthreads;
    int mode_shared;
    int batch;
    int reps;
    double parse_limit_s; /* >0 时只测解析、达到该秒数后进入下一局 */
} work_t;

typedef struct {
    int tid;
    work_t *w;
    unsigned long long updates;
    unsigned long long bytes;
    double seconds;
} result_t;

static double now_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}

static int read_file(const char *path, char **out, size_t *out_len)
{
    FILE *f = fopen(path, "rb");
    if (f == NULL) {
        perror(path);
        return -1;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return -1;
    }
    long sz = ftell(f);
    rewind(f);
    char *buf = malloc((size_t)sz + 1);
    if (buf == NULL || fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        free(buf);
        fclose(f);
        return -1;
    }
    fclose(f);
    buf[sz] = '\0';
    *out = buf;
    *out_len = (size_t)sz;
    return 0;
}

static int load_game(const char *dir, const char *base, game_t *g)
{
    char path[4096];
    snprintf(path, sizeof path, "%s/corpus/raw/%s.jsonl", dir, base);
    char *buf = NULL;
    size_t len = 0;
    if (read_file(path, &buf, &len) != 0) {
        return -1;
    }
    size_t cap = 2048;
    char **lines = malloc(cap * sizeof *lines);
    size_t n = 0;
    char *p = buf;
    while (*p != '\0') {
        char *e = strchr(p, '\n');
        if (e != NULL) {
            *e = '\0';
        }
        if (n == cap) {
            cap *= 2;
            lines = realloc(lines, cap * sizeof *lines);
        }
        lines[n++] = p;
        if (e == NULL) {
            break;
        }
        p = e + 1;
    }
    g->lines = lines;
    g->n = n;
    g->bytes = len;
    g->name = strdup(base);
    return 0;
}

/* 从 index.txt 里取出前 games 个对局名（log=xxx.json.gz）。 */
static int load_index(const char *dir, char ***bases, int *nbases, int max_games)
{
    char path[4096];
    snprintf(path, sizeof path, "%s/vectors/index.txt", dir);
    FILE *f = fopen(path, "r");
    if (f == NULL) {
        perror(path);
        return -1;
    }
    char line[1024];
    int cap = 256;
    int n = 0;
    char **arr = malloc((size_t)cap * sizeof *arr);
    while (fgets(line, sizeof line, f) != NULL) {
        if (strncmp(line, "GAME ", 5) != 0) {
            continue;
        }
        char *log = strstr(line, "log=");
        if (log == NULL) {
            continue;
        }
        log += 4;
        char *nl = strpbrk(log, "\r\n");
        if (nl != NULL) {
            *nl = '\0';
        }
        size_t blen = strlen(log);
        if (blen > 8 && strcmp(log + blen - 8, ".json.gz") == 0) {
            log[blen - 8] = '\0'; /* 去掉 .json.gz，留下 0_0_a */
        }
        if (max_games > 0 && n >= max_games) {
            break;
        }
        if (n == cap) {
            cap *= 2;
            arr = realloc(arr, (size_t)cap * sizeof *arr);
        }
        arr[n++] = strdup(log);
    }
    fclose(f);
    *bases = arr;
    *nbases = n;
    return 0;
}

/* 把一条事件喂给 4 个座位（与真实自对弈一致：四家各自维护视图）。 */
/* batch 模式：一条事件解析一次，喂给 4 个座位（rp_ps_update_n）。 */
static unsigned long long replay_game_batch(rp_ctx *ctx, const game_t *g,
                                            int *ok)
{
    rp_ps *ps[4];
    for (int i = 0; i < 4; i++) {
        if (rp_ps_new(ctx, (uint8_t)i, &ps[i]) != RP_OK) {
            *ok = 0;
            return 0;
        }
    }
    unsigned long long updates = 0;
    for (size_t i = 0; i < g->n; i++) {
        rp_cans cans[4];
        if (rp_ps_update_n(ps, 4, g->lines[i], cans) != RP_OK) {
            *ok = 0;
            break;
        }
        updates += 4;
    }
    for (int i = 0; i < 4; i++) {
        rp_ps_free(ps[i]);
    }
    return updates;
}

static unsigned long long replay_game(rp_ctx *ctx, const game_t *g, int *ok)
{
    rp_ps *ps[4];
    for (int i = 0; i < 4; i++) {
        if (rp_ps_new(ctx, (uint8_t)i, &ps[i]) != RP_OK) {
            *ok = 0;
            return 0;
        }
    }
    unsigned long long updates = 0;
    for (size_t i = 0; i < g->n; i++) {
        for (int s = 0; s < 4; s++) {
            rp_cans cans;
            int rc = rp_ps_update(ps[s], g->lines[i], &cans);
            if (rc != RP_OK) {
                *ok = 0;
                for (int k = 0; k < 4; k++) {
                    rp_ps_free(ps[k]);
                }
                return updates;
            }
            updates++;
        }
    }
    for (int i = 0; i < 4; i++) {
        rp_ps_free(ps[i]);
    }
    return updates;
}

static void *worker(void *arg)
{
    result_t *r = arg;
    work_t *w = r->w;
    rp_ctx *ctx = w->ctx;
    int owns_ctx = 0;
    if (ctx == NULL) {
        if (rp_init(&ctx, NULL) != RP_OK) {
            fprintf(stderr, "rp_init failed\n");
            return NULL;
        }
        owns_ctx = 1;
    }

    double t0 = now_sec();
    for (int rep = 0; rep < w->reps; rep++) {
        for (int gi = r->tid; gi < w->ngames; gi += w->nthreads) {
            int ok = 1;
            unsigned long long u = w->batch
                                       ? replay_game_batch(ctx, &w->games[gi], &ok)
                                       : replay_game(ctx, &w->games[gi], &ok);
            if (!ok) {
                fprintf(stderr, "replay failed at game %d\n", gi);
            }
            r->updates += u;
            r->bytes += w->games[gi].bytes;
        }
    }
    r->seconds = now_sec() - t0;

    if (owns_ctx) {
        rp_free(ctx);
    }
    return NULL;
}

/* 只解析、不推进状态：量化 JSON 解析在总耗时里的占比。 */
static void run_parse_only(work_t *w)
{
    double t0 = now_sec();
    unsigned long long n = 0;
    unsigned long long bytes = 0;
    unsigned long long sink = 0;
    for (int gi = 0; gi < w->ngames; gi++) {
        game_t *g = &w->games[gi];
        for (size_t i = 0; i < g->n; i++) {
            rp_event ev;
            char err[256];
            if (rp_mjai_parse(g->lines[i], &ev, err, sizeof err) == RP_OK) {
                sink += ev.type;
            }
            n++;
        }
        bytes += g->bytes;
    }
    double dt = now_sec() - t0;
    printf("parse-only: lines=%llu bytes=%llu  %.2fs  %.2f ns/line  %.0f lines/s  %.1f MB/s  (sink=%llu)\n",
           n, bytes, dt, dt * 1e9 / (double)n, (double)n / dt,
           (double)bytes / dt / 1e6, sink);
}

static void usage(const char *argv0)
{
    fprintf(stderr,
            "usage: %s --dir DIR [--games N] [--threads N] [--mode own|shared]\n"
            "          [--reps N] [--parse]\n",
            argv0);
}

int main(int argc, char **argv)
{
    const char *dir = ".";
    int games_limit = 0;
    int nthreads = 1;
    int shared = 0;
    int reps = 1;
    int parse_only = 0;
    int batch = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--dir") == 0 && i + 1 < argc) {
            dir = argv[++i];
        } else if (strcmp(argv[i], "--games") == 0 && i + 1 < argc) {
            games_limit = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            nthreads = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) {
            shared = strcmp(argv[++i], "shared") == 0;
        } else if (strcmp(argv[i], "--reps") == 0 && i + 1 < argc) {
            reps = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--batch") == 0) {
            batch = 1;
        } else if (strcmp(argv[i], "--parse") == 0) {
            parse_only = 1;
        } else {
            usage(argv[0]);
            return 2;
        }
    }
    if (nthreads < 1) {
        nthreads = 1;
    }

    char **bases = NULL;
    int ngames = 0;
    if (load_index(dir, &bases, &ngames, games_limit) != 0) {
        return 1;
    }
    if (ngames == 0) {
        fprintf(stderr, "no games in %s/vectors/index.txt\n", dir);
        return 1;
    }
    game_t *games = calloc((size_t)ngames, sizeof *games);
    for (int i = 0; i < ngames; i++) {
        if (load_game(dir, bases[i], &games[i]) != 0) {
            return 1;
        }
    }

    work_t w = {games, ngames, NULL, nthreads, shared, batch, reps, 0};

    if (parse_only) {
        run_parse_only(&w);
        return 0;
    }

    rp_ctx *ctx = NULL;
    if (shared) {
        if (rp_init(&ctx, NULL) != RP_OK) {
            return 1;
        }
        w.ctx = ctx;
    }

    result_t *res = calloc((size_t)nthreads, sizeof *res);
    pthread_t *th = calloc((size_t)nthreads, sizeof *th);
    double t0 = now_sec();
    for (int i = 0; i < nthreads; i++) {
        res[i].tid = i;
        res[i].w = &w;
        pthread_create(&th[i], NULL, worker, &res[i]);
    }
    unsigned long long total_updates = 0;
    unsigned long long total_bytes = 0;
    for (int i = 0; i < nthreads; i++) {
        pthread_join(th[i], NULL);
        total_updates += res[i].updates;
        total_bytes += res[i].bytes;
    }
    double wall = now_sec() - t0;

    printf("mode=%s threads=%d games=%d reps=%d%s\n", shared ? "shared" : "own",
           nthreads, ngames, reps, batch ? " batch=1" : "");
    printf("updates=%llu  bytes=%llu  wall=%.3fs  %.2f M updates/s  %.1f ns/update  %.1f MB/s\n",
           total_updates, total_bytes, wall,
           (double)total_updates / wall / 1e6,
           wall * 1e9 / (double)total_updates,
           (double)total_bytes / wall / 1e6);
    if (shared) {
        printf("同一 ctx（全局锁）下，理论上限 = 单线程吞吐，实测随线程数下降即为锁开销。\n");
    }
    for (int i = 0; i < nthreads; i++) {
        if (nthreads > 1) {
            printf("  thread %d: %.2f M updates/s\n", i,
                   (double)res[i].updates / res[i].seconds / 1e6);
        }
    }
    free(res);
    free(th);
    if (ctx != NULL) {
        rp_free(ctx);
    }
    return 0;
}
