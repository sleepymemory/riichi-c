/* replay_diff —— 用 oracle 导出的 hashes.bin 反查 C 状态机。
 *
 * 数据流：
 *   corpus/raw 下的明文 .jsonl   明文 mjai 日志（由 prep_corpus_raw.py 从 .json.gz 解出）
 *   vectors/hashes.bin   每个抽样事件 × 每个座位一行的「期望状态」
 *   vectors/index.txt    GAME 行给出 game -> 日志文件名的映射
 *
 * 对每一局：4 个 PlayerState 同步喂同一行事件，事件序号 ev 从 0 开始
 * （与 dump_vectors.py 相同）。某个 ev 处理完后，若 hashes.bin 里有该
 * (game, ev) 的记录，就逐位对比 12 个 can_* 与 target_actor。
 *
 * M2a 阶段暂时忽略 can_tsumo_agari / can_ron_agari（对应数组下标 9、10）：
 * C 侧还没移植役种判定。其余任何一位不同都算失败。
 *
 * 退出码：0 = 全对；1 = 有差异；2 = 运行错误（文件缺失/解析失败/状态非法）。
 */
#define _POSIX_C_SOURCE 200809L

#include "rp.h"
#include "internal.h"
#include "shanten.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define REC_SIZE 101
#define HASH_HDR 16
#define CANS_N 12

typedef struct hash_rec {
    uint32_t game;
    uint32_t ev;
    uint8_t seat;
    uint8_t flags;
    uint8_t cans[CANS_N];
    uint8_t target;
    uint8_t mask[46];
    uint8_t sha[32];
} hash_rec;

static uint32_t rd_u32(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static int cans_array(const rp_cans *c, uint8_t out[CANS_N])
{
    out[0] = c->can_discard;
    out[1] = c->can_chi_low;
    out[2] = c->can_chi_mid;
    out[3] = c->can_chi_high;
    out[4] = c->can_pon;
    out[5] = c->can_daiminkan;
    out[6] = c->can_kakan;
    out[7] = c->can_ankan;
    out[8] = c->can_riichi;
    out[9] = c->can_tsumo_agari;
    out[10] = c->can_ron_agari;
    out[11] = c->can_ryukyoku;
    return 0;
}

static const char *const can_names[CANS_N] = {
    "can_discard", "can_chi_low", "can_chi_mid", "can_chi_high",
    "can_pon", "can_daiminkan", "can_kakan", "can_ankan",
    "can_riichi", "can_tsumo_agari", "can_ron_agari", "can_ryukyoku"
};

static void print_cans(const uint8_t c[CANS_N])
{
    for (int i = 0; i < CANS_N; i++) {
        if (c[i]) {
            printf("%s ", can_names[i]);
        }
    }
}

static char *read_file(const char *path, size_t *len_out)
{
    FILE *f = fopen(path, "rb");
    if (f == NULL) {
        return NULL;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return NULL;
    }
    long n = ftell(f);
    if (n < 0 || fseek(f, 0, SEEK_SET) != 0) {
        fclose(f);
        return NULL;
    }
    char *buf = malloc((size_t)n);
    if (buf == NULL) {
        fclose(f);
        return NULL;
    }
    if (fread(buf, 1, (size_t)n, f) != (size_t)n) {
        free(buf);
        fclose(f);
        return NULL;
    }
    fclose(f);
    *len_out = (size_t)n;
    return buf;
}

/* 从 index.txt 里取每个 GAME 的日志名（只拷 basename）。 */
static int load_index(const char *path, char ***names_out, int *n_out)
{
    FILE *f = fopen(path, "r");
    if (f == NULL) {
        return -1;
    }
    char **names = NULL;
    int n = 0;
    int cap = 0;
    char line[512];
    while (fgets(line, sizeof(line), f) != NULL) {
        unsigned g;
        char log[256];
        if (sscanf(line, "GAME %u %*s %*s log=%255s", &g, log) != 2) {
            continue;
        }
        if ((int)g >= cap) {
            int ncap = cap ? cap * 2 : 64;
            while (ncap <= (int)g) {
                ncap *= 2;
            }
            char **tmp = realloc(names, (size_t)ncap * sizeof(char *));
            if (tmp == NULL) {
                fclose(f);
                free(names);
                return -1;
            }
            names = tmp;
            for (int i = cap; i < ncap; i++) {
                names[i] = NULL;
            }
            cap = ncap;
        }
        names[g] = strdup(log);
        if (names[g] == NULL) {
            fclose(f);
            return -1;
        }
        if ((int)g + 1 > n) {
            n = (int)g + 1;
        }
    }
    fclose(f);
    *names_out = names;
    *n_out = n;
    return 0;
}

/* "0_0_a.json.gz" -> "corpus/raw/0_0_a.jsonl" */
static void raw_path(char *dst, size_t n, const char *dir, const char *log)
{
    char base[256];
    snprintf(base, sizeof(base), "%s", log);
    size_t l = strlen(base);
    if (l > 3 && strcmp(base + l - 3, ".gz") == 0) {
        base[l - 3] = '\0';
    }
    l = strlen(base);
    if (l > 5 && strcmp(base + l - 5, ".json") == 0) {
        base[l - 5] = '\0';
    }
    snprintf(dst, n, "%s/corpus/raw/%s.jsonl", dir, base);
}

int main(int argc, char **argv)
{
    const char *dir = ".";
    int limit = 0;
    int max_report = 20;
    int check_agari = 0;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--dir") == 0 && i + 1 < argc) {
            dir = argv[++i];
        } else if (strcmp(argv[i], "--limit") == 0 && i + 1 < argc) {
            limit = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--max-report") == 0 && i + 1 < argc) {
            max_report = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--check-agari") == 0) {
            check_agari = 1;
        } else {
            fprintf(stderr, "usage: %s [--dir DIR] [--limit N] [--max-report N] [--check-agari]\n",
                    argv[0]);
            return 2;
        }
    }

    char path[1024];
    snprintf(path, sizeof(path), "%s/vectors/hashes.bin", dir);
    size_t hlen = 0;
    uint8_t *hbuf = (uint8_t *)read_file(path, &hlen);
    if (hbuf == NULL) {
        fprintf(stderr, "cannot read %s\n", path);
        return 2;
    }
    if (hlen < HASH_HDR || memcmp(hbuf, "MCGV", 4) != 0) {
        fprintf(stderr, "bad hashes.bin magic\n");
        return 2;
    }
    uint32_t ver = rd_u32(hbuf + 4);
    uint32_t obs_len = rd_u32(hbuf + 8);
    uint32_t action_space = rd_u32(hbuf + 12);
    if (ver != 1 || obs_len != 1012u * 34u || action_space != 46u) {
        fprintf(stderr, "unsupported hashes format v%u obs=%u\n", ver, obs_len);
        return 2;
    }
    size_t nrec = (hlen - HASH_HDR) / REC_SIZE;
    if ((hlen - HASH_HDR) % REC_SIZE != 0) {
        fprintf(stderr, "hashes.bin truncated\n");
        return 2;
    }

    hash_rec *recs = calloc(nrec ? nrec : 1, sizeof(hash_rec));
    if (recs == NULL) {
        return 2;
    }
    for (size_t i = 0; i < nrec; i++) {
        const uint8_t *p = hbuf + HASH_HDR + i * REC_SIZE;
        recs[i].game = rd_u32(p);
        recs[i].ev = rd_u32(p + 4);
        recs[i].seat = p[8];
        recs[i].flags = p[9];
        memcpy(recs[i].cans, p + 10, CANS_N);
        recs[i].target = p[22];
        memcpy(recs[i].mask, p + 23, 46);
        memcpy(recs[i].sha, p + 69, 32);
    }
    free(hbuf);

    snprintf(path, sizeof(path), "%s/vectors/index.txt", dir);
    char **logs = NULL;
    int ngames = 0;
    if (load_index(path, &logs, &ngames) != 0) {
        fprintf(stderr, "cannot read %s\n", path);
        return 2;
    }
    if (limit > 0 && limit < ngames) {
        ngames = limit;
    }

    rp_config cfg = {4, 0};
    rp_ctx *ctx = NULL;
    if (rp_init(&ctx, &cfg) != RP_OK) {
        fprintf(stderr, "rp_init failed\n");
        return 2;
    }
    if (!rp_shanten_tables_ok()) {
        fprintf(stderr, "shanten tables missing/corrupt\n");
        rp_free(ctx);
        return 2;
    }

    rp_ps *ps[4] = {NULL, NULL, NULL, NULL};
    for (int s = 0; s < 4; s++) {
        if (rp_ps_new(ctx, (uint8_t)s, &ps[s]) != RP_OK) {
            fprintf(stderr, "rp_ps_new: %s\n", rp_last_error(ctx));
            return 2;
        }
    }

    size_t ri = 0;
    long checked = 0;
    long diff = 0;
    long mask_diff = 0;
    long mask_field[46] = {0};
    long reports = 0;
    long field_diff[CANS_N] = {0};
    long target_diff = 0;
    int aborted = 0;

    for (int g = 0; g < ngames && !aborted; g++) {
        if (logs[g] == NULL) {
            continue;
        }
        raw_path(path, sizeof(path), dir, logs[g]);

        FILE *f = fopen(path, "r");
        if (f == NULL) {
            fprintf(stderr, "game %d: cannot read %s\n", g, path);
            aborted = 1;
            break;
        }
        for (int s = 0; s < 4; s++) {
            rp_ps_reset(ps[s]);
        }

        char *line = NULL;
        size_t cap = 0;
        ssize_t n;
        uint32_t ev = 0;
        while ((n = getline(&line, &cap, f)) != -1) {
            while (n > 0 && (line[n - 1] == '\n' || line[n - 1] == '\r')) {
                line[--n] = '\0';
            }
            if (n == 0) {
                continue;
            }
            rp_cans cans[4];
            for (int s = 0; s < 4; s++) {
                int rc = rp_ps_update(ps[s], line, &cans[s]);
                if (rc != RP_OK) {
                    fprintf(stderr, "game %d ev %u seat %d: update: %s\n",
                            g, ev, s, rp_last_error(ctx));
                    aborted = 1;
                    break;
                }
            }
            if (aborted) {
                break;
            }
            /* 稀疏的 ev：只有 hashes 里出现过的才对比。records 按
             * (game, ev) 升序排列，所以从 ri 往后扫到 game 变化即可。 */
            while (ri < nrec &&
                   (recs[ri].game < (uint32_t)g ||
                    (recs[ri].game == (uint32_t)g && recs[ri].ev < ev))) {
                ri++;
            }
            while (ri < nrec && recs[ri].game == (uint32_t)g &&
                   recs[ri].ev == ev) {
                const hash_rec *r = &recs[ri];
                uint8_t got[CANS_N];
                cans_array(&cans[r->seat], got);
                checked++;
                int bad = 0;
                for (int i = 0; i < CANS_N; i++) {
                    if (!check_agari && (i == 9 || i == 10)) {
                        continue; /* M2a 暂不比对和牌位；--check-agari 可开 */
                    }
                    if (got[i] != r->cans[i]) {
                        bad = 1;
                        field_diff[i]++;
                    }
                }
                if (cans[r->seat].target_actor != r->target) {
                    bad = 1;
                    target_diff++;
                }
                /* 掩码：与 cans 同一时刻计算，注意杠选择视角。 */
                uint8_t got_mask[46];
                rp_ps_mask(ps[r->seat], (r->flags & 1) != 0, got_mask);
                int mask_bad = 0;
                for (int i = 0; i < 46; i++) {
                    if (!check_agari && i == 43) {
                        continue; /* M2a 暂不比对和牌位；--check-agari 可开 */
                    }
                    if (got_mask[i] != r->mask[i]) {
                        mask_bad = 1;
                        mask_field[i]++;
                    }
                }
                if (mask_bad) {
                    mask_diff++;
                    if (reports < max_report) {
                        printf("MASK game=%u ev=%u seat=%u kan=%d\n",
                               r->game, r->ev, r->seat, r->flags & 1);
                        printf("  want:");
                        for (int i = 0; i < 46; i++) {
                            if (r->mask[i]) {
                                printf(" %d", i);
                            }
                        }
                        printf("\n  got: ");
                        for (int i = 0; i < 46; i++) {
                            if (got_mask[i]) {
                                printf(" %d", i);
                            }
                        }
                        printf("\n");
                        reports++;
                    }
                }

                if (bad) {
                    diff++;
                    if (reports < max_report) {
                        printf("DIFF game=%u ev=%u seat=%u type=%s%s\n",
                               r->game, r->ev, r->seat,
                               (r->flags & 1) ? "kan" : "normal",
                               (r->flags & 2) ? "+pass" : "");
                        printf("  want: ");
                        print_cans(r->cans);
                        printf("target=%u\n", r->target);
                        printf("  got:  ");
                        print_cans(got);
                        printf("target=%u\n", cans[r->seat].target_actor);
                        reports++;
                    }
                }
                ri++;
            }
            ev++;
        }
        free(line);
        fclose(f);
        if ((g + 1) % 50 == 0) {
            printf("... %d/%d games, checked=%ld diff=%ld\n", g + 1, ngames,
                   checked, diff);
            fflush(stdout);
        }
    }

    printf("\nreplay_diff: games=%d checked=%ld cans_diff=%ld mask_diff=%ld\n",
           ngames, checked, diff, mask_diff);
    if (diff > 0) {
        printf("per-field mismatches:\n");
        for (int i = 0; i < CANS_N; i++) {
            if (field_diff[i]) {
                printf("  %-16s %ld\n", can_names[i], field_diff[i]);
            }
        }
        if (target_diff) {
            printf("  %-16s %ld\n", "target_actor", target_diff);
        }
    }

    for (int s = 0; s < 4; s++) {
        rp_ps_free(ps[s]);
    }
    for (int g = 0; g < ngames; g++) {
        free(logs[g]);
    }
    free(logs);
    free(recs);
    rp_free(ctx);

    if (aborted) {
        return 2;
    }
    if (mask_diff > 0) {
        printf("mask bit mismatches (index: count):\n");
        for (int i = 0; i < 46; i++) {
            if (mask_field[i]) {
                printf("  %2d: %ld\n", i, mask_field[i]);
            }
        }
    }
    return (diff == 0 && mask_diff == 0) ? 0 : 1;
}
