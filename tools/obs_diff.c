/* obs_diff —— 逐位比对 C 侧 encode_obs 与 Rust oracle 导出的张量摘要。
 *
 * 输入与 replay_diff 相同（hashes.bin + index.txt + corpus/raw/<log>.jsonl），
 * 只是对比对象换成了 sha256(obs)。hashes.bin 头里的 obs_len 决定观测版本：
 * 938→v1、942→v2、934→v3、1012→v4。
 *
 * 若同目录下有 obs_debug.bin（前 N 条完整张量），比对失败时会按行定位，
 * 打印第一批不一致的行号与两侧前几个值，便于直接对到 obs_repr.rs 的段。
 *
 * 用法: obs_diff --dir . [--obs-dir vectors_v3] [--limit N] [--max-report N]
 * 退出码: 0 全对；1 有差异；2 运行错误。
 */
#define _POSIX_C_SOURCE 200809L

#include "rp.h"
#include "internal.h"
#include "shanten.h"
#include "sha256.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define REC_SIZE 101
#define HASH_HDR 16

typedef struct hash_rec {
    uint32_t game;
    uint32_t ev;
    uint8_t seat;
    uint8_t flags;
    uint8_t mask[46];
    uint8_t sha[32];
} hash_rec;

static uint32_t rd_u32(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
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
    if (n < 0) {
        fclose(f);
        return NULL;
    }
    rewind(f);
    char *buf = malloc((size_t)n + 1);
    if (buf == NULL) {
        fclose(f);
        return NULL;
    }
    size_t got = fread(buf, 1, (size_t)n, f);
    fclose(f);
    if (got != (size_t)n) {
        free(buf);
        return NULL;
    }
    buf[got] = '\0';
    *len_out = got;
    return buf;
}

/* index.txt 里 GAME 行的 log= 字段；返回 malloc 的明文 .jsonl 名。 */
static char *log_name_of(const char *line)
{
    const char *p = strstr(line, " log=");
    if (p == NULL) {
        return NULL;
    }
    p += 5;
    size_t n = strcspn(p, "\r\n");
    char *base = malloc(n + 1);
    if (base == NULL) {
        return NULL;
    }
    memcpy(base, p, n);
    base[n] = '\0';
    /* 去掉 .gz 后缀，再拼 .jsonl：0_0_a.json.gz -> 0_0_a.jsonl */
    size_t blen = strlen(base);
    if (blen > 3 && strcmp(base + blen - 3, ".gz") == 0) {
        base[blen - 3] = '\0';
        blen -= 3;
    }
    char *out = malloc(blen + 2);
    if (out == NULL) {
        free(base);
        return NULL;
    }
    memcpy(out, base, blen);
    out[blen] = '\0';
    if (blen < 5 || strcmp(out + blen - 5, ".json") != 0) {
        strcat(out, ".json");
    }
    strcat(out, "l");
    free(base);
    return out;
}

static int load_index(const char *path, char ***logs_out, int *n_out)
{
    size_t len = 0;
    char *buf = read_file(path, &len);
    if (buf == NULL) {
        return -1;
    }
    int n = 0;
    for (char *q = buf; *q != '\0'; q++) {
        if (strncmp(q, "GAME ", 5) == 0) {
            n++;
        }
    }
    char **logs = calloc((size_t)(n ? n : 1), sizeof(char *));
    if (logs == NULL) {
        free(buf);
        return -1;
    }
    int i = 0;
    char *save = NULL;
    for (char *line = strtok_r(buf, "\n", &save); line != NULL;
         line = strtok_r(NULL, "\n", &save)) {
        if (strncmp(line, "GAME ", 5) == 0 && i < n) {
            logs[i++] = log_name_of(line);
        }
    }
    free(buf);
    *logs_out = logs;
    *n_out = n;
    return 0;
}

int main(int argc, char **argv)
{
    const char *dir = ".";
    const char *obs_dir = "vectors_v3";
    int limit = 0;
    int max_report = 5;
    long dump_game = -1;
    long dump_ev = -1;
    int dump_seat = -1;
    const char *dump_path = NULL;
    int zero_row = -1;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--dir") == 0 && i + 1 < argc) {
            dir = argv[++i];
        } else if (strcmp(argv[i], "--obs-dir") == 0 && i + 1 < argc) {
            obs_dir = argv[++i];
        } else if (strcmp(argv[i], "--limit") == 0 && i + 1 < argc) {
            limit = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--max-report") == 0 && i + 1 < argc) {
            max_report = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--zero-row") == 0 && i + 1 < argc) {
            zero_row = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--dump") == 0 && i + 1 < argc) {
            /* game:ev:seat:path —— 命中时把 C 侧张量原样写出，便于逐行对拍 */
            char *spec = argv[++i];
            char *c1 = strchr(spec, ':');
            char *c2 = c1 ? strchr(c1 + 1, ':') : NULL;
            char *c3 = c2 ? strchr(c2 + 1, ':') : NULL;
            if (c1 == NULL || c2 == NULL || c3 == NULL) {
                fprintf(stderr, "bad --dump spec\n");
                return 2;
            }
            dump_game = atol(spec);
            dump_ev = atol(c1 + 1);
            dump_seat = atoi(c2 + 1);
            dump_path = c3 + 1;
        } else {
            fprintf(stderr,
                    "usage: %s [--dir DIR] [--obs-dir DIR] [--limit N] "
                    "[--max-report N]\n",
                    argv[0]);
            return 2;
        }
    }

    char path[1024];
    snprintf(path, sizeof(path), "%s/%s/hashes.bin", dir, obs_dir);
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
    uint32_t obs_len = rd_u32(hbuf + 8);
    uint32_t action_space = rd_u32(hbuf + 12);
    int version = 0;
    switch (obs_len) {
    case 938u * 34u: version = 1; break;
    case 942u * 34u: version = 2; break;
    case 934u * 34u: version = 3; break;
    case 1012u * 34u: version = 4; break;
    default: break;
    }
    if (version == 0 || action_space != 46u) {
        fprintf(stderr, "unsupported hashes: obs_len=%u action=%u\n", obs_len,
                action_space);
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
        memcpy(recs[i].mask, p + 23, 46);
        memcpy(recs[i].sha, p + 69, 32);
    }
    free(hbuf);

    /* 可选：完整张量，按 rec_index 索引。 */
    snprintf(path, sizeof(path), "%s/%s/obs_debug.bin", dir, obs_dir);
    size_t dlen = 0;
    uint8_t *dbuf = (uint8_t *)read_file(path, &dlen);
    uint32_t n_dbg = 0;
    const size_t obs_bytes = (size_t)obs_len * 4u;
    if (dbuf != NULL && dlen >= 12 && memcmp(dbuf, "MCDB", 4) == 0) {
        n_dbg = rd_u32(dbuf + 8);
        if ((size_t)12 + (size_t)n_dbg * (4 + obs_bytes) > dlen) {
            n_dbg = 0;
        }
    } else {
        free(dbuf);
        dbuf = NULL;
    }

    snprintf(path, sizeof(path), "%s/%s/index.txt", dir, obs_dir);
    char **logs = NULL;
    int ngames = 0;
    if (load_index(path, &logs, &ngames) != 0) {
        fprintf(stderr, "cannot read %s\n", path);
        return 2;
    }
    if (limit > 0 && limit < ngames) {
        ngames = limit;
    }

    rp_config cfg = {(uint32_t)version, 0};
    rp_ctx *ctx = NULL;
    if (rp_init(&ctx, &cfg) != RP_OK) {
        fprintf(stderr, "rp_init failed\n");
        return 2;
    }
    if (!rp_shanten_tables_ok()) {
        fprintf(stderr, "shanten tables missing/corrupt\n");
        return 2;
    }

    rp_ps *ps[4] = {NULL, NULL, NULL, NULL};
    for (int s = 0; s < 4; s++) {
        if (rp_ps_new(ctx, (uint8_t)s, &ps[s]) != RP_OK) {
            fprintf(stderr, "rp_ps_new: %s\n", rp_last_error(ctx));
            return 2;
        }
    }

    float *obs = malloc(obs_bytes);
    uint8_t *mask = malloc(46);
    if (obs == NULL || mask == NULL) {
        return 2;
    }

    size_t ri = 0;
    long checked = 0;
    long diff = 0;
    long reports = 0;
    int aborted = 0;
    uint32_t dbg_cursor = 0;

    for (int g = 0; g < ngames && !aborted; g++) {
        if (logs[g] == NULL) {
            continue;
        }
        snprintf(path, sizeof(path), "%s/corpus/raw/%s", dir, logs[g]);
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
            for (int s = 0; s < 4; s++) {
                rp_cans cans;
                int rc = rp_ps_update(ps[s], line, &cans);
                if (rc != RP_OK) {
                    fprintf(stderr, "game %d ev %u seat %d: update: %s\n", g,
                            ev, s, rp_last_error(ctx));
                    aborted = 1;
                    break;
                }
            }
            if (aborted) {
                break;
            }
            while (ri < nrec &&
                   (recs[ri].game < (uint32_t)g ||
                    (recs[ri].game == (uint32_t)g && recs[ri].ev < ev))) {
                ri++;
            }
            while (ri < nrec && recs[ri].game == (uint32_t)g &&
                   recs[ri].ev == ev) {
                const hash_rec *r = &recs[ri];
                int rc = rp_ps_encode_obs(ps[r->seat], (r->flags & 1) != 0, obs,
                                          mask);
                checked++;
                if (rc != RP_OK) {
                    diff++;
                    if (reports < max_report) {
                        printf("ERR game=%u ev=%u seat=%u: encode_obs: %s\n",
                               r->game, r->ev, r->seat, rp_last_error(ctx));
                        reports++;
                    }
                    ri++;
                    continue;
                }
                if (zero_row >= 0) {
                    memset(obs + (size_t)zero_row * 34u, 0, 34u * sizeof(float));
                }
                uint8_t got[32];
                sha256(obs, obs_bytes, got);
                if ((long)r->game == dump_game && (long)r->ev == dump_ev &&
                    (int)r->seat == dump_seat && dump_path != NULL) {
                    FILE *df = fopen(dump_path, "wb");
                    if (df != NULL) {
                        fwrite(obs, 4, (size_t)obs_len, df);
                        fclose(df);
                        printf("dumped game=%u ev=%u seat=%u -> %s\n", r->game,
                               r->ev, r->seat, dump_path);
                    }
                }
                if (memcmp(got, r->sha, 32) != 0) {
                    diff++;
                    if (reports < max_report) {
                        printf("OBS game=%u ev=%u seat=%u flags=%u\n", r->game,
                               r->ev, r->seat, r->flags);
                        printf("  want sha=");
                        for (int k = 0; k < 8; k++) {
                            printf("%02x", r->sha[k]);
                        }
                        printf("  got sha=");
                        for (int k = 0; k < 8; k++) {
                            printf("%02x", got[k]);
                        }
                        printf("\n");
                        /* 有不完整张量就按行定位 */
                        uint32_t want_idx = (uint32_t)ri;
                        if (dbg_cursor < n_dbg &&
                            rd_u32(dbuf + 12 + (size_t)dbg_cursor * (4 + obs_bytes)) <=
                                want_idx) {
                            while (dbg_cursor + 1 < n_dbg &&
                                   rd_u32(dbuf + 12 +
                                          (size_t)(dbg_cursor + 1) * (4 + obs_bytes)) <=
                                       want_idx) {
                                dbg_cursor++;
                            }
                            const uint8_t *rec =
                                dbuf + 12 + (size_t)dbg_cursor * (4 + obs_bytes);
                            uint32_t idx = rd_u32(rec);
                            if (idx == want_idx) {
                                const float *want = (const float *)(rec + 4);
                                int shown = 0;
                                for (int row = 0; row < (int)(obs_len / 34u) && shown < 8;
                                     row++) {
                                    int bad = 0;
                                    for (int col = 0; col < 34; col++) {
                                        if (want[row * 34 + col] != obs[row * 34 + col]) {
                                            bad = 1;
                                            break;
                                        }
                                    }
                                    if (bad) {
                                        printf("    row %d want=[", row);
                                        for (int col = 0; col < 6; col++) {
                                            printf("%.6g%s", want[row * 34 + col],
                                                   col == 5 ? "" : ",");
                                        }
                                        printf("] got=[");
                                        for (int col = 0; col < 6; col++) {
                                            printf("%.6g%s", obs[row * 34 + col],
                                                   col == 5 ? "" : ",");
                                        }
                                        printf("]\n");
                                        shown++;
                                    }
                                }
                            }
                        }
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

    printf("\nobs_diff: version=%d games=%d checked=%ld obs_diff=%ld\n", version,
           ngames, checked, diff);

    free(obs);
    free(mask);
    for (int s = 0; s < 4; s++) {
        rp_ps_free(ps[s]);
    }
    for (int g = 0; g < ngames; g++) {
        free(logs[g]);
    }
    free(logs);
    free(recs);
    free(dbuf);
    rp_free(ctx);
    return aborted ? 2 : (diff == 0 ? 0 : 1);
}
