/* mjai_roundtrip.c —— 验证 M4 的序列化：解析 → 重新写出 → 与原文逐字节比对。
 *
 * 原文里的 `,"meta":{...}` 是上游引擎记录推理结果的扩展字段，C 侧解析时
 * 有意忽略；比对时先把它剪掉，再要求剩余部分完全一致（字段顺序、数字格式、
 * 可选字段取舍都必须是 serde 的输出形状）。
 *
 * 用法：./build/mjai_roundtrip --dir . [--limit N] [--max-report 5]
 */
#include "internal.h"
#include "jsonw.h"
#include "mjaiw.h"

#include <dirent.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_LINE (1u << 20)

static char linebuf[MAX_LINE];
static char basebuf[MAX_LINE];

static int ends_with_jsonl(const char *name)
{
    size_t n = strlen(name);

    return n > 6 && strcmp(name + n - 6, ".jsonl") == 0;
}

/* 输入一行；把 `,"meta":` 之前的部分 + '}' 写入 out。返回 1 = 找到 meta。 */
static int strip_meta(const char *line, char *out, size_t outlen)
{
    const char *p = strstr(line, ",\"meta\":");
    size_t n;

    if (p == NULL) {
        n = strlen(line);
        if (n + 1 >= outlen) {
            return 0;
        }
        memcpy(out, line, n + 1);
        return 0;
    }
    n = (size_t)(p - line);
    if (n + 2 > outlen) {
        return 0;
    }
    memcpy(out, line, n);
    out[n] = '}';
    out[n + 1] = '\0';
    return 1;
}

int main(int argc, char **argv)
{
    const char *dir = ".";
    long limit = 0;
    long max_report = 5;
    long files = 0;
    long lines = 0;
    long with_meta = 0;
    long mismatches = 0;
    long parse_errors = 0;
    long reported = 0;
    int i;

    for (i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--dir") == 0 && i + 1 < argc) {
            dir = argv[++i];
        } else if (strcmp(argv[i], "--limit") == 0 && i + 1 < argc) {
            limit = atol(argv[++i]);
        } else if (strcmp(argv[i], "--max-report") == 0 && i + 1 < argc) {
            max_report = atol(argv[++i]);
        } else {
            fprintf(stderr, "usage: %s [--dir DIR] [--limit N] [--max-report N]\n",
                    argv[0]);
            return 2;
        }
    }

    {
        char path[4096];
        DIR *d;

        (void)snprintf(path, sizeof(path), "%s/corpus/raw", dir);
        d = opendir(path);
        if (d == NULL) {
            fprintf(stderr, "cannot open %s\n", path);
            return 2;
        }
        for (;;) {
            struct dirent *de = readdir(d);
            FILE *fp;
            char file[8192];

            if (de == NULL) {
                break;
            }
            if (!ends_with_jsonl(de->d_name)) {
                continue;
            }
            (void)snprintf(file, sizeof(file), "%s/%s", path, de->d_name);
            fp = fopen(file, "rb");
            if (fp == NULL) {
                fprintf(stderr, "cannot open %s\n", file);
                closedir(d);
                return 2;
            }
            files++;
            while (fgets(linebuf, (int)sizeof(linebuf), fp) != NULL) {
                size_t n = strlen(linebuf);
                rp_event ev;
                rp_buf out;
                char err[256];
                int had_meta;
                int rc;

                while (n > 0 && (linebuf[n - 1] == '\n' || linebuf[n - 1] == '\r')) {
                    linebuf[--n] = '\0';
                }
                if (n == 0) {
                    continue;
                }
                lines++;
                had_meta = strip_meta(linebuf, basebuf, sizeof(basebuf));
                with_meta += had_meta;

                rc = rp_mjai_parse(basebuf, &ev, err, sizeof(err));
                if (rc != RP_OK) {
                    parse_errors++;
                    if (reported < max_report) {
                        printf("PARSE %s:%ld: %s\n", file, lines, err);
                        reported++;
                    }
                    continue;
                }
                rp_buf_init(&out);
                (void)rp_mjai_write_event(&out, &ev);
                if (out.oom || out.data == NULL || strcmp(out.data, basebuf) != 0) {
                    mismatches++;
                    if (reported < max_report) {
                        size_t k = 0;
                        const char *a = basebuf;
                        const char *b = out.data != NULL ? out.data : "";

                        while (a[k] != '\0' && b[k] != '\0' && a[k] == b[k]) {
                            k++;
                        }
                        printf("DIFF %s:%ld at %zu\n  want: %s\n  got : %s\n",
                               file, lines, k, a, b);
                        reported++;
                    }
                }
                rp_buf_free(&out);
                if (limit > 0 && lines >= limit) {
                    fclose(fp);
                    goto done;
                }
            }
            fclose(fp);
        }
        closedir(d);
    }

done:
    printf("roundtrip: files=%ld lines=%ld with_meta=%ld parse_errors=%ld "
           "mismatch=%ld\n", files, lines, with_meta, parse_errors, mismatches);
    return (mismatches == 0 && parse_errors == 0) ? 0 : 1;
}
