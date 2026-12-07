/* check_deal.c —— 校验 rp_deal_from_seed 与 Rust oracle 导出的牌山逐张一致。
 *
 * walls.bin 格式（oracle/FORMAT.md）：
 *   header 12B : "MCWA" + u32 version(=1) + u32 count
 *   每条 156B  : u64 nonce, u64 key, u8 kyoku, u8 honba, u16 pad, u8 wall[136]
 *
 * 用法：
 *   ./build/check_deal --dir .            # 全量 4523 条
 *   ./build/check_deal --dir . --limit 10 --verbose
 *   ./build/check_deal --rng <seedhex>    # 打印前 16 个 u32，便于和 Rust/Python 对拍
 */
#include "rp.h"
#include "rng.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define WALL_REC 156
#define WALL_HDR 12

static const char *tile_name(uint8_t t)
{
    static const char *names[38] = {
        "1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m",
        "1p", "2p", "3p", "4p", "5p", "6p", "7p", "8p", "9p",
        "1s", "2s", "3s", "4s", "5s", "6s", "7s", "8s", "9s",
        "E", "S", "W", "N", "P", "F", "C", "5mr", "5pr", "5sr", "?"
    };
    return t < 38 ? names[t] : "??";
}

static const char *join_tiles(const uint8_t *ts, int n)
{
    static char buf[512];
    size_t off = 0;

    buf[0] = '\0';
    for (int i = 0; i < n && off < sizeof(buf) - 8; i++) {
        off += (size_t)snprintf(buf + off, sizeof(buf) - off, "%s%s",
                                i ? " " : "", tile_name(ts[i]));
    }
    return buf;
}

static int check_rng(const char *hex)
{
    uint8_t seed[32];
    rp_rng rng;

    if (strlen(hex) != 64) {
        fprintf(stderr, "--rng 需要 64 个十六进制字符\n");
        return 2;
    }
    for (int i = 0; i < 32; i++) {
        unsigned v = 0;
        if (sscanf(hex + i * 2, "%2x", &v) != 1) {
            fprintf(stderr, "seed 解析失败\n");
            return 2;
        }
        seed[i] = (uint8_t)v;
    }
    rp_rng_init(&rng, seed);
    for (int i = 0; i < 16; i++) {
        printf("%u%c", rp_rng_u32(&rng), i == 15 ? '\n' : ' ');
    }
    return 0;
}

int main(int argc, char **argv)
{
    const char *dir = ".";
    int limit = 0;
    int verbose = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--dir") == 0 && i + 1 < argc) {
            dir = argv[++i];
        } else if (strcmp(argv[i], "--limit") == 0 && i + 1 < argc) {
            limit = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--verbose") == 0) {
            verbose = 1;
        } else if (strcmp(argv[i], "--rng") == 0 && i + 1 < argc) {
            return check_rng(argv[++i]);
        } else {
            fprintf(stderr, "未知参数: %s\n", argv[i]);
            return 2;
        }
    }

    char path[1024];
    snprintf(path, sizeof(path), "%s/vectors/walls.bin", dir);
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "打不开 %s\n", path);
        return 2;
    }

    unsigned char hdr[WALL_HDR];
    if (fread(hdr, 1, sizeof(hdr), f) != sizeof(hdr) || memcmp(hdr, "MCWA", 4) != 0) {
        fprintf(stderr, "%s 头部不是 MCWA\n", path);
        fclose(f);
        return 2;
    }
    uint32_t version = (uint32_t)hdr[4] | ((uint32_t)hdr[5] << 8)
                     | ((uint32_t)hdr[6] << 16) | ((uint32_t)hdr[7] << 24);
    uint32_t count = (uint32_t)hdr[8] | ((uint32_t)hdr[9] << 8)
                   | ((uint32_t)hdr[10] << 16) | ((uint32_t)hdr[11] << 24);
    if (version != 1) {
        fprintf(stderr, "walls.bin 版本 %u，期望 1\n", version);
        fclose(f);
        return 2;
    }

    int checked = 0;
    int bad = 0;
    for (uint32_t i = 0; i < count; i++) {
        unsigned char rec[WALL_REC];
        if (fread(rec, 1, sizeof(rec), f) != sizeof(rec)) {
            fprintf(stderr, "第 %u 条读不全\n", i);
            fclose(f);
            return 2;
        }
        if (limit > 0 && checked >= limit) {
            break;
        }

        uint64_t nonce = 0;
        uint64_t key = 0;
        for (int b = 0; b < 8; b++) {
            nonce |= (uint64_t)rec[b] << (8 * b);
            key |= (uint64_t)rec[8 + b] << (8 * b);
        }
        uint8_t kyoku = rec[16];
        uint8_t honba = rec[17];
        const unsigned char *want = rec + 20;

        uint8_t got[RP_WALL_LEN];
        int rc = rp_deal_from_seed(nonce, key, kyoku, honba, got);
        if (rc != RP_OK) {
            fprintf(stderr, "第 %u 条: rp_deal_from_seed 返回 %d (%s)\n",
                    i, rc, rp_last_error(NULL));
            fclose(f);
            return 1;
        }
        checked++;
        if (memcmp(got, want, RP_WALL_LEN) != 0) {
            bad++;
            if (bad <= 5) {
                int first = 0;
                while (first < RP_WALL_LEN && got[first] == want[first]) {
                    first++;
                }
                printf("MISMATCH #%u nonce=%llu key=%llu kyoku=%u honba=%u at tile %d: got %s want %s\n",
                       i, (unsigned long long)nonce, (unsigned long long)key,
                       kyoku, honba, first,
                       tile_name(got[first]), tile_name(want[first]));
                if (verbose) {
                    printf("  got : %s\n", join_tiles(got, RP_WALL_LEN));
                    printf("  want: %s\n", join_tiles(want, RP_WALL_LEN));
                }
            }
        } else if (verbose) {
            printf("ok #%u nonce=%llu key=%llu kyoku=%u honba=%u\n", i,
                   (unsigned long long)nonce, (unsigned long long)key, kyoku, honba);
        }
    }
    fclose(f);

    printf("check_deal: checked=%d bad=%d (walls.bin count=%u)\n", checked, bad, count);
    return bad == 0 ? 0 : 1;
}
