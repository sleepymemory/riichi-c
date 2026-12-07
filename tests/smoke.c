/* smoke.c —— 冒烟测试：ABI/错误路径/一局最简单的状态推进。
 *
 * 不依赖语料文件，因此可以在任何机器上 `make test`。真正的大规模校验在
 * tools/replay_diff.c（用 9 万多条 oracle 记录逐位对比）。
 */
#include <stdio.h>
#include <string.h>

#include "rp.h"

static int fails;

#define CHECK(cond)                                                          \
    do {                                                                     \
        if (!(cond)) {                                                       \
            printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);           \
            fails++;                                                         \
        }                                                                    \
    } while (0)

/* 0..33 的牌 -> mjai 字符串。 */
static const char *tile_name(int id)
{
    static const char *const m[9] = { "1m", "2m", "3m", "4m", "5m",
                                      "6m", "7m", "8m", "9m" };
    static const char *const p[9] = { "1p", "2p", "3p", "4p", "5p",
                                      "6p", "7p", "8p", "9p" };
    static const char *const s[9] = { "1s", "2s", "3s", "4s", "5s",
                                      "6s", "7s", "8s", "9s" };
    /* mjai 协议的字牌写法是字母，不是 1z..7z。 */
    static const char *const z[7] = { "E", "S", "W", "N", "P", "F", "C" };
    if (id < 9) {
        return m[id];
    }
    if (id < 18) {
        return p[id - 9];
    }
    if (id < 27) {
        return s[id - 18];
    }
    return z[id - 27];
}

/* 造一条合法 start_kyoku：座位 0 手牌 123456789m 123p 4p，听 4p。 */
static void make_start_kyoku(char *buf, size_t n)
{
    /* 四家各 13 张；不同座位之间允许重复（牌山里有 4 张）。 */
    static const int hands[4][13] = {
        { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 },
        { 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25 },
        { 26, 27, 28, 29, 30, 31, 32, 33, 0, 1, 2, 3, 4 },
        { 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17 },
    };
    size_t off = 0;
    off += (size_t)snprintf(buf + off, n - off,
        "{\"type\":\"start_kyoku\",\"bakaze\":\"E\",\"dora_marker\":\"1m\","
        "\"kyoku\":1,\"honba\":0,\"kyotaku\":0,\"oya\":0,"
        "\"scores\":[25000,25000,25000,25000],\"tehais\":[");
    for (int s = 0; s < 4; s++) {
        off += (size_t)snprintf(buf + off, n - off, "%s[", s ? "," : "");
        for (int k = 0; k < 13; k++) {
            off += (size_t)snprintf(buf + off, n - off, "%s\"%s\"",
                                    k ? "," : "", tile_name(hands[s][k]));
        }
        off += (size_t)snprintf(buf + off, n - off, "]");
    }
    snprintf(buf + off, n - off, "]}");
}

int main(void)
{
    CHECK(rp_abi_version() == 1);
    CHECK(strcmp(rp_version_string(), "0.1.0") == 0);

    uint32_t h = 0, w = 0;
    CHECK(rp_obs_shape(4, &h, &w) == RP_OBS_LEN && h == 1012 && w == 34);
    CHECK(rp_obs_shape(1, &h, &w) == 938 * 34);
    CHECK(rp_obs_shape(0, &h, &w) == 0);
    CHECK(rp_obs_shape(99, &h, &w) == 0);
    CHECK(sizeof(rp_cans) == 13);

    rp_ctx *ctx = NULL;
    CHECK(rp_init(&ctx, NULL) == RP_OK && ctx != NULL);
    CHECK(strcmp(rp_last_error(ctx), "no error") == 0);

    rp_config bad = { 4, 1 };
    rp_ctx *ctx2 = NULL;
    CHECK(rp_init(&ctx2, &bad) == RP_ERR_INVALID_ARG && ctx2 == NULL);

    rp_config badver = { 9, 0 };
    CHECK(rp_init(&ctx2, &badver) == RP_ERR_UNSUPPORTED && ctx2 == NULL);

    rp_ps *ps = NULL;
    CHECK(rp_ps_new(ctx, 0, &ps) == RP_OK && ps != NULL);
    rp_ps *bad_ps = (rp_ps *)0x1;
    CHECK(rp_ps_new(ctx, 4, &bad_ps) == RP_ERR_INVALID_ARG && bad_ps == NULL);

    rp_cans cans;
    memset(&cans, 0xAA, sizeof cans);

    /* 非状态事件：不改变状态，但也不能报错。 */
    CHECK(rp_ps_update(ps, "{\"type\":\"start_game\"}", &cans) == RP_OK);
    CHECK(!cans.can_discard && !cans.can_riichi);

    /* 非法 JSON 必须是 RP_ERR_PARSE，而不是崩。 */
    CHECK(rp_ps_update(ps, "{\"type\":", &cans) == RP_ERR_PARSE);

    char line[2048];
    make_start_kyoku(line, sizeof line);
    CHECK(rp_ps_update(ps, line, &cans) == RP_OK);
    CHECK(!cans.can_discard && !cans.can_chi_low);

    /* 摸到 4p 成和。 */
    CHECK(rp_ps_update(ps, "{\"type\":\"tsumo\",\"actor\":0,\"pai\":\"4p\"}",
                       &cans) == RP_OK);
    CHECK(cans.can_discard == 1);
    CHECK(cans.can_tsumo_agari == 1);
    CHECK(cans.target_actor == 0);

    /* 4p 只剩 3 张可打，其他牌都可以打。 */
    CHECK(rp_ps_update(ps, "{\"type\":\"dahai\",\"actor\":0,\"pai\":\"9m\","
                           "\"tsumogiri\":false}", &cans) == RP_OK);
    CHECK(!cans.can_discard && !cans.can_tsumo_agari);

    /* rp_ps_update_n（一次解析、多座位）必须与逐个 update 得到相同的 cans。 */
    {
        rp_ps *ba[4], *bb[4];
        int ok = 1;
        for (int i = 0; i < 4; i++) {
            ok &= rp_ps_new(ctx, (uint8_t)i, &ba[i]) == RP_OK;
            ok &= rp_ps_new(ctx, (uint8_t)i, &bb[i]) == RP_OK;
        }
        CHECK(ok);
        static const char *seq[3];
        seq[0] = line;
        seq[1] = "{\"type\":\"tsumo\",\"actor\":0,\"pai\":\"4p\"}";
        seq[2] = "{\"type\":\"dahai\",\"actor\":0,\"pai\":\"9m\","
                 "\"tsumogiri\":false}";
        for (int k = 0; k < 3; k++) {
            rp_cans ca[4];
            CHECK(rp_ps_update_n(ba, 4, seq[k], ca) == RP_OK);
            for (int i = 0; i < 4; i++) {
                rp_cans cb;
                CHECK(rp_ps_update(bb[i], seq[k], &cb) == RP_OK);
                CHECK(memcmp(&ca[i], &cb, sizeof cb) == 0);
            }
        }
        for (int i = 0; i < 4; i++) {
            rp_ps_free(ba[i]);
            rp_ps_free(bb[i]);
        }
    }

    /* v4 观测：SP 段已接入，必须成功且产出非空特征。 */
    {
        float obs[RP_OBS_LEN];
        uint8_t mask[RP_ACTION_SPACE];
        int nz = 0;

        CHECK(rp_ps_encode_obs(ps, 0, obs, mask) == RP_OK);
        for (size_t i = 0; i < (size_t)RP_OBS_LEN; i++) {
            if (obs[i] != 0.f) {
                nz++;
            }
        }
        CHECK(nz > 0);
    }

    /* v3 观测走另一条分支（无 SP 段，934 行）。 */
    {
        rp_config cfg3;
        rp_ctx *ctx3 = NULL;
        rp_ps *ps3 = NULL;
        float obs3[RP_OBS_LEN];
        uint8_t mask3[RP_ACTION_SPACE];

        cfg3.obs_version = 3;
        cfg3.flags = 0;
        CHECK(rp_init(&ctx3, &cfg3) == RP_OK);
        CHECK(rp_ps_new(ctx3, 0, &ps3) == RP_OK);
        CHECK(rp_ps_update(ps3, line, NULL) == RP_OK);
        CHECK(rp_ps_encode_obs(ps3, 0, obs3, mask3) == RP_OK);
        rp_ps_free(ps3);
        rp_free(ctx3);
    }

    /* M4：gzip 日志写出（一行事件 + 换行），文件必须非空。 */
    {
        char err[256];
        const char *log_path = "build/smoke-log.json.gz";
        rp_log *log = rp_log_open(log_path, err, sizeof(err));

        CHECK(log != NULL);
        CHECK(rp_log_write(log, "{\"type\":\"end_game\"}", 19) == RP_OK);
        CHECK(rp_log_close(log) == RP_OK);
        FILE *f = fopen(log_path, "rb");
        long sz = 0;

        CHECK(f != NULL);
        if (f != NULL) {
            (void)fseek(f, 0, SEEK_END);
            sz = ftell(f);
            fclose(f);
        }
        CHECK(sz > 0);
    }

    rp_ps_free(ps);
    rp_free(ctx);

    if (fails) {
        printf("%d check(s) failed\n", fails);
        return 1;
    }
    printf("smoke: all checks passed (abi %u, lib %s)\n", rp_abi_version(),
           rp_version_string());
    return 0;
}
