/* selfplay.c —— 用 C 版 arena 跑自对弈。
 *
 * 两个内置策略，用来和 Rust 侧 oracle 做逐字节差分：
 *   tsumogiri：能打牌就打最后摸到的那张（对应 libriichi 的 Tsumogiri）；
 *   script   ：能和就和、能立直就立直、否则打掩码里第一个候选
 *              （对应 oracle_export.rs 的 ScriptAgent）。
 *
 * 两者都不写 meta，所以和 Rust 侧 EventExt::no_meta 的日志可以直接字节比较。
 * 后面接 ONNX 策略时，把 pick_* 换成“从 q_values 里按掩码取 argmax”即可。
 */
#include "arena.h"
#include "ort.h"
#include "rp.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static void usage(const char *argv0)
{
    fprintf(stderr,
            "usage: %s --nonce N --key K --out FILE [--obs-version 3] "
            "[--games N] [--policy tsumogiri|script|onnx] [--model FILE]\n"
            "       [--no-log] [--no-obs] [--gzip-level 1..9]\n",
            argv0);
}

/* 掩码里 0..36 有没有可打的牌，返回第一个可打的动作下标，没有则 -1。 */
static int first_discard(const uint8_t mask[RP_ACTION_SPACE])
{
    int t;
    for (t = 0; t < 37; t++) {
        if (mask[t]) {
            return t;
        }
    }
    return -1;
}

/* tsumogiri：打最后摸到的那张。 */
static void pick_tsumogiri(const rp_decision *d, rp_reaction *r)
{
    int pai = first_discard(d->mask);
    r->seat = d->seat;
    if (pai >= 0 && d->last_self_tsumo >= 0) {
        r->ev.type = RP_EV_DAHAI;
        r->ev.actor = (uint8_t)d->seat;
        r->ev.pai = (uint8_t)d->last_self_tsumo;
        r->ev.tsumogiri = 1;
    }
}

static uint8_t tile_akaize(uint8_t t)
{
    if (t < 27 && t % 9 == 4) {
        return (uint8_t)(34 + t / 9);
    }
    return t;
}

/* 吃：consumed 中的赤五替换规则与 mortal.rs 完全一致。 */
static int pick_chi(const rp_decision *d, rp_reaction *r, int kind)
{
    uint8_t pai = (uint8_t)d->last_kawa_tile;
    uint8_t first, last;
    int can_aka = 0;
    if (pai >= 34 || pai >= 27) {
        return 0;
    }
    if (kind == 0) { /* low */
        uint8_t num = (uint8_t)(pai % 9);
        first = rp_tile_next(pai);
        can_aka = (num == 2 || num == 3) ? d->akas_in_hand[pai / 9] : 0;
        r->ev.consumed[0] = can_aka ? tile_akaize(first) : first;
        r->ev.consumed[1] = can_aka ? tile_akaize(rp_tile_next(first))
                                    : rp_tile_next(first);
    } else if (kind == 1) { /* mid */
        uint8_t num = (uint8_t)(pai % 9);
        can_aka = (num == 3 || num == 5) ? d->akas_in_hand[pai / 9] : 0;
        r->ev.consumed[0] =
            can_aka ? tile_akaize(rp_tile_prev(pai)) : rp_tile_prev(pai);
        r->ev.consumed[1] =
            can_aka ? tile_akaize(rp_tile_next(pai)) : rp_tile_next(pai);
    } else { /* high */
        uint8_t num = (uint8_t)(pai % 9);
        last = rp_tile_prev(pai);
        can_aka = (num == 5 || num == 6) ? d->akas_in_hand[pai / 9] : 0;
        r->ev.consumed[0] =
            can_aka ? tile_akaize(rp_tile_prev(last)) : rp_tile_prev(last);
        r->ev.consumed[1] = can_aka ? tile_akaize(last) : last;
    }
    r->ev.type = RP_EV_CHI;
    r->ev.actor = (uint8_t)d->seat;
    r->ev.target = d->cans.target_actor;
    r->ev.pai = pai;
    r->ev.n_consumed = 2;
    return 1;
}

/* script：和 > 立直 > 杠/碰/吃 > 打第一张候选。 */
static void pick_script(const rp_decision *d, rp_reaction *r)
{
    r->seat = d->seat;
    if (d->cans.can_ron_agari) {
        r->ev.type = RP_EV_HORA;
        r->ev.actor = (uint8_t)d->seat;
        r->ev.target = d->cans.target_actor;
        return;
    }
    if (d->cans.can_tsumo_agari) {
        r->ev.type = RP_EV_HORA;
        r->ev.actor = (uint8_t)d->seat;
        r->ev.target = (uint8_t)d->seat;
        return;
    }
    if (d->cans.can_riichi) {
        r->ev.type = RP_EV_REACH;
        r->ev.actor = (uint8_t)d->seat;
        return;
    }
    if (d->last_kawa_tile >= 0) {
        uint8_t pai = (uint8_t)d->last_kawa_tile;
        if (d->cans.can_daiminkan) {
            r->ev.type = RP_EV_DAIMINKAN;
            r->ev.actor = (uint8_t)d->seat;
            r->ev.target = d->cans.target_actor;
            r->ev.pai = pai;
            r->ev.n_consumed = 3;
            if (rp_tile_is_aka(pai)) {
                r->ev.consumed[0] = rp_tile_deaka(pai);
                r->ev.consumed[1] = rp_tile_deaka(pai);
                r->ev.consumed[2] = rp_tile_deaka(pai);
            } else {
                r->ev.consumed[0] = tile_akaize(pai);
                r->ev.consumed[1] = pai;
                r->ev.consumed[2] = pai;
            }
            return;
        }
        if (d->cans.can_pon) {
            r->ev.type = RP_EV_PON;
            r->ev.actor = (uint8_t)d->seat;
            r->ev.target = d->cans.target_actor;
            r->ev.pai = pai;
            r->ev.n_consumed = 2;
            if (pai < 27 && pai % 9 == 4 && d->akas_in_hand[pai / 9]) {
                r->ev.consumed[0] = tile_akaize(pai);
                r->ev.consumed[1] = rp_tile_deaka(pai);
            } else {
                r->ev.consumed[0] = rp_tile_deaka(pai);
                r->ev.consumed[1] = rp_tile_deaka(pai);
            }
            return;
        }
        if (d->cans.can_chi_low && pick_chi(d, r, 0)) {
            return;
        }
        if (d->cans.can_chi_mid && pick_chi(d, r, 1)) {
            return;
        }
        if (d->cans.can_chi_high && pick_chi(d, r, 2)) {
            return;
        }
    }
    if (d->cans.can_ankan && d->n_ankan > 0) {
        uint8_t t = d->ankan[0];
        int k;
        r->ev.type = RP_EV_ANKAN;
        r->ev.actor = (uint8_t)d->seat;
        r->ev.n_consumed = 4;
        r->ev.consumed[0] = tile_akaize(t);
        for (k = 1; k < 4; k++) {
            r->ev.consumed[k] = t;
        }
        return;
    }
    if (d->cans.can_kakan && d->n_kakan > 0) {
        uint8_t t = d->kakan[0];
        int can_aka = (t < 27 && t % 9 == 4) ? d->akas_in_hand[t / 9] : 0;
        r->ev.type = RP_EV_KAKAN;
        r->ev.actor = (uint8_t)d->seat;
        r->ev.n_consumed = 3;
        r->ev.pai = can_aka ? tile_akaize(t) : rp_tile_deaka(t);
        r->ev.consumed[0] = can_aka ? rp_tile_deaka(t) : tile_akaize(t);
        r->ev.consumed[1] = rp_tile_deaka(t);
        r->ev.consumed[2] = rp_tile_deaka(t);
        return;
    }
    if (d->cans.can_discard) {
        int pai = first_discard(d->mask);
        if (pai >= 0) {
            r->ev.type = RP_EV_DAHAI;
            r->ev.actor = (uint8_t)d->seat;
            r->ev.pai = (uint8_t)pai;
            r->ev.tsumogiri = (pai == d->last_self_tsumo);
        }
    }
}

/* ------------------------------------------------------------------ */
/* ONNX 策略：把 q_values 的 argmax 翻译成事件（对应 mortal.rs 的映射）。 */
/* ------------------------------------------------------------------ */

/* 计算 q argmax（只看掩码为真的动作；并列取下标小的）。 */
static int argmax_masked(const float q[RP_ACTION_SPACE],
                         const uint8_t mask[RP_ACTION_SPACE])
{
    int best = -1;
    int i;
    for (i = 0; i < RP_ACTION_SPACE; i++) {
        if (!mask[i]) {
            continue;
        }
        if (best < 0 || q[i] > q[best]) {
            best = i;
        }
    }
    return best;
}

/* 把 q_values（原长 46）里的掩码项压紧，写进 meta。 */
static void fill_meta(rp_meta *m, const float q[RP_ACTION_SPACE],
                      const uint8_t mask[RP_ACTION_SPACE],
                      const rp_decision *d, int batch)
{
    static float store[4][RP_ACTION_SPACE];
    int n = 0, i;

    memset(m, 0, sizeof(*m));
    for (i = 0; i < RP_ACTION_SPACE; i++) {
        if (mask[i]) {
            store[d->seat][n++] = q[i];
            m->mask_bits |= (uint64_t)1 << i;
        }
    }
    m->n_q = n;
    m->q = store[d->seat];
    m->has_mask = 1;
    m->has_greedy = 1;
    m->is_greedy = 1;
    m->has_batch = 1;
    m->batch_size = batch;
    m->has_shanten = 1;
    m->shanten = d->shanten;
    m->has_furiten = 1;
    m->at_furiten = d->at_furiten;
}

int main(int argc, char **argv)
{
    uint64_t nonce = 0;
    uint64_t key = 0;
    const char *out = NULL;
    const char *policy = "tsumogiri";
    const char *model = NULL;
    rp_ort *ort = NULL;
    int obs_version = 3;
    int obs_h = 1012;
    int games = 1;
    int bench = 0;
    int no_log = 0;
    int no_obs = 0;
    int gzip_level = 1;  /* 训练日志：默认最快压缩；要最小体积用 --gzip-level 9 */
    long long total_dec = 0;
    double t0 = 0, t1 = 0;
    int gi;
    char err[256];
    char names[4][32];
    int i;

    for (i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--nonce") && i + 1 < argc) {
            nonce = strtoull(argv[++i], NULL, 0);
        } else if (!strcmp(argv[i], "--key") && i + 1 < argc) {
            key = strtoull(argv[++i], NULL, 0);
        } else if (!strcmp(argv[i], "--out") && i + 1 < argc) {
            out = argv[++i];
        } else if (!strcmp(argv[i], "--obs-version") && i + 1 < argc) {
            obs_version = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--games") && i + 1 < argc) {
            games = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--policy") && i + 1 < argc) {
            policy = argv[++i];
        } else if (!strcmp(argv[i], "--model") && i + 1 < argc) {
            model = argv[++i];
        } else if (!strcmp(argv[i], "--bench")) {
            bench = 1;
        } else if (!strcmp(argv[i], "--no-log")) {
            no_log = 1;
        } else if (!strcmp(argv[i], "--no-obs")) {
            no_obs = 1;
        } else if (!strcmp(argv[i], "--gzip-level") && i + 1 < argc) {
            gzip_level = atoi(argv[++i]);
        } else {
            usage(argv[0]);
            return 2;
        }
    }
    if (out == NULL) {
        usage(argv[0]);
        return 2;
    }
    if (strcmp(policy, "tsumogiri") && strcmp(policy, "script") &&
        strcmp(policy, "onnx")) {
        usage(argv[0]);
        return 2;
    }
    if (!strcmp(policy, "onnx")) {
        rp_ort_config cfg;
        if (model == NULL) {
            fprintf(stderr, "onnx policy requires --model\n");
            return 2;
        }
        memset(&cfg, 0, sizeof(cfg));
        cfg.model_path = model;
        cfg.obs_h = obs_version == 1 ? 938 : obs_version == 2 ? 942
                   : obs_version == 3 ? 934 : RP_OBS_H;
        cfg.intra_threads = 1;
        if (rp_ort_open(&ort, &cfg, err, sizeof(err)) != RP_OK) {
            fprintf(stderr, "rp_ort_open: %s\n", err);
            return 1;
        }
    }
    obs_h = obs_version == 1 ? 938 : obs_version == 2 ? 942
          : obs_version == 3 ? 934 : RP_OBS_H;
    for (i = 0; i < 4; i++) {
        snprintf(names[i], sizeof(names[i]), "%s", policy);
    }

    {
        struct timespec ts;
        clock_gettime(CLOCK_MONOTONIC, &ts);
        t0 = (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
    }
    for (gi = 0; gi < games; gi++) {
        rp_game *g = rp_game_new(names, obs_version, err, sizeof(err));
        rp_decision dec[4];
        int n_dec = 0;
        rp_arena_result r;

        if (g == NULL) {
            fprintf(stderr, "rp_game_new: %s\n", err);
            return 1;
        }
        rp_game_set_need_obs(g, !no_obs);
        rp_game_set_gzip_level(g, gzip_level);
        /* out 里写 {nonce} 时按局号展开，方便一次跑很多局各写一个文件。 */
        char log_path[1024];
        const char *lp = no_log ? NULL : out;
        if (lp != NULL) {
            const char *tmpl = strstr(out, "{nonce}");
            if (tmpl != NULL) {
                size_t pre = (size_t)(tmpl - out);
                snprintf(log_path, sizeof(log_path), "%.*s%llu%s",
                         (int)pre, out, (unsigned long long)(nonce + (uint64_t)gi),
                         tmpl + 7);
                lp = log_path;
            }
        }
        if (rp_game_start(g, nonce + (uint64_t)gi, key, lp,
                          err, sizeof(err)) != RP_OK) {
            fprintf(stderr, "rp_game_start: %s\n", err);
            rp_game_free(g);
            return 1;
        }

        for (;;) {
            r = rp_game_poll(g, dec, &n_dec, err, sizeof(err));
            if (r == RP_ARENA_ERROR) {
                fprintf(stderr, "poll: %s\n", err);
                rp_game_free(g);
                return 1;
            }
            if (r == RP_ARENA_END) {
                if (rp_game_commit(g, NULL, 0, err, sizeof(err)) != RP_OK) {
                    fprintf(stderr, "commit: %s\n", err);
                    rp_game_free(g);
                    return 1;
                }
                break;
            }
            {
                rp_reaction react[4];
                int k;

                memset(react, 0, sizeof(react));
                if (!strcmp(policy, "onnx")) {
                    static float q[4][RP_ACTION_SPACE];
                    static float qk[4][RP_ACTION_SPACE];
                    static float obs_batch[4][RP_OBS_H][RP_OBS_W];
                    static float kan_batch[4][RP_OBS_H][RP_OBS_W];
                    static unsigned char mask_batch[4][RP_ACTION_SPACE];
                    static unsigned char kan_mask_batch[4][RP_ACTION_SPACE];
                    int kan_tile[4];
                    int has_kan = 0;
                    for (k = 0; k < n_dec; k++) {
                        memcpy(obs_batch[k], dec[k].obs,
                               sizeof(float) * (size_t)obs_h * RP_OBS_W);
                        memcpy(mask_batch[k], dec[k].mask, RP_ACTION_SPACE);
                        memset(kan_mask_batch[k], 0, RP_ACTION_SPACE);
                        kan_tile[k] = -1;
                        if (dec[k].kan_obs != NULL) {
                            memcpy(kan_batch[k], dec[k].kan_obs,
                                   sizeof(float) * (size_t)obs_h * RP_OBS_W);
                            memcpy(kan_mask_batch[k], dec[k].kan_mask,
                                   RP_ACTION_SPACE);
                            has_kan = 1;
                        }
                    }
                    if (rp_ort_q_values_masked(ort, &obs_batch[0][0][0],
                                               &mask_batch[0][0], n_dec,
                                               &q[0][0], err, sizeof(err)) != RP_OK) {
                        fprintf(stderr, "infer: %s\n", err);
                        rp_game_free(g);
                        return 1;
                    }
                    if (has_kan && rp_ort_q_values_masked(ort, &kan_batch[0][0][0],
                                                          &kan_mask_batch[0][0],
                                                          n_dec, &qk[0][0],
                                                          err, sizeof(err)) != RP_OK) {
                        fprintf(stderr, "infer(kan): %s\n", err);
                        rp_game_free(g);
                        return 1;
                    }
                    for (k = 0; k < n_dec; k++) {
                        if (dec[k].kan_obs != NULL) {
                            kan_tile[k] = argmax_masked(qk[k], dec[k].kan_mask);
                        }
                    }
                    for (k = 0; k < n_dec; k++) {
                        int a = argmax_masked(q[k], dec[k].mask);
                        react[k].seat = dec[k].seat;
                        react[k].ev.type = RP_EV_NONE;
                        react[k].ev.actor = 0xff;
                        react[k].ev.target = 0xff;
                        react[k].ev.pai = 0xff;
                        (void)rp_action_to_event(&dec[k], a, kan_tile[k],
                                                 &react[k].ev);
                        fill_meta(&react[k].meta, q[k], dec[k].mask, &dec[k],
                                  n_dec);
                        react[k].has_meta = 1;
                    }
                } else {
                    for (k = 0; k < n_dec; k++) {
                        react[k].seat = dec[k].seat;
                        react[k].ev.type = RP_EV_NONE;
                        react[k].ev.actor = 0xff;
                        react[k].ev.target = 0xff;
                        react[k].ev.pai = 0xff;
                        if (!strcmp(policy, "script")) {
                            pick_script(&dec[k], &react[k]);
                        } else {
                            pick_tsumogiri(&dec[k], &react[k]);
                        }
                    }
                }
                total_dec += n_dec;
                if (rp_game_commit(g, react, n_dec, err, sizeof(err)) != RP_OK) {
                    fprintf(stderr, "commit: %s\n", err);
                    rp_game_free(g);
                    return 1;
                }
            }
        }
        if (!bench) {
            const int32_t *sc = rp_game_scores(g);
            fprintf(stderr, "game %d: %d %d %d %d\n", gi, sc[0], sc[1], sc[2], sc[3]);
        }
        rp_game_free(g);
    }
    {
        struct timespec ts;
        clock_gettime(CLOCK_MONOTONIC, &ts);
        t1 = (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
    }
    if (bench) {
        double el = t1 - t0;
        fprintf(stderr,
                "bench: policy=%s obs=v%d games=%d decisions=%lld sec=%.3f "
                "games/s=%.1f decisions/s=%.0f\n",
                policy, obs_version, games, total_dec, el,
                el > 0 ? games / el : 0.0, el > 0 ? (double)total_dec / el : 0.0);
    }
    if (ort != NULL) {
        rp_ort_close(ort);
    }
    return 0;
}
