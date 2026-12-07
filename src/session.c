/* session.c —— N 局锁步的向量环境（见 session.h 的说明）。 */
#include "session.h"
#include "internal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct rp_session {
    int n_games;
    int obs_version;
    int refill;
    int need_obs;
    int gzip_level;

    char names[4][32];
    rp_game *games[RP_SESSION_MAX_GAMES];
    uint8_t active[RP_SESSION_MAX_GAMES];
    int dec_start[RP_SESSION_MAX_GAMES];
    int react_n[RP_SESSION_MAX_GAMES];

    rp_decision dec[RP_SESSION_MAX_GAMES * 4];
    int dec_game[RP_SESSION_MAX_GAMES * 4];
    int n_dec;

    rp_reaction react[RP_SESSION_MAX_GAMES * 4];

    uint64_t cur_nonce;
    uint64_t key_base;
    int serial;
    char log_template[1024];

    int32_t *results;
    int n_results;
    int cap_results;
    int finished;
};

static void seterr(char *err, size_t errlen, const char *msg)
{
    if (err != NULL && errlen > 0) {
        snprintf(err, errlen, "%s", msg);
    }
}

static int grow_results(rp_session *s, char *err, size_t errlen)
{
    int ncap = s->cap_results == 0 ? 4096 : s->cap_results * 2;
    int32_t *p = (int32_t *)realloc(s->results,
                                    (size_t)ncap * 4 * sizeof(int32_t));
    if (p == NULL) {
        seterr(err, errlen, "session: out of memory growing results");
        return -1;
    }
    s->results = p;
    s->cap_results = ncap;
    return 0;
}

/* 起一局，放到 slot i。 */
static int start_one(rp_session *s, int i, char *err, size_t errlen)
{
    char path[1200];
    const char *lp = NULL;
    rp_game *g;

    if (s->log_template[0] != '\0') {
        /* 模板里最多展开一个 %d（局序号）。 */
        const char *pct = strstr(s->log_template, "%d");
        if (pct != NULL) {
            size_t pre = (size_t)(pct - s->log_template);
            snprintf(path, sizeof(path), "%.*s%d%s", (int)pre,
                     s->log_template, s->serial, pct + 2);
        } else {
            snprintf(path, sizeof(path), "%s", s->log_template);
        }
        lp = path;
    }

    g = rp_game_new(s->names, s->obs_version, err, errlen);
    if (g == NULL) {
        return -1;
    }
    rp_game_set_need_obs(g, s->need_obs);
    rp_game_set_gzip_level(g, s->gzip_level);
    if (rp_game_start(g, s->cur_nonce, s->key_base, lp, err, errlen) != RP_OK) {
        rp_game_free(g);
        return -1;
    }
    s->cur_nonce++;
    s->serial++;
    s->games[i] = g;
    s->active[i] = 1;
    return 0;
}

rp_session *rp_session_new(int n_games, int obs_version, int refill,
                           char names[4][32], char *err, size_t errlen)
{
    rp_session *s;

    if (n_games <= 0 || n_games > RP_SESSION_MAX_GAMES) {
        seterr(err, errlen, "session: n_games out of range");
        return NULL;
    }
    s = (rp_session *)calloc(1, sizeof(*s));
    if (s == NULL) {
        seterr(err, errlen, "session: out of memory");
        return NULL;
    }
    s->n_games = n_games;
    s->obs_version = obs_version;
    s->refill = refill;
    s->need_obs = 1;
    s->gzip_level = 1;
    if (names != NULL) {
        memcpy(s->names, names, sizeof(s->names));
    } else {
        for (int i = 0; i < 4; i++) {
            snprintf(s->names[i], sizeof(s->names[i]), "p%d", i);
        }
    }
    return s;
}

void rp_session_free(rp_session *s)
{
    if (s == NULL) {
        return;
    }
    for (int i = 0; i < s->n_games; i++) {
        if (s->games[i] != NULL) {
            rp_game_free(s->games[i]);
        }
    }
    free(s->results);
    free(s);
}

void rp_session_set_need_obs(rp_session *s, int need)
{
    if (s != NULL) {
        s->need_obs = need ? 1 : 0;
    }
}

void rp_session_set_gzip_level(rp_session *s, int level)
{
    if (s == NULL) {
        return;
    }
    if (level < 1) {
        level = 1;
    }
    if (level > 9) {
        level = 9;
    }
    s->gzip_level = level;
}

int rp_session_start(rp_session *s, uint64_t nonce_base, uint64_t key_base,
                     const char *log_template, char *err, size_t errlen)
{
    if (s == NULL) {
        seterr(err, errlen, "session: null session");
        return RP_ERR_INVALID_ARG;
    }
    s->cur_nonce = nonce_base;
    s->key_base = key_base;
    s->serial = 0;
    s->log_template[0] = '\0';
    if (log_template != NULL) {
        snprintf(s->log_template, sizeof(s->log_template), "%s", log_template);
    }
    for (int i = 0; i < s->n_games; i++) {
        if (start_one(s, i, err, errlen) != 0) {
            return RP_ERR_STATE;
        }
    }
    return RP_OK;
}

int rp_session_poll(rp_session *s, char *err, size_t errlen)
{
    if (s == NULL) {
        seterr(err, errlen, "session: null session");
        return RP_ERR_INVALID_ARG;
    }
retry:
    s->n_dec = 0;
    for (int i = 0; i < s->n_games; i++) {
        rp_decision tmp[4];
        int nd = 0;
        rp_arena_result r;

        if (!s->active[i]) {
            continue;
        }
        r = rp_game_poll(s->games[i], tmp, &nd, err, errlen);
        if (r == RP_ARENA_ERROR) {
            return RP_ERR_STATE;
        }
        if (r == RP_ARENA_END) {
            int32_t sc[4];
            const int32_t *src;

            if (rp_game_commit(s->games[i], NULL, 0, err, errlen) != RP_OK) {
                return RP_ERR_STATE;
            }
            src = rp_game_scores(s->games[i]);
            for (int k = 0; k < 4; k++) {
                sc[k] = src[k];
            }
            if (s->n_results == s->cap_results) {
                if (grow_results(s, err, errlen) != 0) {
                    return RP_ERR_OOM;
                }
            }
            memcpy(&s->results[(size_t)s->n_results * 4], sc,
                   sizeof(sc));
            s->n_results++;
            s->finished++;

            rp_game_free(s->games[i]);
            s->games[i] = NULL;
            s->active[i] = 0;
            s->react_n[i] = 0;

            if (s->refill) {
                if (start_one(s, i, err, errlen) != 0) {
                    return RP_ERR_STATE;
                }
            }
            continue;
        }

        s->dec_start[i] = s->n_dec;
        s->react_n[i] = nd;
        for (int k = 0; k < nd; k++) {
            s->dec[s->n_dec] = tmp[k];
            s->dec_game[s->n_dec] = i;
            s->n_dec++;
        }
    }
    /* 本轮所有活跃局恰好都在同一 poll 里结束并被 refill：新局还没开牌，
     * 需要再 poll 一次才能拿到决策（否则调用方会误以为采样结束）。 */
    if (s->n_dec == 0 && s->refill) {
        for (int i = 0; i < s->n_games; i++) {
            if (s->active[i]) {
                goto retry;
            }
        }
    }
    return s->n_dec;
}

const rp_decision *rp_session_decisions(const rp_session *s, int *n)
{
    if (n != NULL) {
        *n = s == NULL ? 0 : s->n_dec;
    }
    return s == NULL ? NULL : s->dec;
}

int rp_session_game_of(const rp_session *s, int i)
{
    if (s == NULL || i < 0 || i >= s->n_dec) {
        return -1;
    }
    return s->dec_game[i];
}

int rp_session_commit(rp_session *s, const rp_action *acts, int n,
                      char *err, size_t errlen)
{
    if (s == NULL || n != s->n_dec) {
        seterr(err, errlen, "session: commit count mismatch");
        return RP_ERR_INVALID_ARG;
    }
    for (int i = 0; i < n; i++) {
        rp_reaction *r = &s->react[i];
        if (acts[i].game != s->dec_game[i] ||
            acts[i].seat != s->dec[i].seat) {
            seterr(err, errlen, "session: commit action/game mismatch");
            return RP_ERR_INVALID_ARG;
        }
        memset(r, 0, sizeof(*r));
        r->seat = acts[i].seat;
        r->ev.type = RP_EV_NONE;
        r->ev.actor = 0xff;
        r->ev.target = 0xff;
        r->ev.pai = 0xff;
        (void)rp_action_to_event(&s->dec[i], acts[i].action,
                                 acts[i].kan_tile, &r->ev);
        r->has_meta = 0;
    }
    for (int i = 0; i < s->n_games; i++) {
        if (!s->active[i] || s->react_n[i] <= 0) {
            continue;
        }
        if (rp_game_commit(s->games[i], &s->react[s->dec_start[i]],
                           s->react_n[i], err, errlen) != RP_OK) {
            return RP_ERR_STATE;
        }
        s->react_n[i] = 0;
    }
    s->n_dec = 0;
    return RP_OK;
}

int rp_session_done(const rp_session *s)
{
    if (s == NULL || s->refill) {
        return 0;
    }
    for (int i = 0; i < s->n_games; i++) {
        if (s->active[i]) {
            return 0;
        }
    }
    return 1;
}

int rp_session_finished(const rp_session *s)
{
    return s == NULL ? 0 : s->finished;
}

int rp_session_result(const rp_session *s, int idx, int32_t scores[4])
{
    if (s == NULL || idx < 0 || idx >= s->n_results || scores == NULL) {
        return RP_ERR_INVALID_ARG;
    }
    memcpy(scores, &s->results[(size_t)idx * 4], 4 * sizeof(int32_t));
    return RP_OK;
}

void rp_session_clear_results(rp_session *s)
{
    if (s != NULL) {
        s->n_results = 0;
    }
}
