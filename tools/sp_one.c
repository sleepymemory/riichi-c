#define _POSIX_C_SOURCE 200809L
#include "rp.h"
#include "internal.h"
#include "sp.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv)
{
    if (argc < 4) { fprintf(stderr, "usage: %s log ev seat\n", argv[0]); return 2; }
    long want_ev = atol(argv[2]);
    int seat = atoi(argv[3]);
    FILE *f = fopen(argv[1], "r");
    if (!f) { perror("open"); return 2; }
    rp_ctx *ctx = NULL;
    if (rp_init(&ctx, NULL) != RP_OK) { fprintf(stderr, "init failed\n"); return 2; }
    rp_ps *ps = NULL;
    if (rp_ps_new(ctx, (uint8_t)seat, &ps) != RP_OK) { fprintf(stderr, "%s\n", rp_last_error(ctx)); return 2; }
    char line[1 << 20];
    long ev = 0;
    while (fgets(line, sizeof(line), f)) {
        rp_cans cans;
        size_t n = strlen(line);
        while (n && (line[n-1]=='\n' || line[n-1]=='\r')) line[--n] = 0;
        if (n == 0) continue;
        int rc = rp_ps_update(ps, line, &cans);
        if (rc != RP_OK) { fprintf(stderr, "ev %ld: %s\n", ev, rp_last_error(ctx)); return 2; }
        if (ev == want_ev) break;
        ev++;
    }
    fclose(f);
    rp_sp_cand cand[RP_SP_MAX_CANDS];
    int n = 0, dair = 0;
    int rc = rp_sp_tables(ps, cand, RP_SP_MAX_CANDS, &n, &dair);
    printf("rc=%d n=%d dair=%d\n", rc, n, dair);
    for (int i = 0; i < n && i < 5; i++) {
        printf("cand %d tile=%d ev0=%.4f tenpai0=%.4f win0=%.4f nreq=%d shanten_down=%d\n",
               i, cand[i].tile, cand[i].exp_values[0], cand[i].tenpai_probs[0],
               cand[i].win_probs[0], cand[i].n_req, cand[i].shanten_down);
    }
    rp_free(ctx);
    return 0;
}
