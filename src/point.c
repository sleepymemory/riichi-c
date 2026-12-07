/* point.c —— 点数计算，见 point.h 的公式说明。 */
#include "point.h"

static int ceil100(int v)
{
    return ((v + 99) / 100) * 100;
}

static int base_point(int fu, int han)
{
    if (han >= 13) {
        return 8000;
    }
    if (han >= 11) {
        return 6000;
    }
    if (han >= 8) {
        return 4000;
    }
    if (han >= 6) {
        return 3000;
    }
    if (han >= 5) {
        return 2000;
    }

    /* han <= 4：fu * 2^(2+han)，封顶 2000 */
    {
        int base = fu << (2 + han);

        return base > 2000 ? 2000 : base;
    }
}

rp_point rp_point_calc(int is_oya, int fu, int han)
{
    rp_point p;
    int base = base_point(fu, han);

    p.ron = ceil100(base * (is_oya ? 6 : 4));
    p.tsumo_ko = ceil100(is_oya ? base * 2 : base);
    p.tsumo_oya = is_oya ? 0 : ceil100(base * 2);
    return p;
}

rp_point rp_point_yakuman(int is_oya, int count)
{
    rp_point p;

    if (is_oya) {
        p.ron = 48000 * count;
        p.tsumo_ko = 16000 * count;
        p.tsumo_oya = 0;
    } else {
        p.ron = 32000 * count;
        p.tsumo_ko = 8000 * count;
        p.tsumo_oya = 16000 * count;
    }
    return p;
}

int rp_point_tsumo_total(rp_point p, int is_oya)
{
    return is_oya ? p.tsumo_ko * 3 : p.tsumo_ko * 2 + p.tsumo_oya;
}
