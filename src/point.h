/* point.h —— 点数计算（libriichi/src/algo/point.rs 的等价实现）。
 *
 * Rust 版是一张穷举表；这里用等价的公式实现（两者对合法输入逐项相等）：
 *   base = min(fu * 2^(2+han), 2000)        han <= 4
 *   han 5 → 2000；6-7 → 3000；8-10 → 4000；11-12 → 6000；13+ → 8000
 *   荣和   = ceil100(base * 4)（庄家 *6）
 *   自摸   = ceil100(base)（闲家）；庄家 = ceil100(base * 2)
 */
#ifndef RP_POINT_H
#define RP_POINT_H

typedef struct {
    int ron;        /* 荣和总点数 */
    int tsumo_ko;   /* 自摸时每个闲家支付 */
    int tsumo_oya;  /* 自摸时庄家支付（自己就是庄家时为 0） */
} rp_point;

rp_point rp_point_calc(int is_oya, int fu, int han);
rp_point rp_point_yakuman(int is_oya, int count);
int rp_point_tsumo_total(rp_point p, int is_oya);

#endif /* RP_POINT_H */
