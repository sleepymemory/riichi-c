/* shanten.h —— 向听数计算（tomohxx 实现的 C++ 版移植到 Rust 再移植回来）。
 *
 * 与 libriichi/src/algo/shanten.rs 一一对应。查表数据来自
 * libriichi/src/algo/data/shanten_{suhai,jihai}.bin.gz，构建时由
 * scripts/prep_tables.py 解压成 .raw，再用 ld -b binary 嵌进静态库。
 */
#ifndef RP_SHANTEN_H
#define RP_SHANTEN_H

#include <stdint.h>

/* 表尺寸（条目数），每条 5 字节。 */
#define RP_SHANTEN_SUHAI_COUNT 1940777u
#define RP_SHANTEN_JIHAI_COUNT 78032u

/* len_div3 必须 0..4。 */
int8_t rp_shanten_calc_normal(const uint8_t tiles[34], uint8_t len_div3);
int8_t rp_shanten_calc_chitoi(const uint8_t tiles[34]);
int8_t rp_shanten_calc_kokushi(const uint8_t tiles[34]);
int8_t rp_shanten_calc_all(const uint8_t tiles[34], uint8_t len_div3);

/* 自检：表字节数是否符合预期（rp_init 时调用一次）。 */
int rp_shanten_tables_ok(void);

#endif /* RP_SHANTEN_H */
