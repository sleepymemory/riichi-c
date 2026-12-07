/* rng.h —— 与 Rust rand 0.9 / rand_chacha 0.9 位级一致的随机数发生器。
 *
 * 发牌必须"同 seed 同牌山"，所以不能只是"一个像样的 ChaCha"：必须复现
 *   rand_chacha::ChaCha12Rng::from_seed(seed[32])
 * 以及
 *   rand::seq::SliceRandom::shuffle 在 0.9 里的采样序列（IncreasingUniform）。
 * 前者是标准 ChaCha12（8 个 key word，64-bit 计数器，nonce 全 0，每次生成
 * 4 个 block 共 64 个 u32）；后者见 rp__shuffle。
 */
#ifndef RP_RNG_H
#define RP_RNG_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct rp_rng {
    uint32_t key[8];   /* 32 字节 seed，小端拆成 8 个 word */
    uint64_t ctr;      /* 下一个 block 的 64-bit 计数器 */
    uint32_t buf[64];  /* 一次 refill 生成 4 个 block（与 rand_chacha 相同） */
    int idx;           /* buf 中下一个可用的 word 下标 */
} rp_rng;

void rp_rng_init(rp_rng *rng, const uint8_t seed[32]);
uint32_t rp_rng_u32(rp_rng *rng);
/* 返回 [0, bound) 的均匀整数；复现 rand 0.9 的 u32 采样（Lemire + 一次补偿）。 */
uint32_t rp_rng_below(rp_rng *rng, uint32_t bound);

/* 原地打乱 seq[0..len)，与 rand 0.9 的 SliceRandom::shuffle 逐次 swap 相同。 */
void rp_shuffle_u8(uint8_t *seq, size_t len, rp_rng *rng);

/* 与 Board::init_from_seed 相同的 136 张牌山布局。 */
void rp_wall_from_seed(uint64_t nonce, uint64_t key, uint8_t kyoku,
                       uint8_t honba, uint8_t wall[136]);

#ifdef __cplusplus
}
#endif

#endif /* RP_RNG_H */
