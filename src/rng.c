/* rng.c —— ChaCha12 + rand 0.9 的 shuffle。
 *
 * 为什么这么长：Mortal 的发牌不是"随便洗一下"，而是
 *   seed = SHA3-256(nonce_le64 || key_le64 || kyoku || honba)
 *   rng  = ChaCha12Rng::from_seed(seed)
 *   seq  = UNSHUFFLED; seq.shuffle(&mut rng)
 * 只要 rng 或 shuffle 差一步，136 张牌就全变。这里逐行对照：
 *   rand_chacha-0.9.0/src/guts.rs   （状态布局 / refill4 / 计数器步进）
 *   rand-0.9.1/src/seq/slice.rs     （partial_shuffle → IncreasingUniform）
 *   rand-0.9.1/src/seq/increasing_uniform.rs
 *   rand-0.9.1/src/distr/uniform_int.rs（sample_single_inclusive）
 */
#include "rng.h"
#include "sha3.h"

#include <string.h>

static inline uint32_t rp_rotl32(uint32_t x, unsigned n)
{
    return (x << n) | (x >> (32 - n));
}

/* 生成一个 ChaCha12 block。状态布局（与 rand_chacha 完全一致）：
 *   [0..4]   常量 "expand 32-byte k"
 *   [4..12]  32 字节 key
 *   [12..14] 64-bit block 计数器（小端两 word）
 *   [14..16] 64-bit nonce（这里恒为 0）
 */
static void rp_chacha12_block(const uint32_t key[8], uint64_t ctr, uint32_t out[16])
{
    static const uint32_t sigma[4] = {
        0x61707865u, 0x3320646eu, 0x79622d32u, 0x6b206574u,
    };
    uint32_t st[16];
    uint32_t x[16];

    st[0] = sigma[0];
    st[1] = sigma[1];
    st[2] = sigma[2];
    st[3] = sigma[3];
    for (int i = 0; i < 8; i++) {
        st[4 + i] = key[i];
    }
    st[12] = (uint32_t)(ctr & 0xffffffffu);
    st[13] = (uint32_t)(ctr >> 32);
    st[14] = 0;
    st[15] = 0;

    memcpy(x, st, sizeof(x));

/* ChaCha 的 quarter round。 */
#define RP_QR(a, b, c, d)                        \
    do {                                         \
        x[a] += x[b]; x[d] ^= x[a]; x[d] = rp_rotl32(x[d], 16); \
        x[c] += x[d]; x[b] ^= x[c]; x[b] = rp_rotl32(x[b], 12); \
        x[a] += x[b]; x[d] ^= x[a]; x[d] = rp_rotl32(x[d], 8);  \
        x[c] += x[d]; x[b] ^= x[c]; x[b] = rp_rotl32(x[b], 7);  \
    } while (0)

    /* 12 轮 = 6 个 double round（列 + 对角线）。 */
    for (int i = 0; i < 6; i++) {
        RP_QR(0, 4, 8, 12);
        RP_QR(1, 5, 9, 13);
        RP_QR(2, 6, 10, 14);
        RP_QR(3, 7, 11, 15);
        RP_QR(0, 5, 10, 15);
        RP_QR(1, 6, 11, 12);
        RP_QR(2, 7, 8, 13);
        RP_QR(3, 4, 9, 14);
    }
#undef RP_QR

    for (int i = 0; i < 16; i++) {
        out[i] = x[i] + st[i];
    }
}

void rp_rng_init(rp_rng *rng, const uint8_t seed[32])
{
    for (int i = 0; i < 8; i++) {
        rng->key[i] = (uint32_t)seed[i * 4]
                    | ((uint32_t)seed[i * 4 + 1] << 8)
                    | ((uint32_t)seed[i * 4 + 2] << 16)
                    | ((uint32_t)seed[i * 4 + 3] << 24);
    }
    rng->ctr = 0;
    rng->idx = 64; /* 下一次取数触发 refill */
}

/* 一次生成 4 个 block（rand_chacha 的 BUF_BLOCKS = 4，顺序 c, c+1, c+2, c+3）。 */
static void rp_rng_refill(rp_rng *rng)
{
    for (uint32_t b = 0; b < 4; b++) {
        rp_chacha12_block(rng->key, rng->ctr + b, rng->buf + b * 16);
    }
    rng->ctr += 4;
    rng->idx = 0;
}

uint32_t rp_rng_u32(rp_rng *rng)
{
    if (rng->idx >= 64) {
        rp_rng_refill(rng);
    }
    return rng->buf[rng->idx++];
}

/* rand 0.9 的 u32 均匀采样（默认的 "sensible integer" 方法）：
 *   (result, lo) = wmul(x, range)        // 64-bit 乘积的高/低 32 位
 *   若 lo > (-range)：再抽一次，按进位补 1（只补一次，仍有极小偏差，
 *   但这就是 rand 0.9 的默认行为，必须照抄）。
 */
uint32_t rp_rng_below(rp_rng *rng, uint32_t bound)
{
    uint64_t p;
    uint32_t res;
    uint32_t lo;
    uint32_t neg = (uint32_t)(0u - bound);

    p = (uint64_t)rp_rng_u32(rng) * (uint64_t)bound;
    res = (uint32_t)(p >> 32);
    lo = (uint32_t)p;
    if (lo > neg) {
        uint64_t p2 = (uint64_t)rp_rng_u32(rng) * (uint64_t)bound;
        uint32_t nh = (uint32_t)(p2 >> 32);
        if ((uint32_t)(lo + nh) < lo) { /* 32-bit 进位 */
            res += 1;
        }
    }
    return res;
}

/* calculate_bound_u32(m)：找最大的 product = m*(m+1)*…*(m+count-1) 不溢出 u32。 */
static uint32_t rp_calc_bound(uint32_t m, uint8_t *count_out)
{
    uint32_t product = m;
    uint32_t current = m + 1;

    for (;;) {
        uint64_t p = (uint64_t)product * (uint64_t)current;
        if (p <= 0xffffffffu) {
            product = (uint32_t)p;
            current += 1;
        } else {
            *count_out = (uint8_t)(current - m);
            return product;
        }
    }
}

/* rand 0.9 的 IncreasingUniform。n 从初值开始，每次 next_index() 返回
 * [0, n] 的一个数并把 n 加一。用"一次抽样摊到多个下标"的办法省随机数：
 * chunk 是 [0, next_n*…*(next_n+rem)) 的随机数，每次取模、整除各用掉一位。
 */
typedef struct rp_inc_uniform {
    rp_rng *rng;
    uint32_t n;
    uint32_t chunk;
    uint8_t remaining;
} rp_inc_uniform;

static void rp_inc_init(rp_inc_uniform *iu, rp_rng *rng, uint32_t n)
{
    iu->rng = rng;
    iu->n = n;
    iu->chunk = 0;
    /* n == 0 时第一个下标必然是 0，rand 用 remaining=1 跳过第一次抽样。 */
    iu->remaining = (n == 0) ? 1 : 0;
}

static size_t rp_inc_next(rp_inc_uniform *iu)
{
    uint32_t next_n = iu->n + 1;

    if (iu->remaining > 0) {
        iu->remaining = (uint8_t)(iu->remaining - 1);
    } else {
        uint8_t count = 0;
        uint32_t bound = rp_calc_bound(next_n, &count);
        iu->chunk = rp_rng_below(iu->rng, bound);
        iu->remaining = (uint8_t)(count - 1);
    }

    if (iu->remaining == 0) {
        /* chunk 正好落在 [0, next_n)，直接当结果。 */
        size_t r = iu->chunk;
        iu->chunk = 0;
        iu->n = next_n;
        return r;
    }

    size_t r = iu->chunk % next_n;
    iu->chunk /= next_n;
    iu->n = next_n;
    return r;
}

void rp_shuffle_u8(uint8_t *seq, size_t len, rp_rng *rng)
{
    rp_inc_uniform iu;

    if (len <= 1) {
        return;
    }
    /* shuffle 对整个数组：m = 0，从 i = 0 开始逐个把 i 与 [0,i] 的随机位置交换。 */
    rp_inc_init(&iu, rng, 0);
    for (size_t i = 0; i < len; i++) {
        size_t j = rp_inc_next(&iu);
        uint8_t t = seq[i];
        seq[i] = seq[j];
        seq[j] = t;
    }
}

/* Board::UNSHUFFLED：每种牌 4 张，赤五排在每种花色的五之前。
 * 编号与 tile.rs 一致：0-33 普通牌（m/p/s 各 9，再字牌 1z..7z），
 * 34/35/36 = 赤 5m/5p/5s。注意赤五的位置：先赤后普通。 */
static void rp_unshuffled(uint8_t seq[136])
{
    size_t idx = 0;

    for (uint32_t suit = 0; suit < 3; suit++) {
        for (uint32_t n = 1; n <= 9; n++) {
            uint8_t t = (uint8_t)(suit * 9 + (n - 1));
            if (n == 5) {
                seq[idx++] = (uint8_t)(34 + suit); /* 赤五 */
                seq[idx++] = t;
                seq[idx++] = t;
                seq[idx++] = t;
            } else {
                seq[idx++] = t;
                seq[idx++] = t;
                seq[idx++] = t;
                seq[idx++] = t;
            }
        }
    }
    for (uint32_t t = 27; t < 34; t++) {
        for (int i = 0; i < 4; i++) {
            seq[idx++] = (uint8_t)t;
        }
    }
}

void rp_wall_from_seed(uint64_t nonce, uint64_t key, uint8_t kyoku,
                       uint8_t honba, uint8_t wall[136])
{
    uint8_t input[18];
    uint8_t seed[32];
    uint8_t seq[136];
    rp_rng rng;

    /* nonce / key 都是小端；kyoku、honba 各 1 字节，顺序固定。 */
    for (int i = 0; i < 8; i++) {
        input[i] = (uint8_t)(nonce >> (8 * i));
        input[8 + i] = (uint8_t)(key >> (8 * i));
    }
    input[16] = kyoku;
    input[17] = honba;

    rp_sha3_256(input, sizeof(input), seed);
    rp_rng_init(&rng, seed);

    rp_unshuffled(seq);
    rp_shuffle_u8(seq, 136, &rng);

    /* 布局与 Board::init_from_seed 相同：起手 52、岭上 4、宝牌 5、里宝 5、牌墙 70。 */
    memcpy(wall, seq, 136);
}
