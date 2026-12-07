/* sha3.c —— SHA3-256 的便携实现。
 *
 * 参考 FIPS 202。状态是 5×5 个 64-bit lane，按 x + 5y 索引。Keccak-f[1600]
 * 共 24 轮；轮常数与 rho 偏移都是标准表。吸收率 rate = 200 - 2*32 = 136 字节。
 *
 * 注意事项（与 Rust sha3 crate 对齐）：
 *   - 字节到 lane 是小端；输出 32 字节也是小端展开。
 *   - SHA3 的域分隔是 0x06（SHAKE 才是 0x1f），最后一位补 0x80。
 */
#include "sha3.h"

#include <string.h>

static const uint64_t RP_RC[24] = {
    0x0000000000000001ULL, 0x0000000000008082ULL, 0x800000000000808aULL,
    0x8000000080008000ULL, 0x000000000000808bULL, 0x0000000080000001ULL,
    0x8000000080008081ULL, 0x8000000000008009ULL, 0x000000000000008aULL,
    0x0000000000000088ULL, 0x0000000080008009ULL, 0x000000008000000aULL,
    0x000000008000808bULL, 0x800000000000008bULL, 0x8000000000008089ULL,
    0x8000000000008003ULL, 0x8000000000008002ULL, 0x8000000000000080ULL,
    0x000000000000800aULL, 0x800000008000000aULL, 0x8000000080008081ULL,
    0x8000000000008080ULL, 0x0000000080000001ULL, 0x8000000080008008ULL,
};

static const unsigned RP_RHO[24] = {
    1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 2, 14,
    27, 41, 56, 8, 25, 43, 62, 18, 39, 61, 20, 44,
};

static const unsigned RP_PI[24] = {
    10, 7, 11, 17, 18, 3, 5, 16, 8, 21, 24, 4,
    15, 23, 19, 13, 12, 2, 20, 14, 22, 9, 6, 1,
};

static inline uint64_t rp_rotl64(uint64_t x, unsigned n)
{
    return (x << n) | (x >> (64 - n));
}

static void rp_keccakf(uint64_t st[25])
{
    uint64_t bc[5];

    for (int round = 0; round < 24; round++) {
        /* θ：每列奇偶校验，再与相邻两列异或。 */
        for (int i = 0; i < 5; i++) {
            bc[i] = st[i] ^ st[i + 5] ^ st[i + 10] ^ st[i + 15] ^ st[i + 20];
        }
        for (int i = 0; i < 5; i++) {
            uint64_t t = bc[(i + 4) % 5] ^ rp_rotl64(bc[(i + 1) % 5], 1);
            for (int j = 0; j < 25; j += 5) {
                st[j + i] ^= t;
            }
        }

        /* ρ + π：把每个 lane 循环左移 rho 并换到新位置。 */
        uint64_t t = st[1];
        for (int i = 0; i < 24; i++) {
            unsigned j = RP_PI[i];
            uint64_t tmp = st[j];
            st[j] = rp_rotl64(t, RP_RHO[i]);
            t = tmp;
        }

        /* χ：逐行非线性混合。 */
        for (int j = 0; j < 25; j += 5) {
            uint64_t row[5];
            for (int i = 0; i < 5; i++) {
                row[i] = st[j + i];
            }
            for (int i = 0; i < 5; i++) {
                st[j + i] = row[i] ^ (~row[(i + 1) % 5] & row[(i + 2) % 5]);
            }
        }

        /* ι：第 0 个 lane 异或轮常数。 */
        st[0] ^= RP_RC[round];
    }
}

void rp_sha3_256(const void *data, size_t len, uint8_t out[RP_SHA3_256_LEN])
{
    const uint8_t *in = (const uint8_t *)data;
    const size_t rate = 136;
    uint64_t st[25];
    uint8_t block[136];
    size_t off = 0;
    size_t rem;

    memset(st, 0, sizeof(st));

    /* 整块吸收：把 136 字节按小端塞进前 17 个 lane，异或进状态。 */
    while (len - off >= rate) {
        for (size_t i = 0; i < rate / 8; i++) {
            uint64_t w = 0;
            for (size_t b = 0; b < 8; b++) {
                w |= (uint64_t)in[off + i * 8 + b] << (8 * b);
            }
            st[i] ^= w;
        }
        rp_keccakf(st);
        off += rate;
    }

    /* 末块：拷贝剩余字节，补 0x06，最后一字节或上 0x80。 */
    rem = len - off;
    memset(block, 0, sizeof(block));
    memcpy(block, in + off, rem);
    block[rem] ^= 0x06;
    block[rate - 1] ^= 0x80;

    for (size_t i = 0; i < rate / 8; i++) {
        uint64_t w = 0;
        for (size_t b = 0; b < 8; b++) {
            w |= (uint64_t)block[i * 8 + b] << (8 * b);
        }
        st[i] ^= w;
    }
    rp_keccakf(st);

    /* 挤出 32 字节。 */
    for (size_t i = 0; i < RP_SHA3_256_LEN; i++) {
        out[i] = (uint8_t)(st[i / 8] >> (8 * (i % 8)));
    }
}
