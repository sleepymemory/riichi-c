/* sha3.h —— SHA3-256（Keccak-f[1600]，rate=136，padding=0x06..0x80）。
 *
 * 只实现发牌需要的 SHA3-256；不做增量接口，因为输入永远是
 * nonce(8B) + key(8B) + kyoku(1B) + honba(1B) 共 18 字节。
 */
#ifndef RP_SHA3_H
#define RP_SHA3_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RP_SHA3_256_LEN 32

/* 一次性摘要。out 必须至少 32 字节。 */
void rp_sha3_256(const void *data, size_t len, uint8_t out[RP_SHA3_256_LEN]);

#ifdef __cplusplus
}
#endif

#endif /* RP_SHA3_H */
