/* sha256.h —— 测试工具用的 SHA-256，接口与 openssl 无关。 */
#ifndef MORTALC_SHA256_H
#define MORTALC_SHA256_H

#include <stddef.h>
#include <stdint.h>

/* 计算 data[0..len) 的 SHA-256，写入 out（32 字节，大端输出）。 */
void sha256(const void *data, size_t len, uint8_t out[32]);

#endif
