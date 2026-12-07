/* deal.c —— 由 (nonce, key, kyoku, honba) 复现 136 张牌山。
 *
 * 算法（与 libriichi/src/arena/board.rs:init_from_seed 逐字节一致）：
 *   seed = SHA3-256(LE64(nonce) || LE64(key) || [kyoku, honba])
 *   rng  = ChaCha12Rng::from_seed(seed)
 *   seq  = UNSHUFFLED 的 136 张，rand 0.9 的 shuffle
 * 布局：[0,52) 起手，[52,56) 岭上，[56,61) 宝牌指示，[61,66) 里宝，
 *       [66,136) 牌墙；后三者都从尾部弹出。
 *
 * 真正的密码学与随机数实现在 rng.c / sha3.c，这里只做参数检查与转调。
 * 校验方式：tools/check_deal 逐条对比 oracle/vectors/walls.bin（4,523 条）。
 */
#include "rp.h"
#include "rp_internal.h"
#include "rng.h"

int rp_deal_from_seed(uint64_t nonce, uint64_t key, uint8_t kyoku,
                      uint8_t honba, uint8_t wall[RP_WALL_LEN])
{
    if (wall == NULL) {
        return RP_ERR_INVALID_ARG;
    }
    /* kyoku 在 Board 里是 0..15（东1=0，北4=15）；honba 是 0..255。 */
    if (kyoku >= 16) {
        return rp__fail(NULL, RP_ERR_INVALID_ARG,
                        "kyoku out of range: %u (expected 0..15)", kyoku);
    }
    rp_wall_from_seed(nonce, key, kyoku, honba, wall);
    return RP_OK;
}
