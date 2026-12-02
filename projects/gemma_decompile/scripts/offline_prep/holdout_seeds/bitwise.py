"""Bitwise manipulation holdout seed functions (12 functions)."""

from __future__ import annotations

from ..seed_catalog import SeedFunction

_BW_ROTL32_MIX_C = """\
#include <stdint.h>

uint32_t bw_rotl32_mix(uint32_t x, uint32_t r) {
    uint32_t s = r & 31U;
    uint32_t rot = (s == 0U) ? x : ((x << s) | (x >> (32U - s)));
    return rot ^ 0x9E3779B9U;
}
"""

_BW_ROTL32_MIX_H = """\
#include <stdint.h>
#include "halo_harness.h"

extern uint32_t bw_rotl32_mix(uint32_t x, uint32_t r);

static uint32_t ref_bw_rotl32_mix(uint32_t x, uint32_t r) {
    uint32_t s = r & 31U;
    uint32_t rot = (s == 0U) ? x : ((x << s) | (x >> (32U - s)));
    return rot ^ 0x9E3779B9U;
}

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    const uint32_t xs[8] = {
        0U, 1U, 0x12345678U, 0xDEADBEEFU, 0xFFFFFFFFU, 0x80000001U, 0xABCDEF01U, 0x76543210U
    };
    const uint32_t rs[8] = {0U, 1U, 4U, 7U, 13U, 32U, 33U, 31U};
    for (int i = 0; i < 8; i++) {
        HALO_CHECK(bw_rotl32_mix(xs[i], rs[i]) == ref_bw_rotl32_mix(xs[i], rs[i]));
    }
    HALO_TEST_FINISH();
}
"""

_BW_POPCOUNT64_C = """\
#include <stdint.h>

uint32_t bw_popcount64(uint64_t x) {
    uint32_t count = 0U;
    while (x != 0U) {
        x &= (x - 1U);
        count++;
    }
    return count;
}
"""

_BW_POPCOUNT64_H = """\
#include <stdint.h>
#include "halo_harness.h"

extern uint32_t bw_popcount64(uint64_t x);

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    HALO_CHECK(bw_popcount64(0ULL) == 0U);
    HALO_CHECK(bw_popcount64(1ULL) == 1U);
    HALO_CHECK(bw_popcount64(0x8000000000000000ULL) == 1U);
    HALO_CHECK(bw_popcount64(0xFFFFFFFFFFFFFFFFULL) == 64U);
    HALO_CHECK(bw_popcount64(0xAAAAAAAAAAAAAAAAULL) == 32U);
    HALO_CHECK(bw_popcount64(0x0123456789ABCDEFULL) == 32U);
    HALO_CHECK(bw_popcount64(0x0000FFFF00000001ULL) == 17U);
    HALO_CHECK(bw_popcount64(0xFF00FF00FF00FF00ULL) == 32U);
    HALO_TEST_FINISH();
}
"""

_BW_CLZ32_C = """\
#include <stdint.h>

uint32_t bw_clz32(uint32_t x) {
    if (x == 0U) {
        return 32U;
    }
    uint32_t n = 0U;
    if ((x & 0xFFFF0000U) == 0U) {
        n += 16U;
        x <<= 16;
    }
    if ((x & 0xFF000000U) == 0U) {
        n += 8U;
        x <<= 8;
    }
    if ((x & 0xF0000000U) == 0U) {
        n += 4U;
        x <<= 4;
    }
    if ((x & 0xC0000000U) == 0U) {
        n += 2U;
        x <<= 2;
    }
    if ((x & 0x80000000U) == 0U) {
        n += 1U;
    }
    return n;
}
"""

_BW_CLZ32_H = """\
#include <stdint.h>
#include "halo_harness.h"

extern uint32_t bw_clz32(uint32_t x);

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    HALO_CHECK(bw_clz32(0U) == 32U);
    HALO_CHECK(bw_clz32(1U) == 31U);
    HALO_CHECK(bw_clz32(2U) == 30U);
    HALO_CHECK(bw_clz32(0x80000000U) == 0U);
    HALO_CHECK(bw_clz32(0xFFFFFFFFU) == 0U);
    HALO_CHECK(bw_clz32(0x00010000U) == 15U);
    HALO_CHECK(bw_clz32(0x00008000U) == 16U);
    HALO_CHECK(bw_clz32(0x00F00000U) == 8U);
    HALO_TEST_FINISH();
}
"""

_BW_CTZ32_C = """\
#include <stdint.h>

uint32_t bw_ctz32(uint32_t x) {
    if (x == 0U) {
        return 32U;
    }
    uint32_t n = 0U;
    if ((x & 0x0000FFFFU) == 0U) {
        n += 16U;
        x >>= 16;
    }
    if ((x & 0x000000FFU) == 0U) {
        n += 8U;
        x >>= 8;
    }
    if ((x & 0x0000000FU) == 0U) {
        n += 4U;
        x >>= 4;
    }
    if ((x & 0x00000003U) == 0U) {
        n += 2U;
        x >>= 2;
    }
    if ((x & 0x00000001U) == 0U) {
        n += 1U;
    }
    return n;
}
"""

_BW_CTZ32_H = """\
#include <stdint.h>
#include "halo_harness.h"

extern uint32_t bw_ctz32(uint32_t x);

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    HALO_CHECK(bw_ctz32(0U) == 32U);
    HALO_CHECK(bw_ctz32(1U) == 0U);
    HALO_CHECK(bw_ctz32(0x80000000U) == 31U);
    HALO_CHECK(bw_ctz32(0x00010000U) == 16U);
    HALO_CHECK(bw_ctz32(0x00008000U) == 15U);
    HALO_CHECK(bw_ctz32(0x12340000U) == 18U);
    HALO_CHECK(bw_ctz32(0x000000F0U) == 4U);
    HALO_CHECK(bw_ctz32(0xFFFFFFFEU) == 1U);
    HALO_TEST_FINISH();
}
"""

_BW_REV_BITS32_C = """\
#include <stdint.h>

uint32_t bw_reverse_bits32(uint32_t x) {
    x = ((x >> 1) & 0x55555555U) | ((x & 0x55555555U) << 1);
    x = ((x >> 2) & 0x33333333U) | ((x & 0x33333333U) << 2);
    x = ((x >> 4) & 0x0F0F0F0FU) | ((x & 0x0F0F0F0FU) << 4);
    x = ((x >> 8) & 0x00FF00FFU) | ((x & 0x00FF00FFU) << 8);
    return (x >> 16) | (x << 16);
}
"""

_BW_REV_BITS32_H = """\
#include <stdint.h>
#include "halo_harness.h"

extern uint32_t bw_reverse_bits32(uint32_t x);

static uint32_t ref_rev(uint32_t x) {
    uint32_t r = 0U;
    for (int i = 0; i < 32; i++) {
        r = (r << 1) | (x & 1U);
        x >>= 1;
    }
    return r;
}

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    const uint32_t vals[8] = {
        0U, 1U, 0x80000000U, 0xFFFFFFFFU, 0x12345678U, 0xAAAAAAAAU, 0x0F0F00FFU, 0x80000001U
    };
    for (int i = 0; i < 8; i++) {
        HALO_CHECK(bw_reverse_bits32(vals[i]) == ref_rev(vals[i]));
    }
    HALO_TEST_FINISH();
}
"""

_BW_BSWAP64_FOLD_C = """\
#include <stdint.h>

uint32_t bw_bswap64_fold(uint64_t x) {
    uint64_t b = ((x & 0x00000000000000FFULL) << 56)
        | ((x & 0x000000000000FF00ULL) << 40)
        | ((x & 0x0000000000FF0000ULL) << 24)
        | ((x & 0x00000000FF000000ULL) << 8)
        | ((x & 0x000000FF00000000ULL) >> 8)
        | ((x & 0x0000FF0000000000ULL) >> 24)
        | ((x & 0x00FF000000000000ULL) >> 40)
        | ((x & 0xFF00000000000000ULL) >> 56);
    uint32_t lo = (uint32_t)(b & 0xFFFFFFFFULL);
    uint32_t hi = (uint32_t)(b >> 32);
    return lo ^ ((hi << 7) | (hi >> 25));
}
"""

_BW_BSWAP64_FOLD_H = """\
#include <stdint.h>
#include "halo_harness.h"

extern uint32_t bw_bswap64_fold(uint64_t x);

static uint32_t ref_fold(uint64_t x) {
    uint64_t b = 0ULL;
    for (int i = 0; i < 8; i++) {
        b = (b << 8) | ((x >> (i * 8)) & 0xFFULL);
    }
    uint32_t lo = (uint32_t)b;
    uint32_t hi = (uint32_t)(b >> 32);
    return lo ^ ((hi << 7) | (hi >> 25));
}

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    const uint64_t xs[6] = {
        0ULL,
        1ULL,
        0x0102030405060708ULL,
        0xFFFFFFFFFFFFFFFFULL,
        0xDEADBEEFCAFEBABEULL,
        0x1122334455667788ULL
    };
    for (int i = 0; i < 6; i++) {
        HALO_CHECK(bw_bswap64_fold(xs[i]) == ref_fold(xs[i]));
    }
    HALO_TEST_FINISH();
}
"""

_BW_MORTON2D_C = """\
#include <stdint.h>

static uint32_t part1by1_u16(uint16_t v) {
    uint32_t x = (uint32_t)v;
    x = (x | (x << 8)) & 0x00FF00FFU;
    x = (x | (x << 4)) & 0x0F0F0F0FU;
    x = (x | (x << 2)) & 0x33333333U;
    x = (x | (x << 1)) & 0x55555555U;
    return x;
}

uint32_t bw_morton2d_encode(uint16_t x, uint16_t y) {
    return part1by1_u16(x) | (part1by1_u16(y) << 1);
}
"""

_BW_MORTON2D_H = """\
#include <stdint.h>
#include "halo_harness.h"

extern uint32_t bw_morton2d_encode(uint16_t x, uint16_t y);

static uint32_t ref_morton(uint16_t x, uint16_t y) {
    uint32_t out = 0U;
    for (int i = 0; i < 16; i++) {
        out |= ((uint32_t)((x >> i) & 1U) << (2 * i));
        out |= ((uint32_t)((y >> i) & 1U) << (2 * i + 1));
    }
    return out;
}

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    const uint16_t xs[8] = {0U, 1U, 0U, 3U, 0xFFFFU, 0x00FFU, 0x1234U, 0x8000U};
    const uint16_t ys[8] = {0U, 0U, 1U, 5U, 0xFFFFU, 0xFF00U, 0xABCDU, 0x0001U};
    for (int i = 0; i < 8; i++) {
        HALO_CHECK(bw_morton2d_encode(xs[i], ys[i]) == ref_morton(xs[i], ys[i]));
    }
    HALO_TEST_FINISH();
}
"""

_BW_GRAY_MIX_C = """\
#include <stdint.h>

uint32_t bw_gray_roundtrip_mix(uint32_t x) {
    uint32_t g = x ^ (x >> 1);
    uint32_t dec = g;
    dec ^= dec >> 16;
    dec ^= dec >> 8;
    dec ^= dec >> 4;
    dec ^= dec >> 2;
    dec ^= dec >> 1;
    return (g ^ 0xA5A55A5AU) + dec;
}
"""

_BW_GRAY_MIX_H = """\
#include <stdint.h>
#include "halo_harness.h"

extern uint32_t bw_gray_roundtrip_mix(uint32_t x);

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    const uint32_t xs[6] = {0U, 1U, 2U, 0x12345678U, 0xFFFFFFFFU, 0x80000001U};
    for (int i = 0; i < 6; i++) {
        uint32_t x = xs[i];
        uint32_t g = x ^ (x >> 1);
        uint32_t expected = (g ^ 0xA5A55A5AU) + x;
        HALO_CHECK(bw_gray_roundtrip_mix(x) == expected);
    }
    HALO_TEST_FINISH();
}
"""

_BW_BITFIELD_INSERT_C = """\
#include <stdint.h>

uint32_t bw_bitfield_insert32(uint32_t dst, uint32_t src, uint32_t pos, uint32_t width) {
    if (pos >= 32U || width == 0U) {
        return dst;
    }
    uint32_t w = (width > 32U - pos) ? (32U - pos) : width;
    uint32_t mask = (w == 32U) ? 0xFFFFFFFFU : ((1U << w) - 1U);
    uint32_t shifted_mask = mask << pos;
    return (dst & ~shifted_mask) | ((src & mask) << pos);
}
"""

_BW_BITFIELD_INSERT_H = """\
#include <stdint.h>
#include "halo_harness.h"

extern uint32_t bw_bitfield_insert32(uint32_t dst, uint32_t src, uint32_t pos, uint32_t width);

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    HALO_CHECK(bw_bitfield_insert32(0x12345678U, 0xFFU, 32U, 4U) == 0x12345678U);
    HALO_CHECK(bw_bitfield_insert32(0x12345678U, 0xFFU, 4U, 0U) == 0x12345678U);
    HALO_CHECK(bw_bitfield_insert32(0x00000000U, 0xABCDEF12U, 0U, 32U) == 0xABCDEF12U);
    HALO_CHECK(bw_bitfield_insert32(0xFFFFFFFFU, 0x0U, 8U, 8U) == 0xFFFF00FFU);
    HALO_CHECK(bw_bitfield_insert32(0x12345678U, 0xABU, 16U, 8U) == 0x12AB5678U);
    HALO_CHECK(bw_bitfield_insert32(0x0F0F0F0FU, 0xFFFFFFFFU, 28U, 8U) == 0xFF0F0F0FU);
    HALO_CHECK(bw_bitfield_insert32(0x80000000U, 0x1U, 31U, 1U) == 0x80000000U);
    HALO_CHECK(bw_bitfield_insert32(0x00000000U, 0x5U, 1U, 3U) == 0x0000000AU);
    HALO_TEST_FINISH();
}
"""

_BW_NEXT_POW2_C = """\
#include <stdint.h>

uint32_t bw_next_pow2_u32(uint32_t x) {
    if (x <= 1U) {
        return 1U;
    }
    if (x > 0x80000000U) {
        return 0U;
    }
    uint32_t v = x - 1U;
    v |= v >> 1;
    v |= v >> 2;
    v |= v >> 4;
    v |= v >> 8;
    v |= v >> 16;
    return v + 1U;
}
"""

_BW_NEXT_POW2_H = """\
#include <stdint.h>
#include "halo_harness.h"

extern uint32_t bw_next_pow2_u32(uint32_t x);

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    HALO_CHECK(bw_next_pow2_u32(0U) == 1U);
    HALO_CHECK(bw_next_pow2_u32(1U) == 1U);
    HALO_CHECK(bw_next_pow2_u32(2U) == 2U);
    HALO_CHECK(bw_next_pow2_u32(3U) == 4U);
    HALO_CHECK(bw_next_pow2_u32(1024U) == 1024U);
    HALO_CHECK(bw_next_pow2_u32(1025U) == 2048U);
    HALO_CHECK(bw_next_pow2_u32(0x80000000U) == 0x80000000U);
    HALO_CHECK(bw_next_pow2_u32(0x80000001U) == 0U);
    HALO_TEST_FINISH();
}
"""

_BW_HAMMING64_C = """\
#include <stdint.h>

uint32_t bw_hamming_dist64(uint64_t a, uint64_t b) {
    uint64_t diff = a ^ b;
    uint32_t count = 0U;
    while (diff != 0U) {
        diff &= (diff - 1U);
        count++;
    }
    return count;
}
"""

_BW_HAMMING64_H = """\
#include <stdint.h>
#include "halo_harness.h"

extern uint32_t bw_hamming_dist64(uint64_t a, uint64_t b);

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    HALO_CHECK(bw_hamming_dist64(0ULL, 0ULL) == 0U);
    HALO_CHECK(bw_hamming_dist64(0xFFFFFFFFFFFFFFFFULL, 0ULL) == 64U);
    HALO_CHECK(bw_hamming_dist64(0x123456789ABCDEF0ULL, 0x123456789ABCDEF0ULL) == 0U);
    HALO_CHECK(bw_hamming_dist64(0xAAAAAAAAAAAAAAAAULL, 0x5555555555555555ULL) == 64U);
    HALO_CHECK(bw_hamming_dist64(0x0F0F0F0F0F0F0F0FULL, 0x0000000000000000ULL) == 32U);
    HALO_CHECK(bw_hamming_dist64(0x8000000000000001ULL, 0x0000000000000001ULL) == 1U);
    HALO_TEST_FINISH();
}
"""

_BW_ZIGZAG_C = """\
#include <stdint.h>

uint32_t bw_zigzag_encode_decode(int32_t v, uint32_t tweak) {
    uint32_t sign_mask = (v < 0) ? 0xFFFFFFFFU : 0U;
    uint32_t uv = (uint32_t)v;
    uint32_t enc = (uv << 1) ^ sign_mask;
    uint32_t mod = enc ^ tweak;
    uint32_t dec_u = (mod >> 1) ^ (0U - (mod & 1U));
    return enc ^ dec_u;
}
"""

_BW_ZIGZAG_H = """\
#include <limits.h>
#include <stdint.h>
#include "halo_harness.h"

extern uint32_t bw_zigzag_encode_decode(int32_t v, uint32_t tweak);

static uint32_t ref_zigzag(int32_t v, uint32_t tweak) {
    uint32_t enc = ((uint32_t)v << 1) ^ ((v < 0) ? 0xFFFFFFFFU : 0U);
    uint32_t mod = enc ^ tweak;
    uint32_t dec_u = (mod >> 1) ^ (0U - (mod & 1U));
    return enc ^ dec_u;
}

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    const int32_t vs[8] = {0, -1, 1, -2, 2, INT32_MAX, INT32_MIN, -123456};
    const uint32_t tws[8] = {0U, 0U, 1U, 3U, 0x5AU, 0x12345678U, 0U, 0xFFFFFFFFU};
    for (int i = 0; i < 8; i++) {
        HALO_CHECK(bw_zigzag_encode_decode(vs[i], tws[i]) == ref_zigzag(vs[i], tws[i]));
    }
    HALO_TEST_FINISH();
}
"""

BITWISE_SEEDS: tuple[SeedFunction, ...] = (
    SeedFunction(
        func_id="bw_rotl32_mix",
        symbol_name="bw_rotl32_mix",
        category="bitwise",
        signature="uint32_t bw_rotl32_mix(uint32_t x, uint32_t r)",
        reference_c=_BW_ROTL32_MIX_C,
        test_harness=_BW_ROTL32_MIX_H,
        expected_tests=8,
    ),
    SeedFunction(
        func_id="bw_popcount64",
        symbol_name="bw_popcount64",
        category="bitwise",
        signature="uint32_t bw_popcount64(uint64_t x)",
        reference_c=_BW_POPCOUNT64_C,
        test_harness=_BW_POPCOUNT64_H,
        expected_tests=8,
    ),
    SeedFunction(
        func_id="bw_clz32",
        symbol_name="bw_clz32",
        category="bitwise",
        signature="uint32_t bw_clz32(uint32_t x)",
        reference_c=_BW_CLZ32_C,
        test_harness=_BW_CLZ32_H,
        expected_tests=8,
    ),
    SeedFunction(
        func_id="bw_ctz32",
        symbol_name="bw_ctz32",
        category="bitwise",
        signature="uint32_t bw_ctz32(uint32_t x)",
        reference_c=_BW_CTZ32_C,
        test_harness=_BW_CTZ32_H,
        expected_tests=8,
    ),
    SeedFunction(
        func_id="bw_reverse_bits32",
        symbol_name="bw_reverse_bits32",
        category="bitwise",
        signature="uint32_t bw_reverse_bits32(uint32_t x)",
        reference_c=_BW_REV_BITS32_C,
        test_harness=_BW_REV_BITS32_H,
        expected_tests=8,
    ),
    SeedFunction(
        func_id="bw_bswap64_fold",
        symbol_name="bw_bswap64_fold",
        category="bitwise",
        signature="uint32_t bw_bswap64_fold(uint64_t x)",
        reference_c=_BW_BSWAP64_FOLD_C,
        test_harness=_BW_BSWAP64_FOLD_H,
        expected_tests=6,
    ),
    SeedFunction(
        func_id="bw_morton2d_encode",
        symbol_name="bw_morton2d_encode",
        category="bitwise",
        signature="uint32_t bw_morton2d_encode(uint16_t x, uint16_t y)",
        reference_c=_BW_MORTON2D_C,
        test_harness=_BW_MORTON2D_H,
        expected_tests=8,
    ),
    SeedFunction(
        func_id="bw_gray_roundtrip_mix",
        symbol_name="bw_gray_roundtrip_mix",
        category="bitwise",
        signature="uint32_t bw_gray_roundtrip_mix(uint32_t x)",
        reference_c=_BW_GRAY_MIX_C,
        test_harness=_BW_GRAY_MIX_H,
        expected_tests=6,
    ),
    SeedFunction(
        func_id="bw_bitfield_insert32",
        symbol_name="bw_bitfield_insert32",
        category="bitwise",
        signature=(
            "uint32_t bw_bitfield_insert32(uint32_t dst, uint32_t src, "
            "uint32_t pos, uint32_t width)"
        ),
        reference_c=_BW_BITFIELD_INSERT_C,
        test_harness=_BW_BITFIELD_INSERT_H,
        expected_tests=8,
    ),
    SeedFunction(
        func_id="bw_next_pow2_u32",
        symbol_name="bw_next_pow2_u32",
        category="bitwise",
        signature="uint32_t bw_next_pow2_u32(uint32_t x)",
        reference_c=_BW_NEXT_POW2_C,
        test_harness=_BW_NEXT_POW2_H,
        expected_tests=8,
    ),
    SeedFunction(
        func_id="bw_hamming_dist64",
        symbol_name="bw_hamming_dist64",
        category="bitwise",
        signature="uint32_t bw_hamming_dist64(uint64_t a, uint64_t b)",
        reference_c=_BW_HAMMING64_C,
        test_harness=_BW_HAMMING64_H,
        expected_tests=6,
    ),
    SeedFunction(
        func_id="bw_zigzag_encode_decode",
        symbol_name="bw_zigzag_encode_decode",
        category="bitwise",
        signature="uint32_t bw_zigzag_encode_decode(int32_t v, uint32_t tweak)",
        reference_c=_BW_ZIGZAG_C,
        test_harness=_BW_ZIGZAG_H,
        expected_tests=8,
    ),
)
