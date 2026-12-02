"""Hard holdout seeds: -O3 SSE2 auto-vectorized array/reduction kernels (6 functions)."""

from __future__ import annotations

from ..seed_catalog import SeedFunction

# 1. hv_u32_affine_mix_map
_HV_U32_AFFINE_C = """\
#include <stddef.h>
#include <stdint.h>

void hv_u32_affine_mix_map(
    const uint32_t * restrict src,
    uint32_t * restrict dst,
    size_t n,
    uint32_t scale,
    uint32_t bias
) {
    if (src == NULL || dst == NULL || n == 0U) {
        return;
    }
    for (size_t i = 0U; i < n; i++) {
        uint32_t v = src[i];
        dst[i] = (v * scale + bias) ^ (v >> 16U);
    }
}
"""

_HV_U32_AFFINE_H = """\
#include <stddef.h>
#include <stdint.h>
#include "halo_harness.h"

extern void hv_u32_affine_mix_map(
    const uint32_t *src,
    uint32_t *dst,
    size_t n,
    uint32_t scale,
    uint32_t bias
);

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    uint32_t src[23];
    uint32_t got[23];
    for (size_t i = 0U; i < 23U; i++) {
        src[i] = (uint32_t)(i * UINT32_C(0x01010103) + 7U);
        got[i] = 0U;
    }
    hv_u32_affine_mix_map(src, got, 23U, UINT32_C(2654435761), UINT32_C(0x13579BDF));
    int ok = 1;
    for (size_t i = 0U; i < 23U; i++) {
        uint32_t exp = (src[i] * UINT32_C(2654435761) + UINT32_C(0x13579BDF)) ^
                       (src[i] >> 16U);
        if (got[i] != exp) {
            ok = 0;
        }
    }
    HALO_CHECK(ok == 1);
    uint32_t tail_src[3] = {0U, UINT32_MAX, 0x12345678U};
    uint32_t tail_got[3] = {0U, 0U, 0U};
    hv_u32_affine_mix_map(tail_src, tail_got, 3U, 17U, 5U);
    HALO_CHECK(
        tail_got[0] == 5U &&
        tail_got[1] == ((UINT32_MAX * 17U + 5U) ^ (UINT32_MAX >> 16U)) &&
        tail_got[2] == ((0x12345678U * 17U + 5U) ^ 0x1234U)
    );
    hv_u32_affine_mix_map(src, got, 1U, 1U, 0U);
    HALO_CHECK(got[0] == (src[0] ^ (src[0] >> 16U)));
    uint32_t untouched[2] = {42U, 99U};
    hv_u32_affine_mix_map(src, untouched, 0U, 3U, 1U);
    HALO_CHECK(untouched[0] == 42U && untouched[1] == 99U);
    hv_u32_affine_mix_map(NULL, untouched, 2U, 3U, 1U);
    HALO_CHECK(untouched[0] == 42U);
    hv_u32_affine_mix_map(src, NULL, 2U, 3U, 1U);
    HALO_CHECK(1);
    HALO_TEST_FINISH();
}
"""

# 2. hv_u8_xor_threshold_map
_HV_U8_XOR_C = """\
#include <stddef.h>
#include <stdint.h>

uint32_t hv_u8_xor_threshold_map(
    const uint8_t * restrict src,
    uint8_t * restrict dst,
    size_t n,
    uint8_t mask,
    uint8_t bias,
    uint8_t thresh
) {
    if (src == NULL || dst == NULL || n == 0U) {
        return 0U;
    }
    uint32_t count = 0U;
    for (size_t i = 0U; i < n; i++) {
        uint8_t v = (uint8_t)((src[i] ^ mask) + bias);
        dst[i] = v;
        if (v >= thresh) {
            count += 1U;
        }
    }
    return count;
}
"""

_HV_U8_XOR_H = """\
#include <stddef.h>
#include <stdint.h>
#include "halo_harness.h"

extern uint32_t hv_u8_xor_threshold_map(
    const uint8_t *src,
    uint8_t *dst,
    size_t n,
    uint8_t mask,
    uint8_t bias,
    uint8_t thresh
);

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    uint8_t src[49], dst[49];
    uint32_t exp_cnt = 0U;
    for (size_t i = 0U; i < 49U; i++) {
        src[i] = (uint8_t)((i * 37U + 11U) & 0xFFU);
    }
    uint32_t got_cnt = hv_u8_xor_threshold_map(src, dst, 49U, 0x5AU, 19U, 140U);
    int eq = 1;
    for (size_t i = 0U; i < 49U; i++) {
        uint8_t ev = (uint8_t)((src[i] ^ 0x5AU) + 19U);
        if (dst[i] != ev) {
            eq = 0;
        }
        if (ev >= 140U) {
            exp_cnt++;
        }
    }
    HALO_CHECK(got_cnt == exp_cnt && eq == 1);
    HALO_CHECK(hv_u8_xor_threshold_map(src, dst, 5U, 0xFFU, 0U, 0U) == 5U);
    HALO_CHECK(hv_u8_xor_threshold_map(src, dst, 16U, 0x00U, 0U, 255U) <= 16U);
    HALO_CHECK(hv_u8_xor_threshold_map(src, dst, 0U, 1U, 1U, 1U) == 0U);
    HALO_CHECK(hv_u8_xor_threshold_map(NULL, dst, 10U, 1U, 1U, 1U) == 0U);
    HALO_CHECK(hv_u8_xor_threshold_map(src, NULL, 10U, 1U, 1U, 1U) == 0U);
    HALO_TEST_FINISH();
}
"""

# 3. hv_i16_clamp_sum
_HV_I16_CLAMP_C = """\
#include <stddef.h>
#include <stdint.h>

int32_t hv_i16_clamp_sum(const int16_t *arr, size_t n, int16_t lo, int16_t hi) {
    if (arr == NULL || n == 0U) {
        return 0;
    }
    if (lo > hi) {
        int16_t tmp = lo;
        lo = hi;
        hi = tmp;
    }
    int32_t sum = 0;
    for (size_t i = 0U; i < n; i++) {
        int16_t v = arr[i];
        if (v < lo) {
            v = lo;
        }
        if (v > hi) {
            v = hi;
        }
        sum += (int32_t)v;
    }
    return sum;
}
"""

_HV_I16_CLAMP_H = """\
#include <stddef.h>
#include <stdint.h>
#include "halo_harness.h"

extern int32_t hv_i16_clamp_sum(const int16_t *arr, size_t n, int16_t lo, int16_t hi);

static int32_t ref_clamp_sum(const int16_t *arr, size_t n, int16_t lo, int16_t hi) {
    if (arr == NULL || n == 0U) {
        return 0;
    }
    if (lo > hi) {
        int16_t tmp = lo;
        lo = hi;
        hi = tmp;
    }
    int32_t sum = 0;
    for (size_t i = 0U; i < n; i++) {
        int16_t v = arr[i];
        if (v < lo) {
            v = lo;
        }
        if (v > hi) {
            v = hi;
        }
        sum += (int32_t)v;
    }
    return sum;
}

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    int16_t arr[29];
    for (size_t i = 0U; i < 29U; i++) {
        arr[i] = (int16_t)(((int32_t)i - 14) * 300);
    }
    arr[0] = INT16_MIN;
    arr[28] = INT16_MAX;
    HALO_CHECK(hv_i16_clamp_sum(arr, 29U, -1000, 1200) == ref_clamp_sum(arr, 29U, -1000, 1200));
    HALO_CHECK(hv_i16_clamp_sum(arr, 29U, 1200, -1000) == ref_clamp_sum(arr, 29U, -1000, 1200));
    HALO_CHECK(hv_i16_clamp_sum(arr, 7U, -50, -10) == ref_clamp_sum(arr, 7U, -50, -10));
    HALO_CHECK(hv_i16_clamp_sum(arr, 1U, -5, 5) == -5);
    HALO_CHECK(hv_i16_clamp_sum(arr, 0U, -10, 10) == 0);
    HALO_CHECK(hv_i16_clamp_sum(NULL, 10U, -10, 10) == 0);
    HALO_TEST_FINISH();
}
"""

# 4. hv_u16_masked_blend_count
_HV_U16_BLEND_C = """\
#include <stddef.h>
#include <stdint.h>

uint32_t hv_u16_masked_blend_count(
    const uint16_t * restrict a,
    const uint16_t * restrict b,
    uint16_t * restrict out,
    size_t n,
    uint16_t pivot
) {
    if (a == NULL || b == NULL || out == NULL || n == 0U) {
        return 0U;
    }
    uint32_t picked_high = 0U;
    for (size_t i = 0U; i < n; i++) {
        uint16_t av = a[i];
        uint16_t bv = b[i];
        if (av >= pivot) {
            out[i] = (uint16_t)(av ^ bv);
            picked_high += 1U;
        } else {
            out[i] = (uint16_t)(av + bv);
        }
    }
    return picked_high;
}
"""

_HV_U16_BLEND_H = """\
#include <stddef.h>
#include <stdint.h>
#include "halo_harness.h"

extern uint32_t hv_u16_masked_blend_count(
    const uint16_t *a,
    const uint16_t *b,
    uint16_t *out,
    size_t n,
    uint16_t pivot
);

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    uint16_t a[31], b[31], got[31];
    uint32_t exp_cnt = 0U;
    for (size_t i = 0U; i < 31U; i++) {
        a[i] = (uint16_t)((i * 1973U + 5U) & 0xFFFFU);
        b[i] = (uint16_t)((i * 791U + 13U) & 0xFFFFU);
    }
    uint32_t got_cnt = hv_u16_masked_blend_count(a, b, got, 31U, 30000U);
    int eq = 1;
    for (size_t i = 0U; i < 31U; i++) {
        uint16_t exp = (a[i] >= 30000U) ? (uint16_t)(a[i] ^ b[i]) : (uint16_t)(a[i] + b[i]);
        if (a[i] >= 30000U) {
            exp_cnt++;
        }
        if (got[i] != exp) {
            eq = 0;
        }
    }
    HALO_CHECK(got_cnt == exp_cnt && eq == 1);
    HALO_CHECK(hv_u16_masked_blend_count(a, b, got, 9U, 0U) == 9U);
    HALO_CHECK(hv_u16_masked_blend_count(a, b, got, 1U, UINT16_MAX) <= 1U);
    HALO_CHECK(hv_u16_masked_blend_count(a, b, got, 0U, 100U) == 0U);
    HALO_CHECK(hv_u16_masked_blend_count(NULL, b, got, 10U, 100U) == 0U);
    HALO_CHECK(hv_u16_masked_blend_count(a, b, NULL, 10U, 100U) == 0U);
    HALO_TEST_FINISH();
}
"""

# 5. hv_i16_saturate_abs_diff
_HV_I16_ABSDIFF_C = """\
#include <stddef.h>
#include <stdint.h>

uint32_t hv_i16_saturate_abs_diff(
    const int16_t * restrict a,
    const int16_t * restrict b,
    uint16_t * restrict out,
    size_t n,
    uint16_t cap
) {
    if (a == NULL || b == NULL || out == NULL || n == 0U) {
        return 0U;
    }
    uint32_t total = 0U;
    for (size_t i = 0U; i < n; i++) {
        int32_t d = (int32_t)a[i] - (int32_t)b[i];
        uint32_t ad = (d < 0) ? (uint32_t)(-d) : (uint32_t)d;
        uint16_t clamped = (ad > (uint32_t)cap) ? cap : (uint16_t)ad;
        out[i] = clamped;
        total += (uint32_t)clamped;
    }
    return total;
}
"""

_HV_I16_ABSDIFF_H = """\
#include <stddef.h>
#include <stdint.h>
#include "halo_harness.h"

extern uint32_t hv_i16_saturate_abs_diff(
    const int16_t *a,
    const int16_t *b,
    uint16_t *out,
    size_t n,
    uint16_t cap
);

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    int16_t a[25], b[25];
    uint16_t got[25];
    for (size_t i = 0U; i < 25U; i++) {
        a[i] = (int16_t)(((int32_t)i - 12) * 1500);
        b[i] = (int16_t)((12 - (int32_t)i) * 900);
    }
    a[0] = INT16_MIN;
    b[0] = INT16_MAX;
    uint32_t got_tot = hv_i16_saturate_abs_diff(a, b, got, 25U, 10000U);
    uint32_t exp_tot = 0U;
    int eq = 1;
    for (size_t i = 0U; i < 25U; i++) {
        int32_t d = (int32_t)a[i] - (int32_t)b[i];
        uint32_t ad = (d < 0) ? (uint32_t)(-d) : (uint32_t)d;
        uint16_t ec = (ad > 10000U) ? 10000U : (uint16_t)ad;
        if (got[i] != ec) {
            eq = 0;
        }
        exp_tot += (uint32_t)ec;
    }
    HALO_CHECK(got_tot == exp_tot && eq == 1);
    HALO_CHECK(got[0] == 10000U);
    HALO_CHECK(hv_i16_saturate_abs_diff(a, b, got, 1U, 65535U) == 65535U);
    HALO_CHECK(hv_i16_saturate_abs_diff(a, b, got, 5U, 0U) == 0U);
    HALO_CHECK(hv_i16_saturate_abs_diff(a, b, got, 0U, 100U) == 0U);
    HALO_CHECK(hv_i16_saturate_abs_diff(a, NULL, got, 10U, 100U) == 0U);
    HALO_TEST_FINISH();
}
"""

# 6. hv_u32_dot_pop_fold
_HV_U32_FOLD_C = """\
#include <stddef.h>
#include <stdint.h>

uint64_t hv_u32_dot_pop_fold(
    const uint32_t * restrict a,
    const uint32_t * restrict b,
    size_t n,
    uint32_t mask
) {
    if (a == NULL || b == NULL || n == 0U) {
        return 0U;
    }
    uint64_t acc = 0U;
    for (size_t i = 0U; i < n; i++) {
        uint32_t x = a[i];
        uint32_t y = b[i];
        uint32_t t1 = (x & mask) ^ y;
        uint32_t t2 = x + y;
        acc += (uint64_t)t1 + (uint64_t)t2;
    }
    return acc;
}
"""

_HV_U32_FOLD_H = """\
#include <stddef.h>
#include <stdint.h>
#include "halo_harness.h"

extern uint64_t hv_u32_dot_pop_fold(
    const uint32_t *a,
    const uint32_t *b,
    size_t n,
    uint32_t mask
);

static uint64_t ref_fold(const uint32_t *a, const uint32_t *b, size_t n, uint32_t mask) {
    if (a == NULL || b == NULL || n == 0U) {
        return 0U;
    }
    uint64_t acc = 0U;
    for (size_t i = 0U; i < n; i++) {
        acc += (uint64_t)((a[i] & mask) ^ b[i]) + (uint64_t)(a[i] + b[i]);
    }
    return acc;
}

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    uint32_t a[19], b[19];
    for (size_t i = 0U; i < 19U; i++) {
        a[i] = UINT32_C(0xF0000001) + (uint32_t)(i * 1234567U);
        b[i] = UINT32_C(0x10203040) ^ (uint32_t)(i * 7654321U);
    }
    HALO_CHECK(
        hv_u32_dot_pop_fold(a, b, 19U, UINT32_C(0x0F0F0F0F)) ==
        ref_fold(a, b, 19U, UINT32_C(0x0F0F0F0F))
    );
    HALO_CHECK(
        hv_u32_dot_pop_fold(a, b, 7U, UINT32_MAX) == ref_fold(a, b, 7U, UINT32_MAX)
    );
    HALO_CHECK(hv_u32_dot_pop_fold(a, b, 3U, 0U) == ref_fold(a, b, 3U, 0U));
    HALO_CHECK(hv_u32_dot_pop_fold(a, b, 1U, 0xFFU) == ref_fold(a, b, 1U, 0xFFU));
    HALO_CHECK(hv_u32_dot_pop_fold(a, b, 0U, 0xFFU) == 0U);
    HALO_CHECK(hv_u32_dot_pop_fold(NULL, b, 5U, 0xFFU) == 0U);
    HALO_TEST_FINISH();
}
"""

HARD_SIMD_SEEDS: tuple[SeedFunction, ...] = (
    SeedFunction(
        func_id="hv_u32_affine_mix_map",
        symbol_name="hv_u32_affine_mix_map",
        category="hard_simd_vectorized",
        signature=(
            "void hv_u32_affine_mix_map(const uint32_t * restrict src, "
            "uint32_t * restrict dst, size_t n, uint32_t scale, uint32_t bias)"
        ),
        reference_c=_HV_U32_AFFINE_C,
        test_harness=_HV_U32_AFFINE_H,
        expected_tests=6,
    ),
    SeedFunction(
        func_id="hv_u8_xor_threshold_map",
        symbol_name="hv_u8_xor_threshold_map",
        category="hard_simd_vectorized",
        signature=(
            "uint32_t hv_u8_xor_threshold_map(const uint8_t * restrict src, "
            "uint8_t * restrict dst, size_t n, uint8_t mask, uint8_t bias, uint8_t thresh)"
        ),
        reference_c=_HV_U8_XOR_C,
        test_harness=_HV_U8_XOR_H,
        expected_tests=6,
    ),
    SeedFunction(
        func_id="hv_i16_clamp_sum",
        symbol_name="hv_i16_clamp_sum",
        category="hard_simd_vectorized",
        signature="int32_t hv_i16_clamp_sum(const int16_t *arr, size_t n, int16_t lo, int16_t hi)",
        reference_c=_HV_I16_CLAMP_C,
        test_harness=_HV_I16_CLAMP_H,
        expected_tests=6,
    ),
    SeedFunction(
        func_id="hv_u16_masked_blend_count",
        symbol_name="hv_u16_masked_blend_count",
        category="hard_simd_vectorized",
        signature=(
            "uint32_t hv_u16_masked_blend_count(const uint16_t * restrict a, "
            "const uint16_t * restrict b, uint16_t * restrict out, size_t n, uint16_t pivot)"
        ),
        reference_c=_HV_U16_BLEND_C,
        test_harness=_HV_U16_BLEND_H,
        expected_tests=6,
    ),
    SeedFunction(
        func_id="hv_i16_saturate_abs_diff",
        symbol_name="hv_i16_saturate_abs_diff",
        category="hard_simd_vectorized",
        signature=(
            "uint32_t hv_i16_saturate_abs_diff(const int16_t * restrict a, "
            "const int16_t * restrict b, uint16_t * restrict out, size_t n, uint16_t cap)"
        ),
        reference_c=_HV_I16_ABSDIFF_C,
        test_harness=_HV_I16_ABSDIFF_H,
        expected_tests=6,
    ),
    SeedFunction(
        func_id="hv_u32_dot_pop_fold",
        symbol_name="hv_u32_dot_pop_fold",
        category="hard_simd_vectorized",
        signature=(
            "uint64_t hv_u32_dot_pop_fold(const uint32_t * restrict a, "
            "const uint32_t * restrict b, size_t n, uint32_t mask)"
        ),
        reference_c=_HV_U32_FOLD_C,
        test_harness=_HV_U32_FOLD_H,
        expected_tests=6,
    ),
)
