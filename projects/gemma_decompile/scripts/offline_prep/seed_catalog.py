"""Self-contained permissive C11 seed functions and deterministic test harnesses."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SeedFunction:
    """Self-contained seed C function paired with its deterministic verifier harness."""

    func_id: str
    symbol_name: str
    category: str
    signature: str
    reference_c: str
    test_harness: str
    expected_tests: int
    shared_header: str = ""


_ROTL32_MIX_C = """\
#include <stdint.h>

uint32_t rotl32_mix(uint32_t x, uint32_t r) {
    uint32_t s = r & 31U;
    uint32_t rot = (s == 0U) ? x : ((x << s) | (x >> (32U - s)));
    return rot ^ 0x9E3779B9U;
}
"""

_ROTL32_MIX_HARNESS = """\
#include <stdint.h>
#include "halo_harness.h"

extern uint32_t rotl32_mix(uint32_t x, uint32_t r);

static uint32_t ref_rotl32_mix(uint32_t x, uint32_t r) {
    uint32_t s = r & 31U;
    uint32_t rot = (s == 0U) ? x : ((x << s) | (x >> (32U - s)));
    return rot ^ 0x9E3779B9U;
}

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    const uint32_t xs[10] = {
        0x12345678U, 0x12345678U, 0xDEADBEEFU, 0xDEADBEEFU, 0x00000000U,
        0xFFFFFFFFU, 0x80000001U, 0x01020304U, 0xABCDEF01U, 0x76543210U
    };
    const uint32_t rs[10] = {0U, 1U, 4U, 7U, 16U, 13U, 32U, 33U, 24U, 31U};
    for (int i = 0; i < 10; i++) {
        HALO_CHECK(rotl32_mix(xs[i], rs[i]) == ref_rotl32_mix(xs[i], rs[i]));
    }
    HALO_TEST_FINISH();
}
"""

_CRC32_IEEE_C = """\
#include <stddef.h>
#include <stdint.h>

uint32_t crc32_ieee_update(uint32_t crc, const uint8_t *data, size_t len) {
    if (data == NULL || len == 0U) {
        return crc;
    }
    uint32_t state = crc ^ 0xFFFFFFFFU;
    for (size_t i = 0U; i < len; i++) {
        state ^= (uint32_t)data[i];
        for (int b = 0; b < 8; b++) {
            if ((state & 1U) != 0U) {
                state = (state >> 1) ^ 0xEDB88320U;
            } else {
                state >>= 1;
            }
        }
    }
    return state ^ 0xFFFFFFFFU;
}
"""

_CRC32_IEEE_HARNESS = """\
#include <stddef.h>
#include <stdint.h>
#include "halo_harness.h"

extern uint32_t crc32_ieee_update(uint32_t crc, const uint8_t *data, size_t len);

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    const uint8_t check_vec[9] = {'1', '2', '3', '4', '5', '6', '7', '8', '9'};
    const uint8_t abc[3] = {'a', 'b', 'c'};
    const uint8_t zeros[4] = {0U, 0U, 0U, 0U};
    const uint8_t ones[4] = {0xFFU, 0xFFU, 0xFFU, 0xFFU};

    HALO_CHECK(crc32_ieee_update(0U, check_vec, 9U) == 0xCBF43926U);
    HALO_CHECK(crc32_ieee_update(0U, abc, 3U) == 0x352441C2U);
    HALO_CHECK(crc32_ieee_update(0U, NULL, 5U) == 0U);
    HALO_CHECK(crc32_ieee_update(0x12345678U, check_vec, 0U) == 0x12345678U);
    HALO_CHECK(crc32_ieee_update(0U, zeros, 4U) == 0x2144DF1CU);
    HALO_CHECK(crc32_ieee_update(0U, ones, 4U) == 0xFFFFFFFFU);

    uint32_t part1 = crc32_ieee_update(0U, check_vec, 4U);
    uint32_t part2 = crc32_ieee_update(part1, check_vec + 4, 5U);
    HALO_CHECK(part2 == 0xCBF43926U);

    const uint8_t single[1] = {'A'};
    HALO_CHECK(crc32_ieee_update(0U, single, 1U) == 0xD3D99E8BU);
    HALO_TEST_FINISH();
}
"""

_REVERSE_XOR_C = """\
#include <stddef.h>
#include <stdint.h>

void reverse_xor_bytes(uint8_t *buf, size_t len, uint8_t key) {
    if (buf == NULL) {
        return;
    }
    for (size_t i = 0U; i < len / 2U; i++) {
        uint8_t left = (uint8_t)(buf[i] ^ key);
        uint8_t right = (uint8_t)(buf[len - 1U - i] ^ key);
        buf[i] = right;
        buf[len - 1U - i] = left;
    }
    if ((len & 1U) != 0U) {
        buf[len / 2U] ^= key;
    }
}
"""

_REVERSE_XOR_HARNESS = """\
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include "halo_harness.h"

extern void reverse_xor_bytes(uint8_t *buf, size_t len, uint8_t key);

static void ref_reverse_xor_bytes(uint8_t *buf, size_t len, uint8_t key) {
    if (buf == NULL) {
        return;
    }
    for (size_t i = 0U; i < len / 2U; i++) {
        uint8_t left = (uint8_t)(buf[i] ^ key);
        uint8_t right = (uint8_t)(buf[len - 1U - i] ^ key);
        buf[i] = right;
        buf[len - 1U - i] = left;
    }
    if ((len & 1U) != 0U) {
        buf[len / 2U] ^= key;
    }
}

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    const uint8_t keys[8] = {0x00U, 0xFFU, 0x5AU, 0xA5U, 0x13U, 0x7EU, 0x80U, 0x42U};
    const size_t lens[8] = {0U, 1U, 2U, 3U, 4U, 5U, 8U, 16U};
    for (int c = 0; c < 8; c++) {
        uint8_t got[16];
        uint8_t exp[16];
        for (size_t i = 0U; i < 16U; i++) {
            uint8_t val = (uint8_t)((c * 37 + (int)i * 11) & 0xFF);
            got[i] = val;
            exp[i] = val;
        }
        reverse_xor_bytes(got, lens[c], keys[c]);
        ref_reverse_xor_bytes(exp, lens[c], keys[c]);
        HALO_CHECK(memcmp(got, exp, 16U) == 0);
    }
    HALO_TEST_FINISH();
}
"""

_BINARY_SEARCH_C = """\
#include <stddef.h>
#include <stdint.h>

int32_t binary_search_i32(const int32_t *arr, size_t len, int32_t target) {
    if (arr == NULL || len == 0U) {
        return -1;
    }
    size_t lo = 0U;
    size_t hi = len;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2U;
        int32_t val = arr[mid];
        if (val == target) {
            return (int32_t)mid;
        }
        if (val < target) {
            lo = mid + 1U;
        } else {
            hi = mid;
        }
    }
    return -1;
}
"""

_BINARY_SEARCH_HARNESS = """\
#include <stddef.h>
#include <stdint.h>
#include "halo_harness.h"

extern int32_t binary_search_i32(const int32_t *arr, size_t len, int32_t target);

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    const int32_t arr[7] = {-100, -10, 0, 5, 17, 42, 1000};
    const int32_t single[1] = {77};

    HALO_CHECK(binary_search_i32(NULL, 5U, 0) == -1);
    HALO_CHECK(binary_search_i32(arr, 0U, 0) == -1);
    HALO_CHECK(binary_search_i32(single, 1U, 77) == 0);
    HALO_CHECK(binary_search_i32(single, 1U, 78) == -1);
    HALO_CHECK(binary_search_i32(arr, 7U, -100) == 0);
    HALO_CHECK(binary_search_i32(arr, 7U, 1000) == 6);
    HALO_CHECK(binary_search_i32(arr, 7U, 5) == 3);
    HALO_CHECK(binary_search_i32(arr, 7U, 6) == -1);
    HALO_CHECK(binary_search_i32(arr, 7U, -200) == -1);
    HALO_CHECK(binary_search_i32(arr, 7U, 2000) == -1);
    HALO_TEST_FINISH();
}
"""

_RLE_ENCODE_C = """\
#include <stddef.h>
#include <stdint.h>

size_t rle_encode_bytes(const uint8_t *src, size_t src_len, uint8_t *dst, size_t dst_cap) {
    if (src == NULL || dst == NULL || src_len == 0U || dst_cap < 2U) {
        return 0U;
    }
    size_t i = 0U;
    size_t out = 0U;
    while (i < src_len && out + 2U <= dst_cap) {
        uint8_t val = src[i];
        size_t run = 1U;
        while (i + run < src_len && src[i + run] == val && run < 255U) {
            run++;
        }
        dst[out] = (uint8_t)run;
        dst[out + 1U] = val;
        out += 2U;
        i += run;
    }
    return out;
}
"""

_RLE_ENCODE_HARNESS = """\
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include "halo_harness.h"

extern size_t rle_encode_bytes(const uint8_t *src, size_t src_len, uint8_t *dst, size_t dst_cap);

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    uint8_t dst[64];

    HALO_CHECK(rle_encode_bytes(NULL, 4U, dst, 64U) == 0U);
    HALO_CHECK(rle_encode_bytes((const uint8_t *)"AA", 0U, dst, 64U) == 0U);
    HALO_CHECK(rle_encode_bytes((const uint8_t *)"AA", 2U, dst, 1U) == 0U);

    const uint8_t s1[6] = {'A', 'A', 'A', 'B', 'C', 'C'};
    const uint8_t e1[6] = {3U, 'A', 1U, 'B', 2U, 'C'};
    memset(dst, 0, sizeof(dst));
    size_t n1 = rle_encode_bytes(s1, 6U, dst, 64U);
    HALO_CHECK(n1 == 6U && memcmp(dst, e1, 6U) == 0);

    memset(dst, 0xEE, sizeof(dst));
    size_t n2 = rle_encode_bytes(s1, 6U, dst, 4U);
    HALO_CHECK(
        n2 == 4U && dst[0] == 3U && dst[1] == 'A' && dst[2] == 1U
        && dst[3] == 'B' && dst[4] == 0xEEU
    );

    const uint8_t s3[1] = {0x99U};
    HALO_CHECK(rle_encode_bytes(s3, 1U, dst, 2U) == 2U && dst[0] == 1U && dst[1] == 0x99U);

    uint8_t long_run[260];
    for (size_t i = 0U; i < 260U; i++) {
        long_run[i] = 0x5AU;
    }
    size_t n4 = rle_encode_bytes(long_run, 260U, dst, 64U);
    HALO_CHECK(n4 == 4U && dst[0] == 255U && dst[1] == 0x5AU && dst[2] == 5U && dst[3] == 0x5AU);

    const uint8_t s5[4] = {1U, 2U, 3U, 4U};
    size_t n5 = rle_encode_bytes(s5, 4U, dst, 64U);
    HALO_CHECK(n5 == 8U && dst[0] == 1U && dst[1] == 1U && dst[6] == 1U && dst[7] == 4U);
    HALO_TEST_FINISH();
}
"""

_FSM_PARSE_HEX_C = """\
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

bool fsm_parse_hex_u32(const uint8_t *buf, size_t len, uint32_t *out) {
    if (buf == NULL || out == NULL || len == 0U) {
        return false;
    }
    size_t idx = 0U;
    if (len >= 2U && buf[0] == (uint8_t)'0' && (buf[1] == (uint8_t)'x' || buf[1] == (uint8_t)'X')) {
        idx = 2U;
    }
    if (idx >= len) {
        return false;
    }
    size_t digits = len - idx;
    if (digits > 8U) {
        return false;
    }
    uint32_t acc = 0U;
    for (; idx < len; idx++) {
        uint8_t c = buf[idx];
        uint32_t nib = 0U;
        if (c >= (uint8_t)'0' && c <= (uint8_t)'9') {
            nib = (uint32_t)(c - (uint8_t)'0');
        } else if (c >= (uint8_t)'a' && c <= (uint8_t)'f') {
            nib = (uint32_t)(c - (uint8_t)'a') + 10U;
        } else if (c >= (uint8_t)'A' && c <= (uint8_t)'F') {
            nib = (uint32_t)(c - (uint8_t)'A') + 10U;
        } else {
            return false;
        }
        acc = (acc << 4) | nib;
    }
    *out = acc;
    return true;
}
"""

_FSM_PARSE_HEX_HARNESS = """\
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "halo_harness.h"

extern bool fsm_parse_hex_u32(const uint8_t *buf, size_t len, uint32_t *out);

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    uint32_t val = 0x11111111U;

    HALO_CHECK(!fsm_parse_hex_u32(NULL, 2U, &val));
    HALO_CHECK(!fsm_parse_hex_u32((const uint8_t *)"0", 1U, NULL));
    HALO_CHECK(!fsm_parse_hex_u32((const uint8_t *)"", 0U, &val));
    HALO_CHECK(!fsm_parse_hex_u32((const uint8_t *)"0x", 2U, &val));
    HALO_CHECK(!fsm_parse_hex_u32((const uint8_t *)"0X123456789", 11U, &val));
    HALO_CHECK(!fsm_parse_hex_u32((const uint8_t *)"0x12G4", 6U, &val));
    HALO_CHECK(fsm_parse_hex_u32((const uint8_t *)"0", 1U, &val) && val == 0U);
    HALO_CHECK(fsm_parse_hex_u32((const uint8_t *)"0xdeadBEEF", 10U, &val) && val == 0xDEADBEEFU);
    HALO_CHECK(fsm_parse_hex_u32((const uint8_t *)"0X7f", 4U, &val) && val == 0x7FU);
    HALO_CHECK(fsm_parse_hex_u32((const uint8_t *)"FFFFFFFF", 8U, &val) && val == 0xFFFFFFFFU);
    HALO_TEST_FINISH();
}
"""

_VEC2_SHARED_HEADER = """\
#ifndef TASK_TYPES_H
#define TASK_TYPES_H

#include <stdint.h>

typedef struct {
    int32_t x;
    int32_t y;
} Vec2;

typedef struct {
    int64_t dot;
    uint64_t norm2_a;
    uint64_t norm2_b;
} Vec2Stats;

#endif
"""

_VEC2_STATS_C = """\
#include <stddef.h>
#include <stdint.h>
#include "task_types.h"

void vec2_dot_and_norm2(const Vec2 *a, const Vec2 *b, Vec2Stats *out) {
    if (a == NULL || b == NULL || out == NULL) {
        return;
    }
    int64_t ax = (int64_t)a->x;
    int64_t ay = (int64_t)a->y;
    int64_t bx = (int64_t)b->x;
    int64_t by = (int64_t)b->y;
    out->dot = ax * bx + ay * by;
    out->norm2_a = (uint64_t)(ax * ax) + (uint64_t)(ay * ay);
    out->norm2_b = (uint64_t)(bx * bx) + (uint64_t)(by * by);
}
"""

_VEC2_STATS_HARNESS = """\
#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include "halo_harness.h"
#include "task_types.h"

extern void vec2_dot_and_norm2(const Vec2 *a, const Vec2 *b, Vec2Stats *out);

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    const Vec2 as[8] = {
        {0, 0},
        {3, -4},
        {100000, -200000},
        {-7, 9},
        {123456, 654321},
        {1, -1},
        {INT32_MIN, 0},
        {INT32_MAX, INT32_MIN}
    };
    const Vec2 bs[8] = {
        {5, 9},
        {4, 3},
        {300000, 400000},
        {-2, -3},
        {-1, 2},
        {INT32_MAX, INT32_MAX},
        {0, INT32_MIN},
        {1, -1}
    };
    for (int i = 0; i < 8; i++) {
        Vec2Stats got = {0, 0U, 0U};
        int64_t ax = (int64_t)as[i].x;
        int64_t ay = (int64_t)as[i].y;
        int64_t bx = (int64_t)bs[i].x;
        int64_t by = (int64_t)bs[i].y;
        int64_t exp_dot = ax * bx + ay * by;
        uint64_t exp_na = (uint64_t)(ax * ax) + (uint64_t)(ay * ay);
        uint64_t exp_nb = (uint64_t)(bx * bx) + (uint64_t)(by * by);
        vec2_dot_and_norm2(&as[i], &bs[i], &got);
        HALO_CHECK(got.dot == exp_dot && got.norm2_a == exp_na && got.norm2_b == exp_nb);
    }
    HALO_TEST_FINISH();
}
"""

_CLAMP_WEIGHTED_AVG_HEADER = """\
#ifndef TASK_TYPES_H
#define TASK_TYPES_H

#include <stdint.h>

typedef struct {
    int32_t value;
    uint16_t weight;
} Sample;

#endif
"""

_CLAMP_WEIGHTED_AVG_C = """\
#include <stddef.h>
#include <stdint.h>
#include "task_types.h"

int32_t clamp_weighted_avg(const Sample *items, size_t count, int32_t lo, int32_t hi) {
    if (lo > hi) {
        int32_t tmp = lo;
        lo = hi;
        hi = tmp;
    }
    if (items == NULL || count == 0U) {
        return lo;
    }
    int64_t weighted_sum = 0;
    uint64_t total_weight = 0U;
    for (size_t i = 0U; i < count; i++) {
        uint64_t w = (uint64_t)items[i].weight;
        weighted_sum += (int64_t)items[i].value * (int64_t)w;
        total_weight += w;
    }
    if (total_weight == 0U) {
        return lo;
    }
    int64_t avg = weighted_sum / (int64_t)total_weight;
    if (avg < (int64_t)lo) {
        return lo;
    }
    if (avg > (int64_t)hi) {
        return hi;
    }
    return (int32_t)avg;
}
"""

_CLAMP_WEIGHTED_AVG_HARNESS = """\
#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include "halo_harness.h"
#include "task_types.h"

extern int32_t clamp_weighted_avg(const Sample *items, size_t count, int32_t lo, int32_t hi);

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    const Sample s1[3] = {{10, 1U}, {20, 3U}, {30, 0U}};
    const Sample s2[2] = {{-50, 2U}, {-10, 2U}};
    const Sample s3[2] = {{100, 0U}, {200, 0U}};
    const Sample s4[2] = {{INT32_MAX, 60000U}, {INT32_MAX, 60000U}};
    const Sample s5[2] = {{-100, 3U}, {50, 1U}};

    HALO_CHECK(clamp_weighted_avg(NULL, 3U, -5, 50) == -5);
    HALO_CHECK(clamp_weighted_avg(s1, 0U, 10, 20) == 10);
    HALO_CHECK(clamp_weighted_avg(s3, 2U, -7, 7) == -7);
    HALO_CHECK(clamp_weighted_avg(s1, 3U, 0, 100) == 17);
    HALO_CHECK(clamp_weighted_avg(s1, 3U, 0, 12) == 12);
    HALO_CHECK(clamp_weighted_avg(s2, 2U, -20, 20) == -20);
    HALO_CHECK(clamp_weighted_avg(s4, 2U, 0, INT32_MAX) == INT32_MAX);
    HALO_CHECK(clamp_weighted_avg(s5, 2U, 5, -100) == -62);
    HALO_TEST_FINISH();
}
"""

SEED_FUNCTIONS: tuple[SeedFunction, ...] = (
    SeedFunction(
        func_id="rotl32_mix",
        symbol_name="rotl32_mix",
        category="bitops",
        signature="uint32_t rotl32_mix(uint32_t x, uint32_t r)",
        reference_c=_ROTL32_MIX_C,
        test_harness=_ROTL32_MIX_HARNESS,
        expected_tests=10,
    ),
    SeedFunction(
        func_id="crc32_ieee_update",
        symbol_name="crc32_ieee_update",
        category="checksum",
        signature="uint32_t crc32_ieee_update(uint32_t crc, const uint8_t *data, size_t len)",
        reference_c=_CRC32_IEEE_C,
        test_harness=_CRC32_IEEE_HARNESS,
        expected_tests=8,
    ),
    SeedFunction(
        func_id="reverse_xor_bytes",
        symbol_name="reverse_xor_bytes",
        category="array_mutation",
        signature="void reverse_xor_bytes(uint8_t *buf, size_t len, uint8_t key)",
        reference_c=_REVERSE_XOR_C,
        test_harness=_REVERSE_XOR_HARNESS,
        expected_tests=8,
    ),
    SeedFunction(
        func_id="binary_search_i32",
        symbol_name="binary_search_i32",
        category="search_loop",
        signature="int32_t binary_search_i32(const int32_t *arr, size_t len, int32_t target)",
        reference_c=_BINARY_SEARCH_C,
        test_harness=_BINARY_SEARCH_HARNESS,
        expected_tests=10,
    ),
    SeedFunction(
        func_id="rle_encode_bytes",
        symbol_name="rle_encode_bytes",
        category="buffer_codec",
        signature=(
            "size_t rle_encode_bytes(const uint8_t *src, size_t src_len, "
            "uint8_t *dst, size_t dst_cap)"
        ),
        reference_c=_RLE_ENCODE_C,
        test_harness=_RLE_ENCODE_HARNESS,
        expected_tests=8,
    ),
    SeedFunction(
        func_id="fsm_parse_hex_u32",
        symbol_name="fsm_parse_hex_u32",
        category="state_machine",
        signature="bool fsm_parse_hex_u32(const uint8_t *buf, size_t len, uint32_t *out)",
        reference_c=_FSM_PARSE_HEX_C,
        test_harness=_FSM_PARSE_HEX_HARNESS,
        expected_tests=10,
    ),
    SeedFunction(
        func_id="vec2_dot_and_norm2",
        symbol_name="vec2_dot_and_norm2",
        category="struct_math",
        signature="void vec2_dot_and_norm2(const Vec2 *a, const Vec2 *b, Vec2Stats *out)",
        reference_c=_VEC2_STATS_C,
        test_harness=_VEC2_STATS_HARNESS,
        expected_tests=8,
        shared_header=_VEC2_SHARED_HEADER,
    ),
    SeedFunction(
        func_id="clamp_weighted_avg",
        symbol_name="clamp_weighted_avg",
        category="struct_array",
        signature=(
            "int32_t clamp_weighted_avg(const Sample *items, size_t count, "
            "int32_t lo, int32_t hi)"
        ),
        reference_c=_CLAMP_WEIGHTED_AVG_C,
        test_harness=_CLAMP_WEIGHTED_AVG_HARNESS,
        expected_tests=8,
        shared_header=_CLAMP_WEIGHTED_AVG_HEADER,
    ),
)
