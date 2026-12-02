"""Control-flow, switch-dispatch, and arithmetic holdout seed functions (12 functions)."""

from __future__ import annotations

from ..seed_catalog import SeedFunction

_CA_BINARY_GCD_C = """\
#include <stdint.h>

uint64_t ca_binary_gcd_u64(uint64_t a, uint64_t b) {
    if (a == 0U) {
        return b;
    }
    if (b == 0U) {
        return a;
    }
    uint32_t shift = 0U;
    while (((a | b) & 1U) == 0U) {
        a >>= 1;
        b >>= 1;
        shift++;
    }
    while ((a & 1U) == 0U) {
        a >>= 1;
    }
    do {
        while ((b & 1U) == 0U) {
            b >>= 1;
        }
        if (a > b) {
            uint64_t t = a;
            a = b;
            b = t;
        }
        b -= a;
    } while (b != 0U);
    return a << shift;
}
"""

_CA_BINARY_GCD_H = """\
#include <stdint.h>
#include "halo_harness.h"

extern uint64_t ca_binary_gcd_u64(uint64_t a, uint64_t b);

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    HALO_CHECK(ca_binary_gcd_u64(0ULL, 0ULL) == 0ULL);
    HALO_CHECK(ca_binary_gcd_u64(0ULL, 42ULL) == 42ULL);
    HALO_CHECK(ca_binary_gcd_u64(42ULL, 0ULL) == 42ULL);
    HALO_CHECK(ca_binary_gcd_u64(48ULL, 18ULL) == 6ULL);
    HALO_CHECK(ca_binary_gcd_u64(1071ULL, 462ULL) == 21ULL);
    HALO_CHECK(ca_binary_gcd_u64(999999937ULL, 999999929ULL) == 1ULL);
    HALO_CHECK(ca_binary_gcd_u64(1ULL << 60, 3ULL << 58) == (1ULL << 58));
    HALO_TEST_FINISH();
}
"""

_CA_MODPOW_C = """\
#include <stdint.h>

static uint64_t mul_mod_u64(uint64_t a, uint64_t b, uint64_t mod) {
    uint64_t res = 0U;
    a %= mod;
    while (b > 0U) {
        if ((b & 1U) != 0U) {
            uint64_t space = mod - res;
            res = (a >= space) ? (a - space) : (res + a);
        }
        b >>= 1;
        if (b > 0U) {
            uint64_t space_a = mod - a;
            a = (a >= space_a) ? (a - space_a) : (a + a);
        }
    }
    return res;
}

uint64_t ca_modpow_u64(uint64_t base, uint64_t exp, uint64_t mod) {
    if (mod == 0U || mod == 1U) {
        return 0U;
    }
    uint64_t result = 1U;
    base %= mod;
    while (exp > 0U) {
        if ((exp & 1U) != 0U) {
            result = mul_mod_u64(result, base, mod);
        }
        exp >>= 1;
        if (exp > 0U) {
            base = mul_mod_u64(base, base, mod);
        }
    }
    return result;
}
"""

_CA_MODPOW_H = """\
#include <stdint.h>
#include "halo_harness.h"

extern uint64_t ca_modpow_u64(uint64_t base, uint64_t exp, uint64_t mod);

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    HALO_CHECK(ca_modpow_u64(5ULL, 3ULL, 1ULL) == 0ULL);
    HALO_CHECK(ca_modpow_u64(5ULL, 3ULL, 0ULL) == 0ULL);
    HALO_CHECK(ca_modpow_u64(123ULL, 0ULL, 97ULL) == 1ULL);
    HALO_CHECK(ca_modpow_u64(2ULL, 10ULL, 1000ULL) == 24ULL);
    HALO_CHECK(ca_modpow_u64(3ULL, 13ULL, 1000000007ULL) == 1594323ULL);
    HALO_CHECK(ca_modpow_u64(0x123456789ULL, 0x10001ULL, 1000000007ULL) == 776788026ULL);
    HALO_CHECK(ca_modpow_u64(2ULL, 64ULL, 1000000000000000003ULL) == 446744073709551562ULL);
    HALO_TEST_FINISH();
}
"""

_CA_ISQRT_C = """\
#include <stdint.h>

uint64_t ca_isqrt_u64(uint64_t x) {
    if (x < 2U) {
        return x;
    }
    uint64_t lo = 1U;
    uint64_t hi = (x < 0xFFFFFFFFULL) ? x : 0xFFFFFFFFULL;
    uint64_t ans = 1U;
    while (lo <= hi) {
        uint64_t mid = lo + (hi - lo) / 2U;
        if (mid <= x / mid) {
            ans = mid;
            lo = mid + 1U;
        } else {
            hi = mid - 1U;
        }
    }
    return ans;
}
"""

_CA_ISQRT_H = """\
#include <stdint.h>
#include "halo_harness.h"

extern uint64_t ca_isqrt_u64(uint64_t x);

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    HALO_CHECK(ca_isqrt_u64(0ULL) == 0ULL);
    HALO_CHECK(ca_isqrt_u64(1ULL) == 1ULL);
    HALO_CHECK(ca_isqrt_u64(15ULL) == 3ULL);
    HALO_CHECK(ca_isqrt_u64(16ULL) == 4ULL);
    HALO_CHECK(ca_isqrt_u64(17ULL) == 4ULL);
    HALO_CHECK(ca_isqrt_u64(0xFFFFFFFFFFFFFFFFULL) == 0xFFFFFFFFULL);
    HALO_CHECK(ca_isqrt_u64(1000000000000ULL) == 1000000ULL);
    HALO_TEST_FINISH();
}
"""

_CA_SAT_ADD_C = """\
#include <limits.h>
#include <stdint.h>

int32_t ca_sat_add_i32(int32_t a, int32_t b) {
    int64_t sum = (int64_t)a + (int64_t)b;
    if (sum > (int64_t)INT32_MAX) {
        return INT32_MAX;
    }
    if (sum < (int64_t)INT32_MIN) {
        return INT32_MIN;
    }
    return (int32_t)sum;
}
"""

_CA_SAT_ADD_H = """\
#include <limits.h>
#include <stdint.h>
#include "halo_harness.h"

extern int32_t ca_sat_add_i32(int32_t a, int32_t b);

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    HALO_CHECK(ca_sat_add_i32(10, 20) == 30);
    HALO_CHECK(ca_sat_add_i32(-10, -20) == -30);
    HALO_CHECK(ca_sat_add_i32(INT32_MAX, 1) == INT32_MAX);
    HALO_CHECK(ca_sat_add_i32(INT32_MAX, INT32_MAX) == INT32_MAX);
    HALO_CHECK(ca_sat_add_i32(INT32_MIN, -1) == INT32_MIN);
    HALO_CHECK(ca_sat_add_i32(INT32_MIN, INT32_MIN) == INT32_MIN);
    HALO_CHECK(ca_sat_add_i32(INT32_MAX, INT32_MIN) == -1);
    HALO_TEST_FINISH();
}
"""

_CA_MIDPOINT_C = """\
#include <stdint.h>

int32_t ca_midpoint_i32(int32_t a, int32_t b) {
    int64_t diff = (int64_t)b - (int64_t)a;
    return (int32_t)((int64_t)a + diff / 2);
}
"""

_CA_MIDPOINT_H = """\
#include <limits.h>
#include <stdint.h>
#include "halo_harness.h"

extern int32_t ca_midpoint_i32(int32_t a, int32_t b);

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    HALO_CHECK(ca_midpoint_i32(0, 10) == 5);
    HALO_CHECK(ca_midpoint_i32(-10, 10) == 0);
    HALO_CHECK(ca_midpoint_i32(INT32_MAX, INT32_MAX) == INT32_MAX);
    HALO_CHECK(ca_midpoint_i32(INT32_MIN, INT32_MIN) == INT32_MIN);
    HALO_CHECK(ca_midpoint_i32(INT32_MIN, INT32_MAX) == -1);
    HALO_CHECK(ca_midpoint_i32(INT32_MAX - 10, INT32_MAX) == INT32_MAX - 5);
    HALO_TEST_FINISH();
}
"""

_CA_COLLATZ_C = """\
#include <stdint.h>

int32_t ca_collatz_steps_bounded(uint64_t n, uint32_t max_steps) {
    if (n == 0U) {
        return -1;
    }
    uint32_t steps = 0U;
    while (n != 1U) {
        if (steps >= max_steps) {
            return -1;
        }
        if ((n & 1U) == 0U) {
            n >>= 1;
        } else {
            if (n > (0xFFFFFFFFFFFFFFFFULL - 1U) / 3U) {
                return -1;
            }
            n = 3U * n + 1U;
        }
        steps++;
    }
    return (int32_t)steps;
}
"""

_CA_COLLATZ_H = """\
#include <stdint.h>
#include "halo_harness.h"

extern int32_t ca_collatz_steps_bounded(uint64_t n, uint32_t max_steps);

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    HALO_CHECK(ca_collatz_steps_bounded(0ULL, 100U) == -1);
    HALO_CHECK(ca_collatz_steps_bounded(1ULL, 0U) == 0);
    HALO_CHECK(ca_collatz_steps_bounded(6ULL, 10U) == 8);
    HALO_CHECK(ca_collatz_steps_bounded(27ULL, 120U) == 111);
    HALO_CHECK(ca_collatz_steps_bounded(27ULL, 110U) == -1);
    HALO_CHECK(ca_collatz_steps_bounded(0xFFFFFFFFFFFFFFFFULL, 10U) == -1);
    HALO_TEST_FINISH();
}
"""

_CA_FIB_MOD_C = """\
#include <stdint.h>

uint64_t ca_fib_mod_u64(uint32_t n, uint64_t mod) {
    if (mod <= 1U) {
        return 0U;
    }
    if (n == 0U) {
        return 0U;
    }
    uint64_t a = 0U;
    uint64_t b = 1U % mod;
    for (uint32_t i = 1U; i < n; i++) {
        uint64_t space = mod - a;
        uint64_t next = (b >= space) ? (b - space) : (a + b);
        a = b;
        b = next;
    }
    return b;
}
"""

_CA_FIB_MOD_H = """\
#include <stdint.h>
#include "halo_harness.h"

extern uint64_t ca_fib_mod_u64(uint32_t n, uint64_t mod);

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    HALO_CHECK(ca_fib_mod_u64(10U, 0ULL) == 0ULL);
    HALO_CHECK(ca_fib_mod_u64(10U, 1ULL) == 0ULL);
    HALO_CHECK(ca_fib_mod_u64(0U, 100ULL) == 0ULL);
    HALO_CHECK(ca_fib_mod_u64(1U, 100ULL) == 1ULL);
    HALO_CHECK(ca_fib_mod_u64(10U, 1000ULL) == 55ULL);
    HALO_CHECK(ca_fib_mod_u64(50U, 1000000007ULL) == 586268941ULL);
    HALO_TEST_FINISH();
}
"""

_CA_HORNER_C = """\
#include <stddef.h>
#include <stdint.h>

int64_t ca_horner_eval_i64(const int32_t *coeffs, size_t count, int64_t x) {
    if (coeffs == NULL || count == 0U) {
        return 0;
    }
    int64_t acc = (int64_t)coeffs[0];
    for (size_t i = 1U; i < count; i++) {
        acc = acc * x + (int64_t)coeffs[i];
    }
    return acc;
}
"""

_CA_HORNER_H = """\
#include <stddef.h>
#include <stdint.h>
#include "halo_harness.h"

extern int64_t ca_horner_eval_i64(const int32_t *coeffs, size_t count, int64_t x);

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    const int32_t p1[4] = {2, -3, 5, -7};
    const int32_t p2[1] = {42};

    HALO_CHECK(ca_horner_eval_i64(NULL, 4U, 3) == 0);
    HALO_CHECK(ca_horner_eval_i64(p1, 0U, 3) == 0);
    HALO_CHECK(ca_horner_eval_i64(p2, 1U, 99) == 42);
    HALO_CHECK(ca_horner_eval_i64(p1, 4U, 0) == -7);
    HALO_CHECK(ca_horner_eval_i64(p1, 4U, 3) == 35);
    HALO_CHECK(ca_horner_eval_i64(p1, 4U, -2) == -45);
    HALO_TEST_FINISH();
}
"""

_CA_LERP_CLAMP_C = """\
#include <stdint.h>

int32_t ca_lerp_clamp_i32(int32_t a, int32_t b, int32_t t_num, int32_t t_den) {
    if (t_den <= 0 || t_num <= 0) {
        return a;
    }
    if (t_num >= t_den) {
        return b;
    }
    int64_t delta = (int64_t)b - (int64_t)a;
    int64_t scaled = (delta * (int64_t)t_num) / (int64_t)t_den;
    return (int32_t)((int64_t)a + scaled);
}
"""

_CA_LERP_CLAMP_H = """\
#include <limits.h>
#include <stdint.h>
#include "halo_harness.h"

extern int32_t ca_lerp_clamp_i32(int32_t a, int32_t b, int32_t t_num, int32_t t_den);

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    HALO_CHECK(ca_lerp_clamp_i32(10, 50, 1, 0) == 10);
    HALO_CHECK(ca_lerp_clamp_i32(10, 50, -3, 10) == 10);
    HALO_CHECK(ca_lerp_clamp_i32(10, 50, 15, 10) == 50);
    HALO_CHECK(ca_lerp_clamp_i32(10, 50, 1, 4) == 20);
    HALO_CHECK(ca_lerp_clamp_i32(100, -100, 3, 4) == -50);
    HALO_CHECK(ca_lerp_clamp_i32(INT32_MIN, INT32_MAX, 1, 2) == -1);
    HALO_TEST_FINISH();
}
"""

_CA_MEDIAN3_C = """\
#include <stdint.h>

int32_t ca_median3_i32(int32_t a, int32_t b, int32_t c) {
    if (a > b) {
        int32_t t = a;
        a = b;
        b = t;
    }
    if (b > c) {
        b = c;
    }
    if (a > b) {
        b = a;
    }
    return b;
}
"""

_CA_MEDIAN3_H = """\
#include <limits.h>
#include <stdint.h>
#include "halo_harness.h"

extern int32_t ca_median3_i32(int32_t a, int32_t b, int32_t c);

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    HALO_CHECK(ca_median3_i32(1, 2, 3) == 2);
    HALO_CHECK(ca_median3_i32(3, 2, 1) == 2);
    HALO_CHECK(ca_median3_i32(2, 3, 1) == 2);
    HALO_CHECK(ca_median3_i32(5, 5, 1) == 5);
    HALO_CHECK(ca_median3_i32(INT32_MIN, 0, INT32_MAX) == 0);
    HALO_CHECK(ca_median3_i32(-10, -30, -20) == -20);
    HALO_TEST_FINISH();
}
"""

_CA_BASE36_CK_C = """\
#include <stddef.h>
#include <stdint.h>

int32_t ca_base36_checksum(const uint8_t *buf, size_t len) {
    if (buf == NULL || len == 0U) {
        return -1;
    }
    uint32_t acc = 0U;
    for (size_t i = 0U; i < len; i++) {
        uint8_t c = buf[i];
        uint32_t val = 0U;
        if (c >= (uint8_t)'0' && c <= (uint8_t)'9') {
            val = (uint32_t)(c - (uint8_t)'0');
        } else if (c >= (uint8_t)'A' && c <= (uint8_t)'Z') {
            val = (uint32_t)(c - (uint8_t)'A') + 10U;
        } else if (c >= (uint8_t)'a' && c <= (uint8_t)'z') {
            val = (uint32_t)(c - (uint8_t)'a') + 10U;
        } else {
            return -1;
        }
        acc = (acc * 37U + val) % 36U;
    }
    return (int32_t)acc;
}
"""

_CA_BASE36_CK_H = """\
#include <stddef.h>
#include <stdint.h>
#include "halo_harness.h"

extern int32_t ca_base36_checksum(const uint8_t *buf, size_t len);

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    HALO_CHECK(ca_base36_checksum(NULL, 3U) == -1);
    HALO_CHECK(ca_base36_checksum((const uint8_t *)"A", 0U) == -1);
    HALO_CHECK(ca_base36_checksum((const uint8_t *)"A-1", 3U) == -1);
    HALO_CHECK(ca_base36_checksum((const uint8_t *)"09azAZ", 6U) == 27);
    HALO_CHECK(ca_base36_checksum((const uint8_t *)"Z", 1U) == 35);
    HALO_CHECK(ca_base36_checksum((const uint8_t *)"halo2026", 8U) == 10);
    HALO_TEST_FINISH();
}
"""

_CA_ALU8_DISPATCH_C = """\
#include <stdint.h>

uint32_t ca_alu8_dispatch(uint8_t op, uint32_t a, uint32_t b) {
    switch (op) {
        case 0U:
            return a + b;
        case 1U:
            return a - b;
        case 2U:
            return a * b;
        case 3U:
            return a ^ b;
        case 4U:
            return (a & b) | (~a & 0xFFFFU);
        case 5U: {
            uint32_t s = b & 31U;
            return (s == 0U) ? a : ((a << s) | (a >> (32U - s)));
        }
        case 6U:
            return (b == 0U) ? 0xFFFFFFFFU : (a / b);
        case 7U:
            return (b == 0U) ? a : (a % b);
        default:
            return a ^ (b + 0x9E3779B9U);
    }
}
"""

_CA_ALU8_DISPATCH_H = """\
#include <stdint.h>
#include "halo_harness.h"

extern uint32_t ca_alu8_dispatch(uint8_t op, uint32_t a, uint32_t b);

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    HALO_CHECK(ca_alu8_dispatch(0U, 10U, 25U) == 35U);
    HALO_CHECK(ca_alu8_dispatch(1U, 10U, 25U) == 0xFFFFFFF1U);
    HALO_CHECK(ca_alu8_dispatch(2U, 7U, 13U) == 91U);
    HALO_CHECK(ca_alu8_dispatch(3U, 0xF0F0U, 0x0FF0U) == 0xFF00U);
    HALO_CHECK(ca_alu8_dispatch(4U, 0x0000FFFFU, 0x12345678U) == 0x00005678U);
    HALO_CHECK(ca_alu8_dispatch(5U, 0x80000001U, 1U) == 3U);
    HALO_CHECK(ca_alu8_dispatch(6U, 100U, 0U) == 0xFFFFFFFFU);
    HALO_CHECK(ca_alu8_dispatch(6U, 100U, 7U) == 14U);
    HALO_CHECK(ca_alu8_dispatch(7U, 100U, 7U) == 2U);
    HALO_CHECK(ca_alu8_dispatch(99U, 1U, 2U) == (1U ^ (2U + 0x9E3779B9U)));
    HALO_TEST_FINISH();
}
"""

CONTROL_ARITHMETIC_SEEDS: tuple[SeedFunction, ...] = (
    SeedFunction(
        func_id="ca_binary_gcd_u64",
        symbol_name="ca_binary_gcd_u64",
        category="control_arithmetic",
        signature="uint64_t ca_binary_gcd_u64(uint64_t a, uint64_t b)",
        reference_c=_CA_BINARY_GCD_C,
        test_harness=_CA_BINARY_GCD_H,
        expected_tests=7,
    ),
    SeedFunction(
        func_id="ca_modpow_u64",
        symbol_name="ca_modpow_u64",
        category="control_arithmetic",
        signature="uint64_t ca_modpow_u64(uint64_t base, uint64_t exp, uint64_t mod)",
        reference_c=_CA_MODPOW_C,
        test_harness=_CA_MODPOW_H,
        expected_tests=7,
    ),
    SeedFunction(
        func_id="ca_isqrt_u64",
        symbol_name="ca_isqrt_u64",
        category="control_arithmetic",
        signature="uint64_t ca_isqrt_u64(uint64_t x)",
        reference_c=_CA_ISQRT_C,
        test_harness=_CA_ISQRT_H,
        expected_tests=7,
    ),
    SeedFunction(
        func_id="ca_sat_add_i32",
        symbol_name="ca_sat_add_i32",
        category="control_arithmetic",
        signature="int32_t ca_sat_add_i32(int32_t a, int32_t b)",
        reference_c=_CA_SAT_ADD_C,
        test_harness=_CA_SAT_ADD_H,
        expected_tests=7,
    ),
    SeedFunction(
        func_id="ca_midpoint_i32",
        symbol_name="ca_midpoint_i32",
        category="control_arithmetic",
        signature="int32_t ca_midpoint_i32(int32_t a, int32_t b)",
        reference_c=_CA_MIDPOINT_C,
        test_harness=_CA_MIDPOINT_H,
        expected_tests=6,
    ),
    SeedFunction(
        func_id="ca_collatz_steps_bounded",
        symbol_name="ca_collatz_steps_bounded",
        category="control_arithmetic",
        signature="int32_t ca_collatz_steps_bounded(uint64_t n, uint32_t max_steps)",
        reference_c=_CA_COLLATZ_C,
        test_harness=_CA_COLLATZ_H,
        expected_tests=6,
    ),
    SeedFunction(
        func_id="ca_fib_mod_u64",
        symbol_name="ca_fib_mod_u64",
        category="control_arithmetic",
        signature="uint64_t ca_fib_mod_u64(uint32_t n, uint64_t mod)",
        reference_c=_CA_FIB_MOD_C,
        test_harness=_CA_FIB_MOD_H,
        expected_tests=6,
    ),
    SeedFunction(
        func_id="ca_horner_eval_i64",
        symbol_name="ca_horner_eval_i64",
        category="control_arithmetic",
        signature="int64_t ca_horner_eval_i64(const int32_t *coeffs, size_t count, int64_t x)",
        reference_c=_CA_HORNER_C,
        test_harness=_CA_HORNER_H,
        expected_tests=6,
    ),
    SeedFunction(
        func_id="ca_lerp_clamp_i32",
        symbol_name="ca_lerp_clamp_i32",
        category="control_arithmetic",
        signature=(
            "int32_t ca_lerp_clamp_i32(int32_t a, int32_t b, "
            "int32_t t_num, int32_t t_den)"
        ),
        reference_c=_CA_LERP_CLAMP_C,
        test_harness=_CA_LERP_CLAMP_H,
        expected_tests=6,
    ),
    SeedFunction(
        func_id="ca_median3_i32",
        symbol_name="ca_median3_i32",
        category="control_arithmetic",
        signature="int32_t ca_median3_i32(int32_t a, int32_t b, int32_t c)",
        reference_c=_CA_MEDIAN3_C,
        test_harness=_CA_MEDIAN3_H,
        expected_tests=6,
    ),
    SeedFunction(
        func_id="ca_base36_checksum",
        symbol_name="ca_base36_checksum",
        category="control_arithmetic",
        signature="int32_t ca_base36_checksum(const uint8_t *buf, size_t len)",
        reference_c=_CA_BASE36_CK_C,
        test_harness=_CA_BASE36_CK_H,
        expected_tests=6,
    ),
    SeedFunction(
        func_id="ca_alu8_dispatch",
        symbol_name="ca_alu8_dispatch",
        category="control_arithmetic",
        signature="uint32_t ca_alu8_dispatch(uint8_t op, uint32_t a, uint32_t b)",
        reference_c=_CA_ALU8_DISPATCH_C,
        test_harness=_CA_ALU8_DISPATCH_H,
        expected_tests=10,
    ),
)
