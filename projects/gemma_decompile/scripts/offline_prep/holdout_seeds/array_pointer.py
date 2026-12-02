"""Array and pointer manipulation holdout seed functions (12 functions)."""

from __future__ import annotations

from ..seed_catalog import SeedFunction

_AP_REV_XOR_C = """\
#include <stddef.h>
#include <stdint.h>

void ap_reverse_xor_bytes(uint8_t *buf, size_t len, uint8_t key) {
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

_AP_REV_XOR_H = """\
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include "halo_harness.h"

extern void ap_reverse_xor_bytes(uint8_t *buf, size_t len, uint8_t key);

static void ref_rev_xor(uint8_t *buf, size_t len, uint8_t key) {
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
        ap_reverse_xor_bytes(got, lens[c], keys[c]);
        ref_rev_xor(exp, lens[c], keys[c]);
        HALO_CHECK(memcmp(got, exp, 16U) == 0);
    }
    HALO_TEST_FINISH();
}
"""

_AP_BSEARCH_C = """\
#include <stddef.h>
#include <stdint.h>

int32_t ap_bsearch_i32(const int32_t *arr, size_t len, int32_t target) {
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

_AP_BSEARCH_H = """\
#include <stddef.h>
#include <stdint.h>
#include "halo_harness.h"

extern int32_t ap_bsearch_i32(const int32_t *arr, size_t len, int32_t target);

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    const int32_t arr[7] = {-100, -10, 0, 5, 17, 42, 1000};
    const int32_t single[1] = {77};

    HALO_CHECK(ap_bsearch_i32(NULL, 5U, 0) == -1);
    HALO_CHECK(ap_bsearch_i32(arr, 0U, 0) == -1);
    HALO_CHECK(ap_bsearch_i32(single, 1U, 77) == 0);
    HALO_CHECK(ap_bsearch_i32(single, 1U, 78) == -1);
    HALO_CHECK(ap_bsearch_i32(arr, 7U, -100) == 0);
    HALO_CHECK(ap_bsearch_i32(arr, 7U, 1000) == 6);
    HALO_CHECK(ap_bsearch_i32(arr, 7U, 5) == 3);
    HALO_CHECK(ap_bsearch_i32(arr, 7U, 6) == -1);
    HALO_TEST_FINISH();
}
"""

_AP_LOWER_BOUND_C = """\
#include <stddef.h>
#include <stdint.h>

size_t ap_lower_bound_u32(const uint32_t *arr, size_t len, uint32_t target) {
    if (arr == NULL || len == 0U) {
        return 0U;
    }
    size_t lo = 0U;
    size_t hi = len;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2U;
        if (arr[mid] < target) {
            lo = mid + 1U;
        } else {
            hi = mid;
        }
    }
    return lo;
}
"""

_AP_LOWER_BOUND_H = """\
#include <stddef.h>
#include <stdint.h>
#include "halo_harness.h"

extern size_t ap_lower_bound_u32(const uint32_t *arr, size_t len, uint32_t target);

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    const uint32_t arr[7] = {10U, 20U, 20U, 20U, 35U, 50U, 100U};
    HALO_CHECK(ap_lower_bound_u32(NULL, 7U, 20U) == 0U);
    HALO_CHECK(ap_lower_bound_u32(arr, 0U, 20U) == 0U);
    HALO_CHECK(ap_lower_bound_u32(arr, 7U, 5U) == 0U);
    HALO_CHECK(ap_lower_bound_u32(arr, 7U, 20U) == 1U);
    HALO_CHECK(ap_lower_bound_u32(arr, 7U, 21U) == 4U);
    HALO_CHECK(ap_lower_bound_u32(arr, 7U, 100U) == 6U);
    HALO_CHECK(ap_lower_bound_u32(arr, 7U, 200U) == 7U);
    HALO_CHECK(ap_lower_bound_u32(arr, 7U, 10U) == 0U);
    HALO_TEST_FINISH();
}
"""

_AP_PREFIX_SUM_C = """\
#include <stddef.h>
#include <stdint.h>

void ap_prefix_sum_i64(const int32_t *in, int64_t *out, size_t len) {
    if (in == NULL || out == NULL || len == 0U) {
        return;
    }
    int64_t acc = 0;
    for (size_t i = 0U; i < len; i++) {
        acc += (int64_t)in[i];
        out[i] = acc;
    }
}
"""

_AP_PREFIX_SUM_H = """\
#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include "halo_harness.h"

extern void ap_prefix_sum_i64(const int32_t *in, int64_t *out, size_t len);

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    const int32_t a1[5] = {1, -2, 3, -4, 5};
    const int64_t e1[5] = {1, -1, 2, -2, 3};
    int64_t out[5] = {99, 99, 99, 99, 99};

    ap_prefix_sum_i64(NULL, out, 5U);
    HALO_CHECK(out[0] == 99);
    ap_prefix_sum_i64(a1, out, 0U);
    HALO_CHECK(out[0] == 99);

    ap_prefix_sum_i64(a1, out, 5U);
    HALO_CHECK(memcmp(out, e1, sizeof(e1)) == 0);

    const int32_t big[3] = {INT32_MAX, INT32_MAX, -1};
    int64_t out_big[3];
    ap_prefix_sum_i64(big, out_big, 3U);
    HALO_CHECK(out_big[0] == (int64_t)INT32_MAX && out_big[1] == 4294967294LL
        && out_big[2] == 4294967293LL);

    const int32_t neg[2] = {INT32_MIN, INT32_MIN};
    int64_t out_neg[2];
    ap_prefix_sum_i64(neg, out_neg, 2U);
    HALO_CHECK(out_neg[0] == -2147483648LL && out_neg[1] == -4294967296LL);

    int64_t one_out[1] = {0};
    ap_prefix_sum_i64(a1 + 4, one_out, 1U);
    HALO_CHECK(one_out[0] == 5);
    HALO_TEST_FINISH();
}
"""

_AP_KADANE_C = """\
#include <stddef.h>
#include <stdint.h>

int64_t ap_kadane_max_subarray(const int32_t *arr, size_t len) {
    if (arr == NULL || len == 0U) {
        return 0;
    }
    int64_t cur = (int64_t)arr[0];
    int64_t best = cur;
    for (size_t i = 1U; i < len; i++) {
        int64_t val = (int64_t)arr[i];
        cur = (cur + val > val) ? (cur + val) : val;
        if (cur > best) {
            best = cur;
        }
    }
    return best;
}
"""

_AP_KADANE_H = """\
#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include "halo_harness.h"

extern int64_t ap_kadane_max_subarray(const int32_t *arr, size_t len);

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    const int32_t a1[9] = {-2, 1, -3, 4, -1, 2, 1, -5, 4};
    const int32_t all_neg[4] = {-8, -3, -10, -5};
    const int32_t big[2] = {INT32_MAX, INT32_MAX};
    const int32_t single[1] = {-42};

    HALO_CHECK(ap_kadane_max_subarray(NULL, 3U) == 0);
    HALO_CHECK(ap_kadane_max_subarray(a1, 0U) == 0);
    HALO_CHECK(ap_kadane_max_subarray(a1, 9U) == 6);
    HALO_CHECK(ap_kadane_max_subarray(all_neg, 4U) == -3);
    HALO_CHECK(ap_kadane_max_subarray(big, 2U) == 4294967294LL);
    HALO_CHECK(ap_kadane_max_subarray(single, 1U) == -42);
    HALO_TEST_FINISH();
}
"""

_AP_DEDUP_SORTED_C = """\
#include <stddef.h>
#include <stdint.h>

size_t ap_dedup_sorted_i32(int32_t *arr, size_t len) {
    if (arr == NULL || len == 0U) {
        return 0U;
    }
    size_t write = 1U;
    for (size_t read = 1U; read < len; read++) {
        if (arr[read] != arr[write - 1U]) {
            arr[write] = arr[read];
            write++;
        }
    }
    return write;
}
"""

_AP_DEDUP_SORTED_H = """\
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include "halo_harness.h"

extern size_t ap_dedup_sorted_i32(int32_t *arr, size_t len);

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    int32_t a1[7] = {1, 1, 2, 2, 2, 5, 9};
    const int32_t e1[4] = {1, 2, 5, 9};
    int32_t a2[4] = {-3, -3, -3, -3};
    int32_t a3[3] = {10, 20, 30};
    int32_t one[1] = {7};

    HALO_CHECK(ap_dedup_sorted_i32(NULL, 3U) == 0U);
    HALO_CHECK(ap_dedup_sorted_i32(a1, 0U) == 0U);
    HALO_CHECK(ap_dedup_sorted_i32(one, 1U) == 1U && one[0] == 7);
    size_t n1 = ap_dedup_sorted_i32(a1, 7U);
    HALO_CHECK(n1 == 4U && memcmp(a1, e1, sizeof(e1)) == 0);
    HALO_CHECK(ap_dedup_sorted_i32(a2, 4U) == 1U && a2[0] == -3);
    HALO_CHECK(ap_dedup_sorted_i32(a3, 3U) == 3U && a3[2] == 30);
    HALO_TEST_FINISH();
}
"""

_AP_INSERTION_SORT_C = """\
#include <stddef.h>
#include <stdint.h>

void ap_insertion_sort_i32(int32_t *arr, size_t len) {
    if (arr == NULL || len < 2U) {
        return;
    }
    for (size_t i = 1U; i < len; i++) {
        int32_t key = arr[i];
        size_t j = i;
        while (j > 0U && arr[j - 1U] > key) {
            arr[j] = arr[j - 1U];
            j--;
        }
        arr[j] = key;
    }
}
"""

_AP_INSERTION_SORT_H = """\
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include "halo_harness.h"

extern void ap_insertion_sort_i32(int32_t *arr, size_t len);

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    int32_t a1[6] = {5, -1, 4, 2, 2, -10};
    const int32_t e1[6] = {-10, -1, 2, 2, 4, 5};
    int32_t a2[4] = {9, 7, 3, 1};
    const int32_t e2[4] = {1, 3, 7, 9};
    int32_t one[1] = {42};

    ap_insertion_sort_i32(NULL, 5U);
    HALO_CHECK(1);
    ap_insertion_sort_i32(one, 1U);
    HALO_CHECK(one[0] == 42);
    ap_insertion_sort_i32(a1, 6U);
    HALO_CHECK(memcmp(a1, e1, sizeof(e1)) == 0);
    ap_insertion_sort_i32(a2, 4U);
    HALO_CHECK(memcmp(a2, e2, sizeof(e2)) == 0);
    ap_insertion_sort_i32(a2, 0U);
    HALO_CHECK(memcmp(a2, e2, sizeof(e2)) == 0);
    HALO_TEST_FINISH();
}
"""

_AP_ROTATE_LEFT_C = """\
#include <stddef.h>
#include <stdint.h>

static void reverse_slice_u32(uint32_t *arr, size_t lo, size_t hi) {
    while (lo < hi) {
        uint32_t tmp = arr[lo];
        arr[lo] = arr[hi];
        arr[hi] = tmp;
        lo++;
        hi--;
    }
}

void ap_rotate_left_u32(uint32_t *arr, size_t len, size_t k) {
    if (arr == NULL || len <= 1U) {
        return;
    }
    size_t shift = k % len;
    if (shift == 0U) {
        return;
    }
    reverse_slice_u32(arr, 0U, shift - 1U);
    reverse_slice_u32(arr, shift, len - 1U);
    reverse_slice_u32(arr, 0U, len - 1U);
}
"""

_AP_ROTATE_LEFT_H = """\
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include "halo_harness.h"

extern void ap_rotate_left_u32(uint32_t *arr, size_t len, size_t k);

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    uint32_t a1[5] = {1U, 2U, 3U, 4U, 5U};
    const uint32_t e1[5] = {3U, 4U, 5U, 1U, 2U};
    uint32_t a2[5] = {1U, 2U, 3U, 4U, 5U};
    const uint32_t e2[5] = {5U, 1U, 2U, 3U, 4U};
    uint32_t a3[3] = {10U, 20U, 30U};
    const uint32_t e3[3] = {10U, 20U, 30U};

    ap_rotate_left_u32(NULL, 3U, 1U);
    HALO_CHECK(1);
    ap_rotate_left_u32(a1, 5U, 2U);
    HALO_CHECK(memcmp(a1, e1, sizeof(e1)) == 0);
    ap_rotate_left_u32(a2, 5U, 9U);
    HALO_CHECK(memcmp(a2, e2, sizeof(e2)) == 0);
    ap_rotate_left_u32(a3, 3U, 3U);
    HALO_CHECK(memcmp(a3, e3, sizeof(e3)) == 0);
    ap_rotate_left_u32(a3, 1U, 7U);
    HALO_CHECK(a3[0] == 10U);
    HALO_TEST_FINISH();
}
"""

_AP_SLIDING_MAX_C = """\
#include <stddef.h>
#include <stdint.h>

int64_t ap_sliding_window_max_sum(const int32_t *arr, size_t len, size_t k) {
    if (arr == NULL || k == 0U || len < k) {
        return 0;
    }
    int64_t cur = 0;
    for (size_t i = 0U; i < k; i++) {
        cur += (int64_t)arr[i];
    }
    int64_t best = cur;
    for (size_t i = k; i < len; i++) {
        cur += (int64_t)arr[i] - (int64_t)arr[i - k];
        if (cur > best) {
            best = cur;
        }
    }
    return best;
}
"""

_AP_SLIDING_MAX_H = """\
#include <stddef.h>
#include <stdint.h>
#include "halo_harness.h"

extern int64_t ap_sliding_window_max_sum(const int32_t *arr, size_t len, size_t k);

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    const int32_t a1[6] = {2, 1, 5, 1, 3, 2};
    const int32_t neg[4] = {-5, -1, -8, -2};

    HALO_CHECK(ap_sliding_window_max_sum(NULL, 4U, 2U) == 0);
    HALO_CHECK(ap_sliding_window_max_sum(a1, 6U, 0U) == 0);
    HALO_CHECK(ap_sliding_window_max_sum(a1, 2U, 3U) == 0);
    HALO_CHECK(ap_sliding_window_max_sum(a1, 6U, 3U) == 9);
    HALO_CHECK(ap_sliding_window_max_sum(a1, 6U, 6U) == 14);
    HALO_CHECK(ap_sliding_window_max_sum(neg, 4U, 2U) == -6);
    HALO_TEST_FINISH();
}
"""

_AP_FIND_SUBBYTES_C = """\
#include <stddef.h>
#include <stdint.h>

int32_t ap_find_subbytes(
    const uint8_t *haystack,
    size_t hlen,
    const uint8_t *needle,
    size_t nlen
) {
    if (haystack == NULL || needle == NULL || nlen == 0U || nlen > hlen) {
        return -1;
    }
    size_t limit = hlen - nlen;
    for (size_t i = 0U; i <= limit; i++) {
        size_t j = 0U;
        while (j < nlen && haystack[i + j] == needle[j]) {
            j++;
        }
        if (j == nlen) {
            return (int32_t)i;
        }
    }
    return -1;
}
"""

_AP_FIND_SUBBYTES_H = """\
#include <stddef.h>
#include <stdint.h>
#include "halo_harness.h"

extern int32_t ap_find_subbytes(
    const uint8_t *haystack,
    size_t hlen,
    const uint8_t *needle,
    size_t nlen
);

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    const uint8_t h1[8] = {'a', 'b', 'a', 'b', 'c', 'd', 'e', 'f'};
    const uint8_t n1[3] = {'a', 'b', 'c'};
    const uint8_t n2[2] = {'e', 'f'};
    const uint8_t n3[2] = {'x', 'y'};

    HALO_CHECK(ap_find_subbytes(NULL, 5U, n1, 3U) == -1);
    HALO_CHECK(ap_find_subbytes(h1, 8U, NULL, 2U) == -1);
    HALO_CHECK(ap_find_subbytes(h1, 8U, n1, 0U) == -1);
    HALO_CHECK(ap_find_subbytes(h1, 2U, n1, 3U) == -1);
    HALO_CHECK(ap_find_subbytes(h1, 8U, n1, 3U) == 2);
    HALO_CHECK(ap_find_subbytes(h1, 8U, n2, 2U) == 6);
    HALO_CHECK(ap_find_subbytes(h1, 8U, n3, 2U) == -1);
    HALO_CHECK(ap_find_subbytes(h1, 8U, h1, 8U) == 0);
    HALO_TEST_FINISH();
}
"""

_AP_DOT_I16_C = """\
#include <stddef.h>
#include <stdint.h>

int64_t ap_dot_i16_to_i64(const int16_t *a, const int16_t *b, size_t len) {
    if (a == NULL || b == NULL || len == 0U) {
        return 0;
    }
    int64_t acc = 0;
    for (size_t i = 0U; i < len; i++) {
        acc += (int64_t)a[i] * (int64_t)b[i];
    }
    return acc;
}
"""

_AP_DOT_I16_H = """\
#include <stddef.h>
#include <stdint.h>
#include "halo_harness.h"

extern int64_t ap_dot_i16_to_i64(const int16_t *a, const int16_t *b, size_t len);

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    const int16_t a1[4] = {10, -20, 30, -40};
    const int16_t b1[4] = {2, 3, -4, -5};
    const int16_t a2[2] = {-32768, 32767};
    const int16_t b2[2] = {-32768, 32767};

    HALO_CHECK(ap_dot_i16_to_i64(NULL, b1, 4U) == 0);
    HALO_CHECK(ap_dot_i16_to_i64(a1, NULL, 4U) == 0);
    HALO_CHECK(ap_dot_i16_to_i64(a1, b1, 0U) == 0);
    HALO_CHECK(ap_dot_i16_to_i64(a1, b1, 4U) == 40);
    HALO_CHECK(ap_dot_i16_to_i64(a2, b2, 2U) == 2147418113LL);
    HALO_CHECK(ap_dot_i16_to_i64(a1, b1, 1U) == 20);
    HALO_TEST_FINISH();
}
"""

_AP_NIBBLE_BUCKETS_C = """\
#include <stddef.h>
#include <stdint.h>

void ap_count_nibble_buckets(const uint8_t *buf, size_t len, uint32_t buckets[16]) {
    if (buckets == NULL) {
        return;
    }
    for (size_t i = 0U; i < 16U; i++) {
        buckets[i] = 0U;
    }
    if (buf == NULL) {
        return;
    }
    for (size_t i = 0U; i < len; i++) {
        uint8_t byte = buf[i];
        buckets[byte & 0x0FU]++;
        buckets[(byte >> 4) & 0x0FU]++;
    }
}
"""

_AP_NIBBLE_BUCKETS_H = """\
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include "halo_harness.h"

extern void ap_count_nibble_buckets(const uint8_t *buf, size_t len, uint32_t buckets[16]);

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    uint32_t got[16];
    uint32_t exp[16];

    ap_count_nibble_buckets(NULL, 5U, got);
    memset(exp, 0, sizeof(exp));
    HALO_CHECK(memcmp(got, exp, sizeof(exp)) == 0);

    const uint8_t d1[3] = {0x00U, 0x12U, 0xFFU};
    ap_count_nibble_buckets(d1, 3U, got);
    memset(exp, 0, sizeof(exp));
    exp[0] = 2U;
    exp[1] = 1U;
    exp[2] = 1U;
    exp[15] = 2U;
    HALO_CHECK(memcmp(got, exp, sizeof(exp)) == 0);

    const uint8_t d2[4] = {0xA5U, 0x5AU, 0xAAU, 0x55U};
    ap_count_nibble_buckets(d2, 4U, got);
    memset(exp, 0, sizeof(exp));
    exp[5] = 4U;
    exp[10] = 4U;
    HALO_CHECK(memcmp(got, exp, sizeof(exp)) == 0);

    ap_count_nibble_buckets(d2, 0U, got);
    memset(exp, 0, sizeof(exp));
    HALO_CHECK(memcmp(got, exp, sizeof(exp)) == 0);

    ap_count_nibble_buckets(d2, 2U, got);
    exp[5] = 2U;
    exp[10] = 2U;
    HALO_CHECK(memcmp(got, exp, sizeof(exp)) == 0);

    ap_count_nibble_buckets(d2, 4U, NULL);
    HALO_CHECK(1);
    HALO_TEST_FINISH();
}
"""

ARRAY_POINTER_SEEDS: tuple[SeedFunction, ...] = (
    SeedFunction(
        func_id="ap_reverse_xor_bytes",
        symbol_name="ap_reverse_xor_bytes",
        category="array_pointer",
        signature="void ap_reverse_xor_bytes(uint8_t *buf, size_t len, uint8_t key)",
        reference_c=_AP_REV_XOR_C,
        test_harness=_AP_REV_XOR_H,
        expected_tests=8,
    ),
    SeedFunction(
        func_id="ap_bsearch_i32",
        symbol_name="ap_bsearch_i32",
        category="array_pointer",
        signature="int32_t ap_bsearch_i32(const int32_t *arr, size_t len, int32_t target)",
        reference_c=_AP_BSEARCH_C,
        test_harness=_AP_BSEARCH_H,
        expected_tests=8,
    ),
    SeedFunction(
        func_id="ap_lower_bound_u32",
        symbol_name="ap_lower_bound_u32",
        category="array_pointer",
        signature="size_t ap_lower_bound_u32(const uint32_t *arr, size_t len, uint32_t target)",
        reference_c=_AP_LOWER_BOUND_C,
        test_harness=_AP_LOWER_BOUND_H,
        expected_tests=8,
    ),
    SeedFunction(
        func_id="ap_prefix_sum_i64",
        symbol_name="ap_prefix_sum_i64",
        category="array_pointer",
        signature="void ap_prefix_sum_i64(const int32_t *in, int64_t *out, size_t len)",
        reference_c=_AP_PREFIX_SUM_C,
        test_harness=_AP_PREFIX_SUM_H,
        expected_tests=6,
    ),
    SeedFunction(
        func_id="ap_kadane_max_subarray",
        symbol_name="ap_kadane_max_subarray",
        category="array_pointer",
        signature="int64_t ap_kadane_max_subarray(const int32_t *arr, size_t len)",
        reference_c=_AP_KADANE_C,
        test_harness=_AP_KADANE_H,
        expected_tests=6,
    ),
    SeedFunction(
        func_id="ap_dedup_sorted_i32",
        symbol_name="ap_dedup_sorted_i32",
        category="array_pointer",
        signature="size_t ap_dedup_sorted_i32(int32_t *arr, size_t len)",
        reference_c=_AP_DEDUP_SORTED_C,
        test_harness=_AP_DEDUP_SORTED_H,
        expected_tests=6,
    ),
    SeedFunction(
        func_id="ap_insertion_sort_i32",
        symbol_name="ap_insertion_sort_i32",
        category="array_pointer",
        signature="void ap_insertion_sort_i32(int32_t *arr, size_t len)",
        reference_c=_AP_INSERTION_SORT_C,
        test_harness=_AP_INSERTION_SORT_H,
        expected_tests=5,
    ),
    SeedFunction(
        func_id="ap_rotate_left_u32",
        symbol_name="ap_rotate_left_u32",
        category="array_pointer",
        signature="void ap_rotate_left_u32(uint32_t *arr, size_t len, size_t k)",
        reference_c=_AP_ROTATE_LEFT_C,
        test_harness=_AP_ROTATE_LEFT_H,
        expected_tests=5,
    ),
    SeedFunction(
        func_id="ap_sliding_window_max_sum",
        symbol_name="ap_sliding_window_max_sum",
        category="array_pointer",
        signature="int64_t ap_sliding_window_max_sum(const int32_t *arr, size_t len, size_t k)",
        reference_c=_AP_SLIDING_MAX_C,
        test_harness=_AP_SLIDING_MAX_H,
        expected_tests=6,
    ),
    SeedFunction(
        func_id="ap_find_subbytes",
        symbol_name="ap_find_subbytes",
        category="array_pointer",
        signature=(
            "int32_t ap_find_subbytes(const uint8_t *haystack, size_t hlen, "
            "const uint8_t *needle, size_t nlen)"
        ),
        reference_c=_AP_FIND_SUBBYTES_C,
        test_harness=_AP_FIND_SUBBYTES_H,
        expected_tests=8,
    ),
    SeedFunction(
        func_id="ap_dot_i16_to_i64",
        symbol_name="ap_dot_i16_to_i64",
        category="array_pointer",
        signature="int64_t ap_dot_i16_to_i64(const int16_t *a, const int16_t *b, size_t len)",
        reference_c=_AP_DOT_I16_C,
        test_harness=_AP_DOT_I16_H,
        expected_tests=6,
    ),
    SeedFunction(
        func_id="ap_count_nibble_buckets",
        symbol_name="ap_count_nibble_buckets",
        category="array_pointer",
        signature=(
            "void ap_count_nibble_buckets(const uint8_t *buf, size_t len, "
            "uint32_t buckets[16])"
        ),
        reference_c=_AP_NIBBLE_BUCKETS_C,
        test_harness=_AP_NIBBLE_BUCKETS_H,
        expected_tests=6,
    ),
)
