"""Hard holdout seeds: multi-function TUs with partially inlined static helpers (6 functions)."""

from __future__ import annotations

from ..seed_catalog import SeedFunction

# 1. hm_mergesort_inversions_i32
_HM_MERGESORT_C = """\
#include <stddef.h>
#include <stdint.h>

static uint64_t merge_ranges(
    int32_t *arr,
    int32_t *tmp,
    size_t lo,
    size_t mid,
    size_t hi
) {
    size_t i = lo;
    size_t j = mid;
    size_t k = lo;
    uint64_t inv = 0U;
    while (i < mid && j < hi) {
        if (arr[i] <= arr[j]) {
            tmp[k++] = arr[i++];
        } else {
            tmp[k++] = arr[j++];
            inv += (uint64_t)(mid - i);
        }
    }
    while (i < mid) {
        tmp[k++] = arr[i++];
    }
    while (j < hi) {
        tmp[k++] = arr[j++];
    }
    for (size_t idx = lo; idx < hi; idx++) {
        arr[idx] = tmp[idx];
    }
    return inv;
}

static size_t clamp_cap(size_t n) {
    return (n > 64U) ? 64U : n;
}

static uint64_t sort_count_rec(int32_t *arr, int32_t *tmp, size_t lo, size_t hi) {
    if (hi - lo <= 1U) {
        return 0U;
    }
    size_t mid = lo + (hi - lo) / 2U;
    uint64_t left = sort_count_rec(arr, tmp, lo, mid);
    uint64_t right = sort_count_rec(arr, tmp, mid, hi);
    return left + right + merge_ranges(arr, tmp, lo, mid, hi);
}

uint64_t hm_mergesort_inversions_i32(int32_t *arr, size_t n) {
    if (arr == NULL || n <= 1U) {
        return 0U;
    }
    int32_t tmp[64];
    size_t len = clamp_cap(n);
    return sort_count_rec(arr, tmp, 0U, len);
}
"""

_HM_MERGESORT_H = """\
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include "halo_harness.h"

extern uint64_t hm_mergesort_inversions_i32(int32_t *arr, size_t n);

static uint64_t ref_inversions(int32_t *arr, size_t n) {
    if (arr == NULL || n <= 1U) {
        return 0U;
    }
    size_t len = (n > 64U) ? 64U : n;
    uint64_t inv = 0U;
    for (size_t i = 0U; i < len; i++) {
        for (size_t j = i + 1U; j < len; j++) {
            if (arr[i] > arr[j]) {
                inv++;
            }
        }
    }
    for (size_t i = 0U; i < len; i++) {
        for (size_t j = i + 1U; j < len; j++) {
            if (arr[i] > arr[j]) {
                int32_t t = arr[i];
                arr[i] = arr[j];
                arr[j] = t;
            }
        }
    }
    return inv;
}

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    int32_t a1[8] = {5, 2, 9, -3, 2, 7, 0, -10};
    int32_t b1[8];
    memcpy(b1, a1, sizeof(a1));
    HALO_CHECK(hm_mergesort_inversions_i32(a1, 8U) == ref_inversions(b1, 8U));
    HALO_CHECK(memcmp(a1, b1, sizeof(a1)) == 0);
    int32_t a2[6] = {6, 5, 4, 3, 2, 1};
    HALO_CHECK(hm_mergesort_inversions_i32(a2, 6U) == UINT64_C(15));
    int32_t a3[5] = {1, 2, 3, 4, 5};
    HALO_CHECK(hm_mergesort_inversions_i32(a3, 5U) == 0U);
    HALO_CHECK(hm_mergesort_inversions_i32(a3, 1U) == 0U);
    HALO_CHECK(hm_mergesort_inversions_i32(NULL, 5U) == 0U);
    HALO_TEST_FINISH();
}
"""

# 2. hm_expr_tree_eval
_HM_EXPR_TREE_C = """\
#include <stddef.h>
#include <stdint.h>

typedef struct {
    uint8_t op;
    int16_t left;
    int16_t right;
    int32_t val;
} ExprNode;

static int32_t clamp_i64_to_i32(int64_t x) {
    if (x > (int64_t)INT32_MAX) {
        return INT32_MAX;
    }
    if (x < (int64_t)INT32_MIN) {
        return INT32_MIN;
    }
    return (int32_t)x;
}

static int32_t apply_binop(uint8_t op, int32_t a, int32_t b, uint8_t *err) {
    if (op == 1U) {
        return clamp_i64_to_i32((int64_t)a + (int64_t)b);
    }
    if (op == 2U) {
        return clamp_i64_to_i32((int64_t)a - (int64_t)b);
    }
    if (op == 3U) {
        return clamp_i64_to_i32((int64_t)a * (int64_t)b);
    }
    if (op == 4U) {
        if (b == 0) {
            *err = 1U;
            return 0;
        }
        if (a == INT32_MIN && b == -1) {
            return INT32_MAX;
        }
        return a / b;
    }
    *err = 1U;
    return 0;
}

static int32_t eval_node_rec(
    const ExprNode *nodes,
    size_t count,
    int16_t idx,
    uint8_t depth,
    uint8_t *err
) {
    if (*err != 0U || idx < 0 || (size_t)idx >= count || depth > 24U) {
        *err = 1U;
        return 0;
    }
    const ExprNode *nd = &nodes[idx];
    if (nd->op == 0U) {
        return nd->val;
    }
    int32_t lv = eval_node_rec(nodes, count, nd->left, (uint8_t)(depth + 1U), err);
    int32_t rv = eval_node_rec(nodes, count, nd->right, (uint8_t)(depth + 1U), err);
    if (*err != 0U) {
        return 0;
    }
    return apply_binop(nd->op, lv, rv, err);
}

int32_t hm_expr_tree_eval(const ExprNode *nodes, size_t count, int16_t root, uint8_t *ok_out) {
    if (ok_out != NULL) {
        *ok_out = 0U;
    }
    if (nodes == NULL || count == 0U) {
        return 0;
    }
    uint8_t err = 0U;
    int32_t res = eval_node_rec(nodes, count, root, 0U, &err);
    if (err != 0U) {
        return 0;
    }
    if (ok_out != NULL) {
        *ok_out = 1U;
    }
    return res;
}
"""

_HM_EXPR_TREE_H = """\
#include <stddef.h>
#include <stdint.h>
#include "halo_harness.h"

typedef struct {
    uint8_t op;
    int16_t left;
    int16_t right;
    int32_t val;
} ExprNode;

extern int32_t hm_expr_tree_eval(
    const ExprNode *nodes,
    size_t count,
    int16_t root,
    uint8_t *ok_out
);

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    /* (10 + 25) * (8 - 3) / 5 = 35 * 5 / 5 = 35 */
    const ExprNode tree[9] = {
        {0U, -1, -1, 10},
        {0U, -1, -1, 25},
        {1U, 0, 1, 0},
        {0U, -1, -1, 8},
        {0U, -1, -1, 3},
        {2U, 3, 4, 0},
        {3U, 2, 5, 0},
        {0U, -1, -1, 5},
        {4U, 6, 7, 0},
    };
    uint8_t ok = 0U;
    HALO_CHECK(hm_expr_tree_eval(tree, 9U, 8, &ok) == 35 && ok == 1U);
    HALO_CHECK(hm_expr_tree_eval(tree, 9U, 2, &ok) == 35 && ok == 1U);
    const ExprNode div0[3] = {{0U, -1, -1, 7}, {0U, -1, -1, 0}, {4U, 0, 1, 0}};
    HALO_CHECK(hm_expr_tree_eval(div0, 3U, 2, &ok) == 0 && ok == 0U);
    const ExprNode cyc[2] = {{1U, 1, 0, 0}, {1U, 0, 1, 0}};
    HALO_CHECK(hm_expr_tree_eval(cyc, 2U, 0, &ok) == 0 && ok == 0U);
    HALO_CHECK(hm_expr_tree_eval(tree, 9U, 99, &ok) == 0 && ok == 0U);
    HALO_CHECK(hm_expr_tree_eval(NULL, 3U, 0, &ok) == 0 && ok == 0U);
    HALO_TEST_FINISH();
}
"""

# 3. hm_quad_bit_compress
_HM_QUADTREE_C = """\
#include <stddef.h>
#include <stdint.h>

static uint8_t region_uniform_state(const uint16_t *rows, uint8_t r0, uint8_t c0, uint8_t sz) {
    uint16_t mask = (sz >= 16U) ? UINT16_MAX : (uint16_t)((1U << sz) - 1U);
    uint8_t has_zero = 0U;
    uint8_t has_one = 0U;
    for (uint8_t r = r0; r < (uint8_t)(r0 + sz); r++) {
        uint16_t slice = (uint16_t)((rows[r] >> c0) & mask);
        if (slice != mask) {
            has_zero = 1U;
        }
        if (slice != 0U) {
            has_one = 1U;
        }
        if (has_zero && has_one) {
            return 2U;
        }
    }
    return has_one ? 1U : 0U;
}

static uint32_t combine_quads(uint32_t nw, uint32_t ne, uint32_t sw, uint32_t se) {
    return 1U + nw + ne + sw + se;
}

static uint32_t quad_node_count_rec(
    const uint16_t *rows,
    uint8_t r0,
    uint8_t c0,
    uint8_t sz
) {
    uint8_t st = region_uniform_state(rows, r0, c0, sz);
    if (st != 2U || sz <= 1U) {
        return 1U;
    }
    uint8_t half = (uint8_t)(sz >> 1U);
    uint32_t nw = quad_node_count_rec(rows, r0, c0, half);
    uint32_t ne = quad_node_count_rec(rows, r0, (uint8_t)(c0 + half), half);
    uint32_t sw = quad_node_count_rec(rows, (uint8_t)(r0 + half), c0, half);
    uint32_t se = quad_node_count_rec(rows, (uint8_t)(r0 + half), (uint8_t)(c0 + half), half);
    return combine_quads(nw, ne, sw, se);
}

uint32_t hm_quad_bit_compress(const uint16_t *rows, uint8_t dim) {
    if (rows == NULL || dim == 0U || dim > 16U || (dim & (dim - 1U)) != 0U) {
        return 0U;
    }
    return quad_node_count_rec(rows, 0U, 0U, dim);
}
"""

_HM_QUADTREE_H = """\
#include <stdint.h>
#include "halo_harness.h"

extern uint32_t hm_quad_bit_compress(const uint16_t *rows, uint8_t dim);

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    const uint16_t uniform_all[8] = {0xFFU, 0xFFU, 0xFFU, 0xFFU, 0xFFU, 0xFFU, 0xFFU, 0xFFU};
    HALO_CHECK(hm_quad_bit_compress(uniform_all, 8U) == 1U);
    const uint16_t one_corner[4] = {0x03U, 0x03U, 0x00U, 0x00U};
    HALO_CHECK(hm_quad_bit_compress(one_corner, 4U) == 5U);
    const uint16_t checker4[4] = {0x05U, 0x0AU, 0x05U, 0x0AU};
    HALO_CHECK(hm_quad_bit_compress(checker4, 4U) == 21U);
    const uint16_t mixed8[8] = {0x0FU, 0x0FU, 0x0FU, 0x0FU, 0xF0U, 0xF0U, 0xF1U, 0xF0U};
    HALO_CHECK(hm_quad_bit_compress(mixed8, 8U) == 13U);
    HALO_CHECK(hm_quad_bit_compress(uniform_all, 6U) == 0U);
    HALO_CHECK(hm_quad_bit_compress(NULL, 4U) == 0U);
    HALO_TEST_FINISH();
}
"""

# 4. hm_subset_target_ways
_HM_SUBSET_C = """\
#include <stddef.h>
#include <stdint.h>

static uint8_t clamp_count(size_t n) {
    return (n > 16U) ? 16U : (uint8_t)n;
}

static uint32_t mix_branch_ways(uint32_t take_ways, uint32_t skip_ways) {
    return take_ways + skip_ways;
}

static uint32_t count_ways_rec(
    const int16_t *vals,
    uint8_t len,
    uint8_t idx,
    int32_t rem
) {
    if (idx == len) {
        return (rem == 0) ? 1U : 0U;
    }
    uint32_t skip_w = count_ways_rec(vals, len, (uint8_t)(idx + 1U), rem);
    uint32_t take_w = count_ways_rec(vals, len, (uint8_t)(idx + 1U), rem - (int32_t)vals[idx]);
    return mix_branch_ways(take_w, skip_w);
}

uint32_t hm_subset_target_ways(const int16_t *vals, size_t n, int32_t target) {
    if (vals == NULL || n == 0U) {
        return (target == 0) ? 1U : 0U;
    }
    uint8_t len = clamp_count(n);
    return count_ways_rec(vals, len, 0U, target);
}
"""

_HM_SUBSET_H = """\
#include <stddef.h>
#include <stdint.h>
#include "halo_harness.h"

extern uint32_t hm_subset_target_ways(const int16_t *vals, size_t n, int32_t target);

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    const int16_t v1[6] = {1, 2, 3, 4, 5, -1};
    HALO_CHECK(hm_subset_target_ways(v1, 6U, 5) == 6U);
    const int16_t v2[4] = {0, 0, 0, 5};
    HALO_CHECK(hm_subset_target_ways(v2, 4U, 5) == 8U);
    HALO_CHECK(hm_subset_target_ways(v2, 4U, 0) == 8U);
    const int16_t v3[4] = {2, 4, 6, 8};
    HALO_CHECK(hm_subset_target_ways(v3, 4U, 5) == 0U);
    HALO_CHECK(hm_subset_target_ways(NULL, 3U, 0) == 1U);
    HALO_CHECK(hm_subset_target_ways(NULL, 3U, 1) == 0U);
    HALO_TEST_FINISH();
}
"""

# 5. hm_trie_bit_count
_HM_TRIE_C = """\
#include <stddef.h>
#include <stdint.h>

typedef struct {
    int16_t child0;
    int16_t child1;
    uint16_t end_cnt;
    uint16_t weight;
} TrieNode;

static uint64_t score_leaf(uint32_t path_bits, uint8_t depth, uint16_t end_cnt, uint16_t weight) {
    uint64_t term = (uint64_t)end_cnt * (uint64_t)weight;
    return term * (uint64_t)((path_bits ^ (uint32_t)depth) + 1U);
}

static uint64_t merge_subtrees(uint64_t self_score, uint64_t left, uint64_t right) {
    return self_score + left + right;
}

static uint64_t dfs_trie_rec(
    const TrieNode *nodes,
    size_t count,
    int16_t idx,
    uint8_t depth,
    uint32_t path_bits
) {
    if (idx < 0 || (size_t)idx >= count || depth > 20U) {
        return 0U;
    }
    const TrieNode *nd = &nodes[idx];
    uint64_t self_score = score_leaf(path_bits, depth, nd->end_cnt, nd->weight);
    uint64_t l_score = dfs_trie_rec(
        nodes, count, nd->child0, (uint8_t)(depth + 1U), (path_bits << 1U)
    );
    uint64_t r_score = dfs_trie_rec(
        nodes, count, nd->child1, (uint8_t)(depth + 1U), (path_bits << 1U) | 1U
    );
    return merge_subtrees(self_score, l_score, r_score);
}

uint64_t hm_trie_bit_count(const TrieNode *nodes, size_t count, int16_t root) {
    if (nodes == NULL || count == 0U) {
        return 0U;
    }
    return dfs_trie_rec(nodes, count, root, 0U, 0U);
}
"""

_HM_TRIE_H = """\
#include <stddef.h>
#include <stdint.h>
#include "halo_harness.h"

typedef struct {
    int16_t child0;
    int16_t child1;
    uint16_t end_cnt;
    uint16_t weight;
} TrieNode;

extern uint64_t hm_trie_bit_count(const TrieNode *nodes, size_t count, int16_t root);

static uint64_t ref_dfs(
    const TrieNode *nodes,
    size_t count,
    int16_t idx,
    uint8_t depth,
    uint32_t path_bits
) {
    if (idx < 0 || (size_t)idx >= count || depth > 20U) {
        return 0U;
    }
    const TrieNode *nd = &nodes[idx];
    uint64_t s = (uint64_t)nd->end_cnt * (uint64_t)nd->weight *
                 (uint64_t)((path_bits ^ (uint32_t)depth) + 1U);
    return s +
           ref_dfs(nodes, count, nd->child0, (uint8_t)(depth + 1U), (path_bits << 1U)) +
           ref_dfs(nodes, count, nd->child1, (uint8_t)(depth + 1U), (path_bits << 1U) | 1U);
}

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    const TrieNode nodes[5] = {
        {1, 2, 0U, 10U},
        {3, -1, 2U, 5U},
        {-1, 4, 1U, 7U},
        {-1, -1, 3U, 4U},
        {-1, -1, 4U, 9U},
    };
    HALO_CHECK(hm_trie_bit_count(nodes, 5U, 0) == ref_dfs(nodes, 5U, 0, 0U, 0U));
    HALO_CHECK(hm_trie_bit_count(nodes, 5U, 1) == ref_dfs(nodes, 5U, 1, 0U, 0U));
    HALO_CHECK(hm_trie_bit_count(nodes, 5U, 2) == ref_dfs(nodes, 5U, 2, 0U, 0U));
    HALO_CHECK(hm_trie_bit_count(nodes, 5U, -1) == 0U);
    HALO_CHECK(hm_trie_bit_count(nodes, 5U, 5) == 0U);
    HALO_CHECK(hm_trie_bit_count(NULL, 5U, 0) == 0U);
    HALO_TEST_FINISH();
}
"""

# 6. hm_interval_split_score
_HM_INTERVAL_C = """\
#include <stddef.h>
#include <stdint.h>

static int64_t base_block_score(const int32_t *arr, size_t lo, size_t hi) {
    int64_t sum = 0;
    int32_t max_v = arr[lo];
    for (size_t i = lo; i < hi; i++) {
        sum += (int64_t)arr[i];
        if (arr[i] > max_v) {
            max_v = arr[i];
        }
    }
    return sum + (int64_t)max_v * (int64_t)(hi - lo);
}

static int64_t combine_split(int64_t left, int64_t right, int64_t pivot) {
    int64_t diff = (left >= right) ? (left - right) : (right - left);
    return left + right - (diff / 2) + pivot;
}

static int64_t split_eval_rec(const int32_t *arr, size_t lo, size_t hi, uint8_t depth) {
    if (hi - lo <= 3U || depth >= 16U) {
        return base_block_score(arr, lo, hi);
    }
    size_t mid = lo + (hi - lo) / 2U;
    int64_t left = split_eval_rec(arr, lo, mid, (uint8_t)(depth + 1U));
    int64_t right = split_eval_rec(arr, mid, hi, (uint8_t)(depth + 1U));
    return combine_split(left, right, (int64_t)arr[mid]);
}

int64_t hm_interval_split_score(const int32_t *arr, size_t n) {
    if (arr == NULL || n == 0U) {
        return 0;
    }
    size_t len = (n > 128U) ? 128U : n;
    return split_eval_rec(arr, 0U, len, 0U);
}
"""

_HM_INTERVAL_H = """\
#include <stddef.h>
#include <stdint.h>
#include "halo_harness.h"

extern int64_t hm_interval_split_score(const int32_t *arr, size_t n);

static int64_t ref_split(const int32_t *arr, size_t lo, size_t hi, uint8_t depth) {
    if (hi - lo <= 3U || depth >= 16U) {
        int64_t sum = 0;
        int32_t max_v = arr[lo];
        for (size_t i = lo; i < hi; i++) {
            sum += (int64_t)arr[i];
            if (arr[i] > max_v) {
                max_v = arr[i];
            }
        }
        return sum + (int64_t)max_v * (int64_t)(hi - lo);
    }
    size_t mid = lo + (hi - lo) / 2U;
    int64_t left = ref_split(arr, lo, mid, (uint8_t)(depth + 1U));
    int64_t right = ref_split(arr, mid, hi, (uint8_t)(depth + 1U));
    int64_t diff = (left >= right) ? (left - right) : (right - left);
    return left + right - (diff / 2) + (int64_t)arr[mid];
}

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    const int32_t a1[13] = {5, -2, 8, 1, 9, -4, 3, 7, 2, -6, 11, 0, 4};
    HALO_CHECK(hm_interval_split_score(a1, 13U) == ref_split(a1, 0U, 13U, 0U));
    HALO_CHECK(hm_interval_split_score(a1, 6U) == ref_split(a1, 0U, 6U, 0U));
    HALO_CHECK(hm_interval_split_score(a1, 3U) == ref_split(a1, 0U, 3U, 0U));
    HALO_CHECK(hm_interval_split_score(a1, 1U) == INT64_C(10));
    HALO_CHECK(hm_interval_split_score(a1, 0U) == 0);
    HALO_CHECK(hm_interval_split_score(NULL, 5U) == 0);
    HALO_TEST_FINISH();
}
"""

HARD_MULTI_FUNC_SEEDS: tuple[SeedFunction, ...] = (
    SeedFunction(
        func_id="hm_mergesort_inversions_i32",
        symbol_name="hm_mergesort_inversions_i32",
        category="hard_multi_func_tu",
        signature="uint64_t hm_mergesort_inversions_i32(int32_t *arr, size_t n)",
        reference_c=_HM_MERGESORT_C,
        test_harness=_HM_MERGESORT_H,
        expected_tests=6,
    ),
    SeedFunction(
        func_id="hm_expr_tree_eval",
        symbol_name="hm_expr_tree_eval",
        category="hard_multi_func_tu",
        signature=(
            "int32_t hm_expr_tree_eval(const ExprNode *nodes, size_t count, "
            "int16_t root, uint8_t *ok_out)"
        ),
        reference_c=_HM_EXPR_TREE_C,
        test_harness=_HM_EXPR_TREE_H,
        expected_tests=6,
    ),
    SeedFunction(
        func_id="hm_quad_bit_compress",
        symbol_name="hm_quad_bit_compress",
        category="hard_multi_func_tu",
        signature="uint32_t hm_quad_bit_compress(const uint16_t *rows, uint8_t dim)",
        reference_c=_HM_QUADTREE_C,
        test_harness=_HM_QUADTREE_H,
        expected_tests=6,
    ),
    SeedFunction(
        func_id="hm_subset_target_ways",
        symbol_name="hm_subset_target_ways",
        category="hard_multi_func_tu",
        signature="uint32_t hm_subset_target_ways(const int16_t *vals, size_t n, int32_t target)",
        reference_c=_HM_SUBSET_C,
        test_harness=_HM_SUBSET_H,
        expected_tests=6,
    ),
    SeedFunction(
        func_id="hm_trie_bit_count",
        symbol_name="hm_trie_bit_count",
        category="hard_multi_func_tu",
        signature=(
            "uint64_t hm_trie_bit_count(const TrieNode *nodes, size_t count, int16_t root)"
        ),
        reference_c=_HM_TRIE_C,
        test_harness=_HM_TRIE_H,
        expected_tests=6,
    ),
    SeedFunction(
        func_id="hm_interval_split_score",
        symbol_name="hm_interval_split_score",
        category="hard_multi_func_tu",
        signature="int64_t hm_interval_split_score(const int32_t *arr, size_t n)",
        reference_c=_HM_INTERVAL_C,
        test_harness=_HM_INTERVAL_H,
        expected_tests=6,
    ),
)
