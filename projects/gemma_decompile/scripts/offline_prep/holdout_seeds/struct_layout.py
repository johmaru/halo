"""Pointer-passed struct layout holdout seed functions (12 functions, shared_header='')."""

from __future__ import annotations

from ..seed_catalog import SeedFunction

_SL_VEC2_C = """\
#include <stddef.h>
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

void sl_vec2_dot_norm2(const Vec2 *a, const Vec2 *b, Vec2Stats *out) {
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

_SL_VEC2_H = """\
#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include "halo_harness.h"

typedef struct {
    int32_t x;
    int32_t y;
} Vec2;

typedef struct {
    int64_t dot;
    uint64_t norm2_a;
    uint64_t norm2_b;
} Vec2Stats;

extern void sl_vec2_dot_norm2(const Vec2 *a, const Vec2 *b, Vec2Stats *out);

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    const Vec2 as[6] = {
        {0, 0}, {3, -4}, {100000, -200000}, {-7, 9}, {INT32_MIN, 0}, {INT32_MAX, INT32_MIN}
    };
    const Vec2 bs[6] = {
        {5, 9}, {4, 3}, {300000, 400000}, {-2, -3}, {0, INT32_MIN}, {1, -1}
    };
    for (int i = 0; i < 6; i++) {
        Vec2Stats got = {0, 0U, 0U};
        int64_t ax = (int64_t)as[i].x, ay = (int64_t)as[i].y;
        int64_t bx = (int64_t)bs[i].x, by = (int64_t)bs[i].y;
        int64_t exp_dot = ax * bx + ay * by;
        uint64_t exp_na = (uint64_t)(ax * ax) + (uint64_t)(ay * ay);
        uint64_t exp_nb = (uint64_t)(bx * bx) + (uint64_t)(by * by);
        sl_vec2_dot_norm2(&as[i], &bs[i], &got);
        HALO_CHECK(got.dot == exp_dot && got.norm2_a == exp_na && got.norm2_b == exp_nb);
    }
    HALO_TEST_FINISH();
}
"""

_SL_CLAMP_WEIGHTED_C = """\
#include <stddef.h>
#include <stdint.h>

typedef struct {
    int32_t value;
    uint16_t weight;
} Sample;

int32_t sl_clamp_weighted_avg(const Sample *items, size_t count, int32_t lo, int32_t hi) {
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

_SL_CLAMP_WEIGHTED_H = """\
#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include "halo_harness.h"

typedef struct {
    int32_t value;
    uint16_t weight;
} Sample;

extern int32_t sl_clamp_weighted_avg(
    const Sample *items,
    size_t count,
    int32_t lo,
    int32_t hi
);

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    const Sample s1[3] = {{10, 1U}, {20, 3U}, {30, 0U}};
    const Sample s2[2] = {{-50, 2U}, {-10, 2U}};
    const Sample s3[2] = {{100, 0U}, {200, 0U}};
    const Sample s4[2] = {{INT32_MAX, 60000U}, {INT32_MAX, 60000U}};
    const Sample s5[2] = {{-100, 3U}, {50, 1U}};

    HALO_CHECK(sl_clamp_weighted_avg(NULL, 3U, -5, 50) == -5);
    HALO_CHECK(sl_clamp_weighted_avg(s1, 0U, 10, 20) == 10);
    HALO_CHECK(sl_clamp_weighted_avg(s3, 2U, -7, 7) == -7);
    HALO_CHECK(sl_clamp_weighted_avg(s1, 3U, 0, 100) == 17);
    HALO_CHECK(sl_clamp_weighted_avg(s1, 3U, 0, 12) == 12);
    HALO_CHECK(sl_clamp_weighted_avg(s2, 2U, -20, 20) == -20);
    HALO_CHECK(sl_clamp_weighted_avg(s4, 2U, 0, INT32_MAX) == INT32_MAX);
    HALO_CHECK(sl_clamp_weighted_avg(s5, 2U, 5, -100) == -62);
    HALO_TEST_FINISH();
}
"""

_SL_AABB_C = """\
#include <stddef.h>
#include <stdint.h>

typedef struct {
    int32_t min_x;
    int32_t min_y;
    int32_t max_x;
    int32_t max_y;
} Aabb;

uint64_t sl_aabb_intersect_area(const Aabb *a, const Aabb *b) {
    if (a == NULL || b == NULL) {
        return 0U;
    }
    int64_t x0 = (a->min_x > b->min_x) ? (int64_t)a->min_x : (int64_t)b->min_x;
    int64_t y0 = (a->min_y > b->min_y) ? (int64_t)a->min_y : (int64_t)b->min_y;
    int64_t x1 = (a->max_x < b->max_x) ? (int64_t)a->max_x : (int64_t)b->max_x;
    int64_t y1 = (a->max_y < b->max_y) ? (int64_t)a->max_y : (int64_t)b->max_y;
    if (x1 <= x0 || y1 <= y0) {
        return 0U;
    }
    return (uint64_t)(x1 - x0) * (uint64_t)(y1 - y0);
}
"""

_SL_AABB_H = """\
#include <stddef.h>
#include <stdint.h>
#include "halo_harness.h"

typedef struct {
    int32_t min_x;
    int32_t min_y;
    int32_t max_x;
    int32_t max_y;
} Aabb;

extern uint64_t sl_aabb_intersect_area(const Aabb *a, const Aabb *b);

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    const Aabb a1 = {0, 0, 10, 10};
    const Aabb b1 = {5, 5, 15, 12};
    const Aabb c1 = {10, 0, 20, 10};
    const Aabb d1 = {-100000, -100000, 100000, 100000};
    const Aabb e1 = {-50000, -50000, 50000, 50000};

    HALO_CHECK(sl_aabb_intersect_area(NULL, &b1) == 0ULL);
    HALO_CHECK(sl_aabb_intersect_area(&a1, NULL) == 0ULL);
    HALO_CHECK(sl_aabb_intersect_area(&a1, &b1) == 25ULL);
    HALO_CHECK(sl_aabb_intersect_area(&a1, &c1) == 0ULL);
    HALO_CHECK(sl_aabb_intersect_area(&a1, &a1) == 100ULL);
    HALO_CHECK(sl_aabb_intersect_area(&d1, &e1) == 10000000000ULL);
    HALO_TEST_FINISH();
}
"""

_SL_PACKET_HDR_C = """\
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct {
    uint8_t version;
    uint8_t flags;
    uint16_t payload_len;
    uint32_t seq;
    uint64_t checksum;
} PacketHeader;

bool sl_packet_hdr_validate(const PacketHeader *hdr, uint16_t max_len) {
    if (hdr == NULL) {
        return false;
    }
    if (hdr->version != 2U) {
        return false;
    }
    if ((hdr->flags & 0xF0U) != 0U) {
        return false;
    }
    if (hdr->payload_len == 0U || hdr->payload_len > max_len) {
        return false;
    }
    uint64_t expected = (((uint64_t)hdr->seq << 16) ^ (uint64_t)hdr->payload_len)
        ^ ((uint64_t)hdr->flags << 8) ^ 0xA5A55A5A12345678ULL;
    return hdr->checksum == expected;
}
"""

_SL_PACKET_HDR_H = """\
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "halo_harness.h"

typedef struct {
    uint8_t version;
    uint8_t flags;
    uint16_t payload_len;
    uint32_t seq;
    uint64_t checksum;
} PacketHeader;

extern bool sl_packet_hdr_validate(const PacketHeader *hdr, uint16_t max_len);

static uint64_t make_ck(uint8_t flags, uint16_t plen, uint32_t seq) {
    return (((uint64_t)seq << 16) ^ (uint64_t)plen)
        ^ ((uint64_t)flags << 8) ^ 0xA5A55A5A12345678ULL;
}

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    PacketHeader ok = {2U, 0x05U, 128U, 42U, make_ck(0x05U, 128U, 42U)};
    PacketHeader bad_ver = {1U, 0x05U, 128U, 42U, make_ck(0x05U, 128U, 42U)};
    PacketHeader bad_flg = {2U, 0x15U, 128U, 42U, make_ck(0x15U, 128U, 42U)};
    PacketHeader bad_len0 = {2U, 0x01U, 0U, 42U, make_ck(0x01U, 0U, 42U)};
    PacketHeader bad_ck = {2U, 0x05U, 128U, 42U, 0ULL};

    HALO_CHECK(!sl_packet_hdr_validate(NULL, 512U));
    HALO_CHECK(sl_packet_hdr_validate(&ok, 512U));
    HALO_CHECK(!sl_packet_hdr_validate(&ok, 64U));
    HALO_CHECK(!sl_packet_hdr_validate(&bad_ver, 512U));
    HALO_CHECK(!sl_packet_hdr_validate(&bad_flg, 512U));
    HALO_CHECK(!sl_packet_hdr_validate(&bad_len0, 512U));
    HALO_CHECK(!sl_packet_hdr_validate(&bad_ck, 512U));
    HALO_CHECK(sl_packet_hdr_validate(&ok, 128U));
    HALO_TEST_FINISH();
}
"""

_SL_RINGBUF_C = """\
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct {
    uint32_t capacity;
    uint32_t head;
    uint32_t tail;
    uint32_t count;
} RingState;

bool sl_ringbuf_advance(RingState *rb, uint32_t push_n, uint32_t pop_n) {
    if (rb == NULL || rb->capacity == 0U) {
        return false;
    }
    if (rb->count > rb->capacity || rb->head >= rb->capacity || rb->tail >= rb->capacity) {
        return false;
    }
    if (pop_n > rb->count) {
        return false;
    }
    uint32_t after_pop = rb->count - pop_n;
    if (push_n > rb->capacity - after_pop) {
        return false;
    }
    rb->tail = (uint32_t)(((uint64_t)rb->tail + (uint64_t)pop_n) % rb->capacity);
    rb->head = (uint32_t)(((uint64_t)rb->head + (uint64_t)push_n) % rb->capacity);
    rb->count = after_pop + push_n;
    return true;
}
"""

_SL_RINGBUF_H = """\
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "halo_harness.h"

typedef struct {
    uint32_t capacity;
    uint32_t head;
    uint32_t tail;
    uint32_t count;
} RingState;

extern bool sl_ringbuf_advance(RingState *rb, uint32_t push_n, uint32_t pop_n);

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    RingState r1 = {8U, 6U, 2U, 4U};
    RingState r_zero = {0U, 0U, 0U, 0U};

    HALO_CHECK(!sl_ringbuf_advance(NULL, 1U, 0U));
    HALO_CHECK(!sl_ringbuf_advance(&r_zero, 1U, 0U));
    HALO_CHECK(!sl_ringbuf_advance(&r1, 0U, 5U));
    HALO_CHECK(!sl_ringbuf_advance(&r1, 5U, 0U));
    HALO_CHECK(sl_ringbuf_advance(&r1, 3U, 2U));
    HALO_CHECK(r1.head == 1U && r1.tail == 4U && r1.count == 5U);
    HALO_CHECK(sl_ringbuf_advance(&r1, 3U, 0U) && r1.head == 4U && r1.count == 8U);
    HALO_CHECK(sl_ringbuf_advance(&r1, 2U, 8U) && r1.tail == 4U && r1.head == 6U && r1.count == 2U);
    HALO_TEST_FINISH();
}
"""

_SL_Q16_COMPLEX_C = """\
#include <stddef.h>
#include <stdint.h>

typedef struct {
    int32_t re;
    int32_t im;
} Q16Complex;

void sl_q16_complex_mul(const Q16Complex *a, const Q16Complex *b, Q16Complex *out) {
    if (a == NULL || b == NULL || out == NULL) {
        return;
    }
    int64_t ar = (int64_t)a->re;
    int64_t ai = (int64_t)a->im;
    int64_t br = (int64_t)b->re;
    int64_t bi = (int64_t)b->im;
    int64_t real_part = (ar * br - ai * bi) / 65536;
    int64_t imag_part = (ar * bi + ai * br) / 65536;
    out->re = (int32_t)real_part;
    out->im = (int32_t)imag_part;
}
"""

_SL_Q16_COMPLEX_H = """\
#include <stddef.h>
#include <stdint.h>
#include "halo_harness.h"

typedef struct {
    int32_t re;
    int32_t im;
} Q16Complex;

extern void sl_q16_complex_mul(const Q16Complex *a, const Q16Complex *b, Q16Complex *out);

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    Q16Complex out = {99, 99};
    const Q16Complex one = {65536, 0};
    const Q16Complex i_unit = {0, 65536};
    const Q16Complex z1 = {2 * 65536, 3 * 65536};
    const Q16Complex z2 = {4 * 65536, -5 * 65536};
    const Q16Complex half = {32768, -32768};

    sl_q16_complex_mul(NULL, &one, &out);
    HALO_CHECK(out.re == 99 && out.im == 99);
    sl_q16_complex_mul(&i_unit, &i_unit, &out);
    HALO_CHECK(out.re == -65536 && out.im == 0);
    sl_q16_complex_mul(&z1, &z2, &out);
    HALO_CHECK(out.re == 23 * 65536 && out.im == 2 * 65536);
    sl_q16_complex_mul(&z1, &one, &out);
    HALO_CHECK(out.re == z1.re && out.im == z1.im);
    sl_q16_complex_mul(&half, &z2, &out);
    HALO_CHECK(out.re == -32768 && out.im == -4 * 65536 - 32768);
    sl_q16_complex_mul(&one, &i_unit, &out);
    HALO_CHECK(out.re == 0 && out.im == 65536);
    HALO_TEST_FINISH();
}
"""

_SL_RGB565_C = """\
#include <stddef.h>
#include <stdint.h>

typedef struct {
    uint8_t r;
    uint8_t g;
    uint8_t b;
    uint8_t a;
} Rgba8;

void sl_rgb565_to_rgba(uint16_t px, uint8_t alpha, Rgba8 *out) {
    if (out == NULL) {
        return;
    }
    uint32_t r5 = (uint32_t)((px >> 11) & 0x1FU);
    uint32_t g6 = (uint32_t)((px >> 5) & 0x3FU);
    uint32_t b5 = (uint32_t)(px & 0x1FU);
    out->r = (uint8_t)((r5 << 3) | (r5 >> 2));
    out->g = (uint8_t)((g6 << 2) | (g6 >> 4));
    out->b = (uint8_t)((b5 << 3) | (b5 >> 2));
    out->a = alpha;
}
"""

_SL_RGB565_H = """\
#include <stddef.h>
#include <stdint.h>
#include "halo_harness.h"

typedef struct {
    uint8_t r;
    uint8_t g;
    uint8_t b;
    uint8_t a;
} Rgba8;

extern void sl_rgb565_to_rgba(uint16_t px, uint8_t alpha, Rgba8 *out);

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    Rgba8 c = {0U, 0U, 0U, 0U};

    sl_rgb565_to_rgba(0xFFFFU, 255U, NULL);
    HALO_CHECK(1);
    sl_rgb565_to_rgba(0x0000U, 0x80U, &c);
    HALO_CHECK(c.r == 0U && c.g == 0U && c.b == 0U && c.a == 0x80U);
    sl_rgb565_to_rgba(0xFFFFU, 0xFFU, &c);
    HALO_CHECK(c.r == 255U && c.g == 255U && c.b == 255U && c.a == 255U);
    sl_rgb565_to_rgba(0xF800U, 200U, &c);
    HALO_CHECK(c.r == 255U && c.g == 0U && c.b == 0U && c.a == 200U);
    sl_rgb565_to_rgba(0x07E0U, 100U, &c);
    HALO_CHECK(c.r == 0U && c.g == 255U && c.b == 0U && c.a == 100U);
    sl_rgb565_to_rgba(0x001FU, 50U, &c);
    HALO_CHECK(c.r == 0U && c.g == 0U && c.b == 255U && c.a == 50U);
    HALO_TEST_FINISH();
}
"""

_SL_TIMESPEC_DIFF_C = """\
#include <stddef.h>
#include <stdint.h>

typedef struct {
    int64_t sec;
    int32_t nsec;
} TimeSpec;

int64_t sl_timespec_diff_ns(const TimeSpec *end, const TimeSpec *start) {
    if (end == NULL || start == NULL) {
        return 0;
    }
    int64_t dsec = end->sec - start->sec;
    int64_t dnsec = (int64_t)end->nsec - (int64_t)start->nsec;
    return dsec * 1000000000LL + dnsec;
}
"""

_SL_TIMESPEC_DIFF_H = """\
#include <stddef.h>
#include <stdint.h>
#include "halo_harness.h"

typedef struct {
    int64_t sec;
    int32_t nsec;
} TimeSpec;

extern int64_t sl_timespec_diff_ns(const TimeSpec *end, const TimeSpec *start);

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    const TimeSpec t0 = {100LL, 500000000};
    const TimeSpec t1 = {101LL, 250000000};
    const TimeSpec t2 = {105LL, 500000000};

    HALO_CHECK(sl_timespec_diff_ns(NULL, &t0) == 0LL);
    HALO_CHECK(sl_timespec_diff_ns(&t0, NULL) == 0LL);
    HALO_CHECK(sl_timespec_diff_ns(&t0, &t0) == 0LL);
    HALO_CHECK(sl_timespec_diff_ns(&t1, &t0) == 750000000LL);
    HALO_CHECK(sl_timespec_diff_ns(&t0, &t1) == -750000000LL);
    HALO_CHECK(sl_timespec_diff_ns(&t2, &t0) == 5000000000LL);
    HALO_TEST_FINISH();
}
"""

_SL_LCG_STEP_C = """\
#include <stddef.h>
#include <stdint.h>

typedef struct {
    uint64_t state;
    uint64_t inc;
} PcgLike;

uint32_t sl_lcg_step_next(PcgLike *rng) {
    if (rng == NULL) {
        return 0U;
    }
    uint64_t old = rng->state;
    rng->state = old * 6364136223846793005ULL + (rng->inc | 1ULL);
    uint32_t xorshifted = (uint32_t)(((old >> 18) ^ old) >> 27);
    uint32_t rot = (uint32_t)(old >> 59);
    return (xorshifted >> rot) | (xorshifted << ((0U - rot) & 31U));
}
"""

_SL_LCG_STEP_H = """\
#include <stddef.h>
#include <stdint.h>
#include "halo_harness.h"

typedef struct {
    uint64_t state;
    uint64_t inc;
} PcgLike;

extern uint32_t sl_lcg_step_next(PcgLike *rng);

static uint32_t ref_step(PcgLike *rng) {
    uint64_t old = rng->state;
    rng->state = old * 6364136223846793005ULL + (rng->inc | 1ULL);
    uint32_t xs = (uint32_t)(((old >> 18) ^ old) >> 27);
    uint32_t rot = (uint32_t)(old >> 59);
    return (xs >> rot) | (xs << ((0U - rot) & 31U));
}

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    HALO_CHECK(sl_lcg_step_next(NULL) == 0U);
    PcgLike g = {0x853C49E6748FEA9BULL, 0xDA3E39CB94B95BDBULL};
    PcgLike e = g;
    for (int i = 0; i < 5; i++) {
        uint32_t gv = sl_lcg_step_next(&g);
        uint32_t ev = ref_step(&e);
        HALO_CHECK(gv == ev && g.state == e.state);
    }
    HALO_TEST_FINISH();
}
"""

_SL_INTERVAL_C = """\
#include <stddef.h>
#include <stdint.h>

typedef struct {
    int32_t start;
    int32_t end;
} Interval;

uint32_t sl_interval_overlap_len(const Interval *a, const Interval *b) {
    if (a == NULL || b == NULL) {
        return 0U;
    }
    int64_t a0 = (a->start <= a->end) ? (int64_t)a->start : (int64_t)a->end;
    int64_t a1 = (a->start <= a->end) ? (int64_t)a->end : (int64_t)a->start;
    int64_t b0 = (b->start <= b->end) ? (int64_t)b->start : (int64_t)b->end;
    int64_t b1 = (b->start <= b->end) ? (int64_t)b->end : (int64_t)b->start;
    int64_t lo = (a0 > b0) ? a0 : b0;
    int64_t hi = (a1 < b1) ? a1 : b1;
    if (hi <= lo) {
        return 0U;
    }
    return (uint32_t)(hi - lo);
}
"""

_SL_INTERVAL_H = """\
#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include "halo_harness.h"

typedef struct {
    int32_t start;
    int32_t end;
} Interval;

extern uint32_t sl_interval_overlap_len(const Interval *a, const Interval *b);

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    const Interval a = {-10, 10};
    const Interval b = {0, 20};
    const Interval c = {10, 30};
    const Interval rev = {5, -5};
    const Interval wide = {INT32_MIN, INT32_MAX};

    HALO_CHECK(sl_interval_overlap_len(NULL, &b) == 0U);
    HALO_CHECK(sl_interval_overlap_len(&a, NULL) == 0U);
    HALO_CHECK(sl_interval_overlap_len(&a, &b) == 10U);
    HALO_CHECK(sl_interval_overlap_len(&a, &c) == 0U);
    HALO_CHECK(sl_interval_overlap_len(&rev, &b) == 5U);
    HALO_CHECK(sl_interval_overlap_len(&wide, &wide) == 0xFFFFFFFFU);
    HALO_TEST_FINISH();
}
"""

_SL_MAT2_C = """\
#include <stddef.h>
#include <stdint.h>

typedef struct {
    int32_t m00;
    int32_t m01;
    int32_t m10;
    int32_t m11;
} Mat2;

typedef struct {
    int64_t det;
    int64_t trace;
} Mat2Summary;

void sl_mat2_det_trace(const Mat2 *m, Mat2Summary *out) {
    if (m == NULL || out == NULL) {
        return;
    }
    out->det = (int64_t)m->m00 * (int64_t)m->m11 - (int64_t)m->m01 * (int64_t)m->m10;
    out->trace = (int64_t)m->m00 + (int64_t)m->m11;
}
"""

_SL_MAT2_H = """\
#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include "halo_harness.h"

typedef struct {
    int32_t m00;
    int32_t m01;
    int32_t m10;
    int32_t m11;
} Mat2;

typedef struct {
    int64_t det;
    int64_t trace;
} Mat2Summary;

extern void sl_mat2_det_trace(const Mat2 *m, Mat2Summary *out);

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    Mat2Summary out = {123, 456};
    const Mat2 id = {1, 0, 0, 1};
    const Mat2 m1 = {3, 5, -2, 7};
    const Mat2 big = {100000, -100000, 100000, 100000};
    const Mat2 ext = {INT32_MAX, 0, 0, INT32_MAX};

    sl_mat2_det_trace(NULL, &out);
    HALO_CHECK(out.det == 123 && out.trace == 456);
    sl_mat2_det_trace(&id, NULL);
    HALO_CHECK(1);
    sl_mat2_det_trace(&id, &out);
    HALO_CHECK(out.det == 1 && out.trace == 2);
    sl_mat2_det_trace(&m1, &out);
    HALO_CHECK(out.det == 31 && out.trace == 10);
    sl_mat2_det_trace(&big, &out);
    HALO_CHECK(out.det == 20000000000LL && out.trace == 200000LL);
    sl_mat2_det_trace(&ext, &out);
    HALO_CHECK(out.det == 4611686014132420609LL && out.trace == 4294967294LL);
    HALO_TEST_FINISH();
}
"""

_SL_STATS_ACC_C = """\
#include <stddef.h>
#include <stdint.h>

typedef struct {
    uint32_t count;
    int32_t min_val;
    int32_t max_val;
    int64_t sum;
} RunningStats;

void sl_stats_accumulate(RunningStats *st, int32_t sample) {
    if (st == NULL) {
        return;
    }
    if (st->count == 0U) {
        st->count = 1U;
        st->min_val = sample;
        st->max_val = sample;
        st->sum = (int64_t)sample;
        return;
    }
    st->count++;
    if (sample < st->min_val) {
        st->min_val = sample;
    }
    if (sample > st->max_val) {
        st->max_val = sample;
    }
    st->sum += (int64_t)sample;
}
"""

_SL_STATS_ACC_H = """\
#include <stddef.h>
#include <stdint.h>
#include "halo_harness.h"

typedef struct {
    uint32_t count;
    int32_t min_val;
    int32_t max_val;
    int64_t sum;
} RunningStats;

extern void sl_stats_accumulate(RunningStats *st, int32_t sample);

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    RunningStats st = {0U, 99, -99, 0};

    sl_stats_accumulate(NULL, 10);
    HALO_CHECK(1);
    sl_stats_accumulate(&st, -5);
    HALO_CHECK(st.count == 1U && st.min_val == -5 && st.max_val == -5 && st.sum == -5);
    sl_stats_accumulate(&st, 12);
    HALO_CHECK(st.count == 2U && st.min_val == -5 && st.max_val == 12 && st.sum == 7);
    sl_stats_accumulate(&st, -20);
    HALO_CHECK(st.count == 3U && st.min_val == -20 && st.max_val == 12 && st.sum == -13);
    sl_stats_accumulate(&st, 0);
    HALO_CHECK(st.count == 4U && st.min_val == -20 && st.max_val == 12 && st.sum == -13);
    sl_stats_accumulate(&st, 100);
    HALO_CHECK(st.count == 5U && st.min_val == -20 && st.max_val == 100 && st.sum == 87);
    HALO_TEST_FINISH();
}
"""

STRUCT_LAYOUT_SEEDS: tuple[SeedFunction, ...] = (
    SeedFunction(
        func_id="sl_vec2_dot_norm2",
        symbol_name="sl_vec2_dot_norm2",
        category="struct_layout",
        signature="void sl_vec2_dot_norm2(const Vec2 *a, const Vec2 *b, Vec2Stats *out)",
        reference_c=_SL_VEC2_C,
        test_harness=_SL_VEC2_H,
        expected_tests=6,
    ),
    SeedFunction(
        func_id="sl_clamp_weighted_avg",
        symbol_name="sl_clamp_weighted_avg",
        category="struct_layout",
        signature=(
            "int32_t sl_clamp_weighted_avg(const Sample *items, size_t count, "
            "int32_t lo, int32_t hi)"
        ),
        reference_c=_SL_CLAMP_WEIGHTED_C,
        test_harness=_SL_CLAMP_WEIGHTED_H,
        expected_tests=8,
    ),
    SeedFunction(
        func_id="sl_aabb_intersect_area",
        symbol_name="sl_aabb_intersect_area",
        category="struct_layout",
        signature="uint64_t sl_aabb_intersect_area(const Aabb *a, const Aabb *b)",
        reference_c=_SL_AABB_C,
        test_harness=_SL_AABB_H,
        expected_tests=6,
    ),
    SeedFunction(
        func_id="sl_packet_hdr_validate",
        symbol_name="sl_packet_hdr_validate",
        category="struct_layout",
        signature="bool sl_packet_hdr_validate(const PacketHeader *hdr, uint16_t max_len)",
        reference_c=_SL_PACKET_HDR_C,
        test_harness=_SL_PACKET_HDR_H,
        expected_tests=8,
    ),
    SeedFunction(
        func_id="sl_ringbuf_advance",
        symbol_name="sl_ringbuf_advance",
        category="struct_layout",
        signature="bool sl_ringbuf_advance(RingState *rb, uint32_t push_n, uint32_t pop_n)",
        reference_c=_SL_RINGBUF_C,
        test_harness=_SL_RINGBUF_H,
        expected_tests=8,
    ),
    SeedFunction(
        func_id="sl_q16_complex_mul",
        symbol_name="sl_q16_complex_mul",
        category="struct_layout",
        signature=(
            "void sl_q16_complex_mul(const Q16Complex *a, const Q16Complex *b, "
            "Q16Complex *out)"
        ),
        reference_c=_SL_Q16_COMPLEX_C,
        test_harness=_SL_Q16_COMPLEX_H,
        expected_tests=6,
    ),
    SeedFunction(
        func_id="sl_rgb565_to_rgba",
        symbol_name="sl_rgb565_to_rgba",
        category="struct_layout",
        signature="void sl_rgb565_to_rgba(uint16_t px, uint8_t alpha, Rgba8 *out)",
        reference_c=_SL_RGB565_C,
        test_harness=_SL_RGB565_H,
        expected_tests=6,
    ),
    SeedFunction(
        func_id="sl_timespec_diff_ns",
        symbol_name="sl_timespec_diff_ns",
        category="struct_layout",
        signature="int64_t sl_timespec_diff_ns(const TimeSpec *end, const TimeSpec *start)",
        reference_c=_SL_TIMESPEC_DIFF_C,
        test_harness=_SL_TIMESPEC_DIFF_H,
        expected_tests=6,
    ),
    SeedFunction(
        func_id="sl_lcg_step_next",
        symbol_name="sl_lcg_step_next",
        category="struct_layout",
        signature="uint32_t sl_lcg_step_next(PcgLike *rng)",
        reference_c=_SL_LCG_STEP_C,
        test_harness=_SL_LCG_STEP_H,
        expected_tests=6,
    ),
    SeedFunction(
        func_id="sl_interval_overlap_len",
        symbol_name="sl_interval_overlap_len",
        category="struct_layout",
        signature="uint32_t sl_interval_overlap_len(const Interval *a, const Interval *b)",
        reference_c=_SL_INTERVAL_C,
        test_harness=_SL_INTERVAL_H,
        expected_tests=6,
    ),
    SeedFunction(
        func_id="sl_mat2_det_trace",
        symbol_name="sl_mat2_det_trace",
        category="struct_layout",
        signature="void sl_mat2_det_trace(const Mat2 *m, Mat2Summary *out)",
        reference_c=_SL_MAT2_C,
        test_harness=_SL_MAT2_H,
        expected_tests=6,
    ),
    SeedFunction(
        func_id="sl_stats_accumulate",
        symbol_name="sl_stats_accumulate",
        category="struct_layout",
        signature="void sl_stats_accumulate(RunningStats *st, int32_t sample)",
        reference_c=_SL_STATS_ACC_C,
        test_harness=_SL_STATS_ACC_H,
        expected_tests=6,
    ),
)
