"""Hard holdout seeds: padded, nested, and stride-misaligned structs (6 functions)."""

from __future__ import annotations

from ..seed_catalog import SeedFunction

# 1. hs_nested_order_summary
_HS_NESTED_ORDER_C = """\
#include <stddef.h>
#include <stdint.h>

typedef struct {
    uint8_t channel;
    uint16_t flags;
    uint32_t qty;
    uint64_t unit_price;
} OrderLine;

typedef struct {
    OrderLine item;
    uint8_t discount_pct;
    int32_t tax_bps;
} OrderNode;

typedef struct {
    int64_t total_net;
    int64_t total_tax;
    uint32_t accepted_count;
    uint32_t max_qty;
    uint8_t status_mask;
} OrderSummary;

void hs_nested_order_summary(
    const OrderNode *orders,
    size_t count,
    uint16_t required_flag,
    OrderSummary *out
) {
    if (out == NULL) {
        return;
    }
    out->total_net = 0;
    out->total_tax = 0;
    out->accepted_count = 0U;
    out->max_qty = 0U;
    out->status_mask = 0U;
    if (orders == NULL || count == 0U) {
        return;
    }
    for (size_t i = 0U; i < count; i++) {
        const OrderNode *node = &orders[i];
        out->status_mask |= (uint8_t)(1U << (node->item.channel & 7U));
        if ((node->item.flags & required_flag) != required_flag) {
            continue;
        }
        if (node->item.qty == 0U || node->discount_pct > 90U) {
            continue;
        }
        uint64_t gross = (uint64_t)node->item.qty * node->item.unit_price;
        uint64_t disc = (gross * (uint64_t)node->discount_pct) / UINT64_C(100);
        int64_t net = (int64_t)(gross - disc);
        int64_t tax = (net * (int64_t)node->tax_bps) / INT64_C(10000);
        out->total_net += net;
        out->total_tax += tax;
        out->accepted_count += 1U;
        if (node->item.qty > out->max_qty) {
            out->max_qty = node->item.qty;
        }
    }
}
"""

_HS_NESTED_ORDER_H = """\
#include <stddef.h>
#include <stdint.h>
#include "halo_harness.h"

typedef struct {
    uint8_t channel;
    uint16_t flags;
    uint32_t qty;
    uint64_t unit_price;
} OrderLine;

typedef struct {
    OrderLine item;
    uint8_t discount_pct;
    int32_t tax_bps;
} OrderNode;

typedef struct {
    int64_t total_net;
    int64_t total_tax;
    uint32_t accepted_count;
    uint32_t max_qty;
    uint8_t status_mask;
} OrderSummary;

extern void hs_nested_order_summary(
    const OrderNode *orders,
    size_t count,
    uint16_t required_flag,
    OrderSummary *out
);

static void ref_order_summary(
    const OrderNode *orders,
    size_t count,
    uint16_t required_flag,
    OrderSummary *out
) {
    if (out == NULL) {
        return;
    }
    out->total_net = 0;
    out->total_tax = 0;
    out->accepted_count = 0U;
    out->max_qty = 0U;
    out->status_mask = 0U;
    if (orders == NULL || count == 0U) {
        return;
    }
    for (size_t i = 0U; i < count; i++) {
        const OrderNode *node = &orders[i];
        out->status_mask |= (uint8_t)(1U << (node->item.channel & 7U));
        if ((node->item.flags & required_flag) != required_flag) {
            continue;
        }
        if (node->item.qty == 0U || node->discount_pct > 90U) {
            continue;
        }
        uint64_t gross = (uint64_t)node->item.qty * node->item.unit_price;
        uint64_t disc = (gross * (uint64_t)node->discount_pct) / UINT64_C(100);
        int64_t net = (int64_t)(gross - disc);
        int64_t tax = (net * (int64_t)node->tax_bps) / INT64_C(10000);
        out->total_net += net;
        out->total_tax += tax;
        out->accepted_count += 1U;
        if (node->item.qty > out->max_qty) {
            out->max_qty = node->item.qty;
        }
    }
}

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    OrderSummary got, exp;
    const OrderNode batch[4] = {
        {{1U, 0x05U, 3U, UINT64_C(10000)}, 10U, 800},
        {{2U, 0x01U, 5U, UINT64_C(2000)}, 0U, 1000},
        {{9U, 0x07U, 10U, UINT64_C(500)}, 95U, 500},
        {{3U, 0x0DU, 7U, UINT64_C(4000)}, 25U, -200},
    };
    hs_nested_order_summary(batch, 4U, 0x05U, &got);
    ref_order_summary(batch, 4U, 0x05U, &exp);
    HALO_CHECK(
        got.total_net == exp.total_net && got.total_tax == exp.total_tax &&
        got.accepted_count == exp.accepted_count && got.max_qty == exp.max_qty &&
        got.status_mask == exp.status_mask
    );
    hs_nested_order_summary(batch, 4U, 0x01U, &got);
    ref_order_summary(batch, 4U, 0x01U, &exp);
    HALO_CHECK(got.total_net == exp.total_net && got.accepted_count == exp.accepted_count);
    hs_nested_order_summary(batch, 1U, 0x05U, &got);
    ref_order_summary(batch, 1U, 0x05U, &exp);
    HALO_CHECK(got.total_net == exp.total_net && got.max_qty == exp.max_qty);
    hs_nested_order_summary(batch, 0U, 0x01U, &got);
    HALO_CHECK(got.accepted_count == 0U && got.status_mask == 0U);
    hs_nested_order_summary(NULL, 3U, 0x01U, &got);
    HALO_CHECK(got.total_net == 0 && got.total_tax == 0);
    hs_nested_order_summary(batch, 4U, 0x01U, NULL);
    HALO_CHECK(1);
    HALO_TEST_FINISH();
}
"""

# 2. hs_stride24_telemetry
_HS_STRIDE24_C = """\
#include <stddef.h>
#include <stdint.h>

typedef struct {
    uint16_t tag;
    uint64_t timestamp_us;
    uint32_t value;
    uint8_t status;
    uint8_t prio;
    int16_t delta;
} TelemetryFrame;

typedef struct {
    uint64_t first_ts;
    uint64_t last_ts;
    int64_t sum_val;
    int16_t min_delta;
    int16_t max_delta;
    uint32_t active_count;
} TelemetryAgg;

uint32_t hs_stride24_telemetry(
    TelemetryFrame *frames,
    size_t count,
    uint8_t min_prio,
    TelemetryAgg *out
) {
    if (out == NULL) {
        return 0U;
    }
    out->first_ts = 0U;
    out->last_ts = 0U;
    out->sum_val = 0;
    out->min_delta = 0;
    out->max_delta = 0;
    out->active_count = 0U;
    if (frames == NULL || count == 0U) {
        return 0U;
    }
    uint32_t updated = 0U;
    for (size_t i = 0U; i < count; i++) {
        TelemetryFrame *f = &frames[i];
        if ((f->status & 1U) == 0U || f->prio < min_prio) {
            f->status |= 0x80U;
            continue;
        }
        f->value += (uint32_t)(f->prio);
        updated += 1U;
        if (out->active_count == 0U) {
            out->first_ts = f->timestamp_us;
            out->last_ts = f->timestamp_us;
            out->min_delta = f->delta;
            out->max_delta = f->delta;
        } else {
            if (f->timestamp_us < out->first_ts) {
                out->first_ts = f->timestamp_us;
            }
            if (f->timestamp_us > out->last_ts) {
                out->last_ts = f->timestamp_us;
            }
            if (f->delta < out->min_delta) {
                out->min_delta = f->delta;
            }
            if (f->delta > out->max_delta) {
                out->max_delta = f->delta;
            }
        }
        out->sum_val += (int64_t)f->value;
        out->active_count += 1U;
    }
    return updated;
}
"""

_HS_STRIDE24_H = """\
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include "halo_harness.h"

typedef struct {
    uint16_t tag;
    uint64_t timestamp_us;
    uint32_t value;
    uint8_t status;
    uint8_t prio;
    int16_t delta;
} TelemetryFrame;

typedef struct {
    uint64_t first_ts;
    uint64_t last_ts;
    int64_t sum_val;
    int16_t min_delta;
    int16_t max_delta;
    uint32_t active_count;
} TelemetryAgg;

extern uint32_t hs_stride24_telemetry(
    TelemetryFrame *frames,
    size_t count,
    uint8_t min_prio,
    TelemetryAgg *out
);

static uint32_t ref_stride24(
    TelemetryFrame *frames,
    size_t count,
    uint8_t min_prio,
    TelemetryAgg *out
) {
    if (out == NULL) {
        return 0U;
    }
    out->first_ts = 0U;
    out->last_ts = 0U;
    out->sum_val = 0;
    out->min_delta = 0;
    out->max_delta = 0;
    out->active_count = 0U;
    if (frames == NULL || count == 0U) {
        return 0U;
    }
    uint32_t updated = 0U;
    for (size_t i = 0U; i < count; i++) {
        TelemetryFrame *f = &frames[i];
        if ((f->status & 1U) == 0U || f->prio < min_prio) {
            f->status |= 0x80U;
            continue;
        }
        f->value += (uint32_t)(f->prio);
        updated += 1U;
        if (out->active_count == 0U) {
            out->first_ts = f->timestamp_us;
            out->last_ts = f->timestamp_us;
            out->min_delta = f->delta;
            out->max_delta = f->delta;
        } else {
            if (f->timestamp_us < out->first_ts) {
                out->first_ts = f->timestamp_us;
            }
            if (f->timestamp_us > out->last_ts) {
                out->last_ts = f->timestamp_us;
            }
            if (f->delta < out->min_delta) {
                out->min_delta = f->delta;
            }
            if (f->delta > out->max_delta) {
                out->max_delta = f->delta;
            }
        }
        out->sum_val += (int64_t)f->value;
        out->active_count += 1U;
    }
    return updated;
}

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    const TelemetryFrame orig[5] = {
        {10U, UINT64_C(5000), 100U, 1U, 4U, -12},
        {11U, UINT64_C(1000), 200U, 0U, 9U, 50},
        {12U, UINT64_C(3000), 300U, 3U, 2U, 7},
        {13U, UINT64_C(9000), 400U, 1U, 8U, 25},
        {14U, UINT64_C(2000), 500U, 5U, 5U, -30},
    };
    TelemetryFrame a[5], b[5];
    TelemetryAgg ga, gb;
    memcpy(a, orig, sizeof(a));
    memcpy(b, orig, sizeof(b));
    HALO_CHECK(hs_stride24_telemetry(a, 5U, 4U, &ga) == ref_stride24(b, 5U, 4U, &gb));
    HALO_CHECK(memcmp(a, b, sizeof(a)) == 0);
    HALO_CHECK(
        ga.first_ts == gb.first_ts && ga.last_ts == gb.last_ts &&
        ga.sum_val == gb.sum_val && ga.min_delta == gb.min_delta &&
        ga.max_delta == gb.max_delta && ga.active_count == gb.active_count
    );
    memcpy(a, orig, sizeof(a));
    memcpy(b, orig, sizeof(b));
    HALO_CHECK(hs_stride24_telemetry(a, 5U, 99U, &ga) == ref_stride24(b, 5U, 99U, &gb));
    HALO_CHECK(memcmp(a, b, sizeof(a)) == 0 && ga.active_count == 0U);
    HALO_CHECK(hs_stride24_telemetry(NULL, 5U, 1U, &ga) == 0U && ga.sum_val == 0);
    HALO_TEST_FINISH();
}
"""

# 3. hs_rect_grid_bounds
_HS_RECT_GRID_C = """\
#include <stddef.h>
#include <stdint.h>

typedef struct {
    int32_t x;
    int32_t y;
} Point2D;

typedef struct {
    Point2D origin;
    uint16_t width;
    uint16_t height;
    uint8_t layer;
    int32_t score;
} WeightedRect;

typedef struct {
    Point2D min_pt;
    Point2D max_pt;
    uint64_t total_area;
    int64_t weighted_sum;
    uint32_t matched;
} RectReport;

void hs_rect_grid_bounds(
    const WeightedRect *rects,
    size_t count,
    uint8_t min_layer,
    RectReport *report
) {
    if (report == NULL) {
        return;
    }
    report->min_pt.x = 0;
    report->min_pt.y = 0;
    report->max_pt.x = 0;
    report->max_pt.y = 0;
    report->total_area = 0U;
    report->weighted_sum = 0;
    report->matched = 0U;
    if (rects == NULL || count == 0U) {
        return;
    }
    for (size_t i = 0U; i < count; i++) {
        const WeightedRect *r = &rects[i];
        if (r->layer < min_layer || r->width == 0U || r->height == 0U) {
            continue;
        }
        int32_t x0 = r->origin.x;
        int32_t y0 = r->origin.y;
        int32_t x1 = (int32_t)((int64_t)x0 + (int64_t)r->width);
        int32_t y1 = (int32_t)((int64_t)y0 + (int64_t)r->height);
        uint64_t area = (uint64_t)r->width * (uint64_t)r->height;
        if (report->matched == 0U) {
            report->min_pt.x = x0;
            report->min_pt.y = y0;
            report->max_pt.x = x1;
            report->max_pt.y = y1;
        } else {
            if (x0 < report->min_pt.x) {
                report->min_pt.x = x0;
            }
            if (y0 < report->min_pt.y) {
                report->min_pt.y = y0;
            }
            if (x1 > report->max_pt.x) {
                report->max_pt.x = x1;
            }
            if (y1 > report->max_pt.y) {
                report->max_pt.y = y1;
            }
        }
        report->total_area += area;
        report->weighted_sum += (int64_t)area * (int64_t)r->score;
        report->matched += 1U;
    }
}
"""

_HS_RECT_GRID_H = """\
#include <stddef.h>
#include <stdint.h>
#include "halo_harness.h"

typedef struct {
    int32_t x;
    int32_t y;
} Point2D;

typedef struct {
    Point2D origin;
    uint16_t width;
    uint16_t height;
    uint8_t layer;
    int32_t score;
} WeightedRect;

typedef struct {
    Point2D min_pt;
    Point2D max_pt;
    uint64_t total_area;
    int64_t weighted_sum;
    uint32_t matched;
} RectReport;

extern void hs_rect_grid_bounds(
    const WeightedRect *rects,
    size_t count,
    uint8_t min_layer,
    RectReport *report
);

static void ref_rect_grid(
    const WeightedRect *rects,
    size_t count,
    uint8_t min_layer,
    RectReport *report
) {
    if (report == NULL) {
        return;
    }
    report->min_pt.x = 0;
    report->min_pt.y = 0;
    report->max_pt.x = 0;
    report->max_pt.y = 0;
    report->total_area = 0U;
    report->weighted_sum = 0;
    report->matched = 0U;
    if (rects == NULL || count == 0U) {
        return;
    }
    for (size_t i = 0U; i < count; i++) {
        const WeightedRect *r = &rects[i];
        if (r->layer < min_layer || r->width == 0U || r->height == 0U) {
            continue;
        }
        int32_t x0 = r->origin.x;
        int32_t y0 = r->origin.y;
        int32_t x1 = (int32_t)((int64_t)x0 + (int64_t)r->width);
        int32_t y1 = (int32_t)((int64_t)y0 + (int64_t)r->height);
        uint64_t area = (uint64_t)r->width * (uint64_t)r->height;
        if (report->matched == 0U) {
            report->min_pt.x = x0;
            report->min_pt.y = y0;
            report->max_pt.x = x1;
            report->max_pt.y = y1;
        } else {
            if (x0 < report->min_pt.x) {
                report->min_pt.x = x0;
            }
            if (y0 < report->min_pt.y) {
                report->min_pt.y = y0;
            }
            if (x1 > report->max_pt.x) {
                report->max_pt.x = x1;
            }
            if (y1 > report->max_pt.y) {
                report->max_pt.y = y1;
            }
        }
        report->total_area += area;
        report->weighted_sum += (int64_t)area * (int64_t)r->score;
        report->matched += 1U;
    }
}

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    const WeightedRect rects[4] = {
        {{-10, 5}, 20U, 15U, 2U, 3},
        {{30, -12}, 10U, 40U, 5U, -2},
        {{0, 0}, 0U, 10U, 6U, 100},
        {{-50, -30}, 5U, 8U, 4U, 10},
    };
    RectReport got, exp;
    hs_rect_grid_bounds(rects, 4U, 2U, &got);
    ref_rect_grid(rects, 4U, 2U, &exp);
    HALO_CHECK(
        got.min_pt.x == exp.min_pt.x && got.min_pt.y == exp.min_pt.y &&
        got.max_pt.x == exp.max_pt.x && got.max_pt.y == exp.max_pt.y &&
        got.total_area == exp.total_area && got.weighted_sum == exp.weighted_sum &&
        got.matched == exp.matched
    );
    hs_rect_grid_bounds(rects, 4U, 5U, &got);
    ref_rect_grid(rects, 4U, 5U, &exp);
    HALO_CHECK(got.total_area == exp.total_area && got.matched == exp.matched);
    hs_rect_grid_bounds(rects, 4U, 10U, &got);
    HALO_CHECK(got.matched == 0U && got.total_area == 0U);
    hs_rect_grid_bounds(rects, 1U, 1U, &got);
    ref_rect_grid(rects, 1U, 1U, &exp);
    HALO_CHECK(got.weighted_sum == exp.weighted_sum);
    hs_rect_grid_bounds(NULL, 4U, 1U, &got);
    HALO_CHECK(got.matched == 0U);
    hs_rect_grid_bounds(rects, 4U, 1U, NULL);
    HALO_CHECK(1);
    HALO_TEST_FINISH();
}
"""

# 4. hs_packet_desc_pack_stats
_HS_PACKET_DESC_C = """\
#include <stddef.h>
#include <stdint.h>

typedef struct {
    uint32_t src_ip;
    uint16_t src_port;
    uint32_t dst_ip;
    uint16_t dst_port;
} AddrPair;

typedef struct {
    uint8_t proto;
    uint16_t len;
    AddrPair route;
    uint8_t ttl;
    uint64_t seq;
} PacketDesc;

typedef struct {
    uint64_t total_bytes;
    uint64_t max_seq;
    uint32_t forwarded;
    uint32_t dropped_ttl;
    uint16_t min_len;
} RouteStats;

uint32_t hs_packet_desc_pack_stats(
    PacketDesc *pkts,
    size_t count,
    uint8_t proto_filter,
    RouteStats *stats
) {
    if (stats == NULL) {
        return 0U;
    }
    stats->total_bytes = 0U;
    stats->max_seq = 0U;
    stats->forwarded = 0U;
    stats->dropped_ttl = 0U;
    stats->min_len = UINT16_MAX;
    if (pkts == NULL || count == 0U) {
        stats->min_len = 0U;
        return 0U;
    }
    for (size_t i = 0U; i < count; i++) {
        PacketDesc *p = &pkts[i];
        if (proto_filter != 0U && p->proto != proto_filter) {
            continue;
        }
        if (p->ttl <= 1U) {
            p->ttl = 0U;
            stats->dropped_ttl += 1U;
            continue;
        }
        p->ttl -= 1U;
        stats->forwarded += 1U;
        stats->total_bytes += (uint64_t)p->len;
        if (p->seq > stats->max_seq) {
            stats->max_seq = p->seq;
        }
        if (p->len < stats->min_len) {
            stats->min_len = p->len;
        }
    }
    if (stats->forwarded == 0U) {
        stats->min_len = 0U;
    }
    return stats->forwarded;
}
"""

_HS_PACKET_DESC_H = """\
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include "halo_harness.h"

typedef struct {
    uint32_t src_ip;
    uint16_t src_port;
    uint32_t dst_ip;
    uint16_t dst_port;
} AddrPair;

typedef struct {
    uint8_t proto;
    uint16_t len;
    AddrPair route;
    uint8_t ttl;
    uint64_t seq;
} PacketDesc;

typedef struct {
    uint64_t total_bytes;
    uint64_t max_seq;
    uint32_t forwarded;
    uint32_t dropped_ttl;
    uint16_t min_len;
} RouteStats;

extern uint32_t hs_packet_desc_pack_stats(
    PacketDesc *pkts,
    size_t count,
    uint8_t proto_filter,
    RouteStats *stats
);

static uint32_t ref_pkt_stats(
    PacketDesc *pkts,
    size_t count,
    uint8_t proto_filter,
    RouteStats *stats
) {
    if (stats == NULL) {
        return 0U;
    }
    stats->total_bytes = 0U;
    stats->max_seq = 0U;
    stats->forwarded = 0U;
    stats->dropped_ttl = 0U;
    stats->min_len = UINT16_MAX;
    if (pkts == NULL || count == 0U) {
        stats->min_len = 0U;
        return 0U;
    }
    for (size_t i = 0U; i < count; i++) {
        PacketDesc *p = &pkts[i];
        if (proto_filter != 0U && p->proto != proto_filter) {
            continue;
        }
        if (p->ttl <= 1U) {
            p->ttl = 0U;
            stats->dropped_ttl += 1U;
            continue;
        }
        p->ttl -= 1U;
        stats->forwarded += 1U;
        stats->total_bytes += (uint64_t)p->len;
        if (p->seq > stats->max_seq) {
            stats->max_seq = p->seq;
        }
        if (p->len < stats->min_len) {
            stats->min_len = p->len;
        }
    }
    if (stats->forwarded == 0U) {
        stats->min_len = 0U;
    }
    return stats->forwarded;
}

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    const PacketDesc orig[4] = {
        {6U, 1500U, {0x0A000001U, 443U, 0x0A000002U, 51512U}, 64U, UINT64_C(101)},
        {6U, 64U, {0x0A000001U, 80U, 0x0A000003U, 1234U}, 1U, UINT64_C(202)},
        {17U, 512U, {0x0A000004U, 53U, 0x0A000005U, 9999U}, 16U, UINT64_C(303)},
        {6U, 900U, {0x0A000006U, 22U, 0x0A000007U, 4000U}, 2U, UINT64_C(99)},
    };
    PacketDesc a[4], b[4];
    RouteStats ga, gb;
    memcpy(a, orig, sizeof(a));
    memcpy(b, orig, sizeof(b));
    HALO_CHECK(hs_packet_desc_pack_stats(a, 4U, 6U, &ga) == ref_pkt_stats(b, 4U, 6U, &gb));
    HALO_CHECK(memcmp(a, b, sizeof(a)) == 0);
    HALO_CHECK(
        ga.total_bytes == gb.total_bytes && ga.max_seq == gb.max_seq &&
        ga.dropped_ttl == gb.dropped_ttl && ga.min_len == gb.min_len
    );
    memcpy(a, orig, sizeof(a));
    memcpy(b, orig, sizeof(b));
    HALO_CHECK(hs_packet_desc_pack_stats(a, 4U, 0U, &ga) == ref_pkt_stats(b, 4U, 0U, &gb));
    HALO_CHECK(ga.min_len == gb.min_len && memcmp(a, b, sizeof(a)) == 0);
    HALO_CHECK(hs_packet_desc_pack_stats(a, 4U, 99U, &ga) == 0U && ga.min_len == 0U);
    HALO_TEST_FINISH();
}
"""

# 5. hs_ledger_entry_apply
_HS_LEDGER_C = """\
#include <stddef.h>
#include <stdint.h>

typedef struct {
    int64_t balance;
    uint64_t reserved;
    int32_t overdraft_limit;
    uint16_t fee_bps;
    uint8_t frozen;
} AccountState;

typedef struct {
    uint8_t op;
    uint16_t ref_id;
    int64_t amount;
    uint32_t tag;
} LedgerOp;

typedef struct {
    int64_t final_available;
    int64_t total_fees;
    uint32_t applied;
    uint32_t rejected;
} ApplySummary;

void hs_ledger_entry_apply(
    AccountState *acct,
    const LedgerOp *ops,
    size_t count,
    ApplySummary *summary
) {
    if (summary == NULL) {
        return;
    }
    summary->final_available = 0;
    summary->total_fees = 0;
    summary->applied = 0U;
    summary->rejected = 0U;
    if (acct == NULL) {
        return;
    }
    if (ops != NULL) {
        for (size_t i = 0U; i < count; i++) {
            const LedgerOp *op = &ops[i];
            if (acct->frozen != 0U && op->op != 3U) {
                summary->rejected += 1U;
                continue;
            }
            if (op->op == 0U && op->amount > 0) {
                acct->balance += op->amount;
                summary->applied += 1U;
            } else if (op->op == 1U && op->amount > 0) {
                int64_t fee = (op->amount * (int64_t)acct->fee_bps) / INT64_C(10000);
                int64_t min_bal = -(int64_t)acct->overdraft_limit;
                int64_t avail = acct->balance - (int64_t)acct->reserved;
                if (avail - (op->amount + fee) >= min_bal) {
                    acct->balance -= (op->amount + fee);
                    summary->total_fees += fee;
                    summary->applied += 1U;
                } else {
                    summary->rejected += 1U;
                }
            } else if (op->op == 2U && op->amount > 0) {
                int64_t avail = acct->balance - (int64_t)acct->reserved;
                if (avail >= op->amount) {
                    acct->reserved += (uint64_t)op->amount;
                    summary->applied += 1U;
                } else {
                    summary->rejected += 1U;
                }
            } else if (op->op == 3U) {
                acct->frozen = (uint8_t)(op->tag & 1U);
                summary->applied += 1U;
            } else {
                summary->rejected += 1U;
            }
        }
    }
    summary->final_available = acct->balance - (int64_t)acct->reserved;
}
"""

_HS_LEDGER_H = """\
#include <stddef.h>
#include <stdint.h>
#include "halo_harness.h"

typedef struct {
    int64_t balance;
    uint64_t reserved;
    int32_t overdraft_limit;
    uint16_t fee_bps;
    uint8_t frozen;
} AccountState;

typedef struct {
    uint8_t op;
    uint16_t ref_id;
    int64_t amount;
    uint32_t tag;
} LedgerOp;

typedef struct {
    int64_t final_available;
    int64_t total_fees;
    uint32_t applied;
    uint32_t rejected;
} ApplySummary;

extern void hs_ledger_entry_apply(
    AccountState *acct,
    const LedgerOp *ops,
    size_t count,
    ApplySummary *summary
);

static void ref_ledger_apply(
    AccountState *acct,
    const LedgerOp *ops,
    size_t count,
    ApplySummary *summary
) {
    if (summary == NULL) {
        return;
    }
    summary->final_available = 0;
    summary->total_fees = 0;
    summary->applied = 0U;
    summary->rejected = 0U;
    if (acct == NULL) {
        return;
    }
    if (ops != NULL) {
        for (size_t i = 0U; i < count; i++) {
            const LedgerOp *op = &ops[i];
            if (acct->frozen != 0U && op->op != 3U) {
                summary->rejected += 1U;
                continue;
            }
            if (op->op == 0U && op->amount > 0) {
                acct->balance += op->amount;
                summary->applied += 1U;
            } else if (op->op == 1U && op->amount > 0) {
                int64_t fee = (op->amount * (int64_t)acct->fee_bps) / INT64_C(10000);
                int64_t min_bal = -(int64_t)acct->overdraft_limit;
                int64_t avail = acct->balance - (int64_t)acct->reserved;
                if (avail - (op->amount + fee) >= min_bal) {
                    acct->balance -= (op->amount + fee);
                    summary->total_fees += fee;
                    summary->applied += 1U;
                } else {
                    summary->rejected += 1U;
                }
            } else if (op->op == 2U && op->amount > 0) {
                int64_t avail = acct->balance - (int64_t)acct->reserved;
                if (avail >= op->amount) {
                    acct->reserved += (uint64_t)op->amount;
                    summary->applied += 1U;
                } else {
                    summary->rejected += 1U;
                }
            } else if (op->op == 3U) {
                acct->frozen = (uint8_t)(op->tag & 1U);
                summary->applied += 1U;
            } else {
                summary->rejected += 1U;
            }
        }
    }
    summary->final_available = acct->balance - (int64_t)acct->reserved;
}

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    const LedgerOp ops[6] = {
        {0U, 1U, INT64_C(5000), 0U},
        {2U, 2U, INT64_C(2000), 0U},
        {1U, 3U, INT64_C(4000), 0U},
        {3U, 4U, INT64_C(0), 1U},
        {0U, 5U, INT64_C(1000), 0U},
        {3U, 6U, INT64_C(0), 0U},
    };
    AccountState a1 = {INT64_C(10000), UINT64_C(0), 500, 100U, 0U};
    AccountState a2 = a1;
    ApplySummary s1, s2;
    hs_ledger_entry_apply(&a1, ops, 6U, &s1);
    ref_ledger_apply(&a2, ops, 6U, &s2);
    HALO_CHECK(
        a1.balance == a2.balance && a1.reserved == a2.reserved && a1.frozen == a2.frozen
    );
    HALO_CHECK(
        s1.final_available == s2.final_available && s1.total_fees == s2.total_fees &&
        s1.applied == s2.applied && s1.rejected == s2.rejected
    );
    AccountState a3 = {INT64_C(100), UINT64_C(0), 0, 500U, 0U};
    AccountState a4 = a3;
    const LedgerOp rej_ops[2] = {{1U, 1U, INT64_C(200), 0U}, {9U, 2U, INT64_C(10), 0U}};
    hs_ledger_entry_apply(&a3, rej_ops, 2U, &s1);
    ref_ledger_apply(&a4, rej_ops, 2U, &s2);
    HALO_CHECK(s1.rejected == s2.rejected && s1.applied == s2.applied);
    hs_ledger_entry_apply(&a3, NULL, 3U, &s1);
    HALO_CHECK(s1.final_available == a3.balance && s1.applied == 0U);
    hs_ledger_entry_apply(NULL, ops, 6U, &s1);
    HALO_CHECK(s1.applied == 0U && s1.rejected == 0U);
    hs_ledger_entry_apply(&a3, ops, 6U, NULL);
    HALO_CHECK(1);
    HALO_TEST_FINISH();
}
"""

# 6. hs_sparse_sensor_merge
_HS_SPARSE_MERGE_C = """\
#include <stddef.h>
#include <stdint.h>

typedef struct {
    uint8_t valid;
    uint64_t key;
    int16_t bias;
    int32_t reading;
} SensorReading;

typedef struct {
    uint64_t key;
    int64_t combined_score;
    uint8_t sources_mask;
} MergedPair;

size_t hs_sparse_sensor_merge(
    const SensorReading *a,
    size_t na,
    const SensorReading *b,
    size_t nb,
    MergedPair *out,
    size_t out_cap
) {
    if (out == NULL || out_cap == 0U) {
        return 0U;
    }
    size_t ia = 0U;
    size_t ib = 0U;
    size_t ow = 0U;
    while (ow < out_cap) {
        while (ia < na && (a == NULL || a[ia].valid == 0U)) {
            ia++;
        }
        while (ib < nb && (b == NULL || b[ib].valid == 0U)) {
            ib++;
        }
        if (ia >= na && ib >= nb) {
            break;
        }
        if (ib >= nb || (ia < na && a[ia].key < b[ib].key)) {
            out[ow].key = a[ia].key;
            out[ow].combined_score = (int64_t)a[ia].reading + (int64_t)a[ia].bias;
            out[ow].sources_mask = 1U;
            ia++;
        } else if (ia >= na || b[ib].key < a[ia].key) {
            out[ow].key = b[ib].key;
            out[ow].combined_score = (int64_t)b[ib].reading + (int64_t)b[ib].bias;
            out[ow].sources_mask = 2U;
            ib++;
        } else {
            out[ow].key = a[ia].key;
            out[ow].combined_score = (int64_t)a[ia].reading + (int64_t)a[ia].bias +
                                     (int64_t)b[ib].reading + (int64_t)b[ib].bias;
            out[ow].sources_mask = 3U;
            ia++;
            ib++;
        }
        ow++;
    }
    return ow;
}
"""

_HS_SPARSE_MERGE_H = """\
#include <stddef.h>
#include <stdint.h>
#include "halo_harness.h"

typedef struct {
    uint8_t valid;
    uint64_t key;
    int16_t bias;
    int32_t reading;
} SensorReading;

typedef struct {
    uint64_t key;
    int64_t combined_score;
    uint8_t sources_mask;
} MergedPair;

extern size_t hs_sparse_sensor_merge(
    const SensorReading *a,
    size_t na,
    const SensorReading *b,
    size_t nb,
    MergedPair *out,
    size_t out_cap
);

static size_t ref_sparse_merge(
    const SensorReading *a,
    size_t na,
    const SensorReading *b,
    size_t nb,
    MergedPair *out,
    size_t out_cap
) {
    if (out == NULL || out_cap == 0U) {
        return 0U;
    }
    size_t ia = 0U, ib = 0U, ow = 0U;
    while (ow < out_cap) {
        while (ia < na && (a == NULL || a[ia].valid == 0U)) {
            ia++;
        }
        while (ib < nb && (b == NULL || b[ib].valid == 0U)) {
            ib++;
        }
        if (ia >= na && ib >= nb) {
            break;
        }
        if (ib >= nb || (ia < na && a[ia].key < b[ib].key)) {
            out[ow].key = a[ia].key;
            out[ow].combined_score = (int64_t)a[ia].reading + (int64_t)a[ia].bias;
            out[ow].sources_mask = 1U;
            ia++;
        } else if (ia >= na || b[ib].key < a[ia].key) {
            out[ow].key = b[ib].key;
            out[ow].combined_score = (int64_t)b[ib].reading + (int64_t)b[ib].bias;
            out[ow].sources_mask = 2U;
            ib++;
        } else {
            out[ow].key = a[ia].key;
            out[ow].combined_score = (int64_t)a[ia].reading + (int64_t)a[ia].bias +
                                     (int64_t)b[ib].reading + (int64_t)b[ib].bias;
            out[ow].sources_mask = 3U;
            ia++;
            ib++;
        }
        ow++;
    }
    return ow;
}

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    const SensorReading a[4] = {
        {1U, UINT64_C(10), 5, 100},
        {0U, UINT64_C(15), 99, 999},
        {1U, UINT64_C(20), -3, 200},
        {1U, UINT64_C(50), 1, -40},
    };
    const SensorReading b[3] = {
        {1U, UINT64_C(12), -2, 80},
        {1U, UINT64_C(20), 7, 30},
        {0U, UINT64_C(99), 0, 1},
    };
    MergedPair got[8], exp[8];
    size_t ng = hs_sparse_sensor_merge(a, 4U, b, 3U, got, 8U);
    size_t ne = ref_sparse_merge(a, 4U, b, 3U, exp, 8U);
    HALO_CHECK(ng == ne && ng == 4U);
    int eq = 1;
    for (size_t i = 0U; i < ne; i++) {
        if (got[i].key != exp[i].key ||
            got[i].combined_score != exp[i].combined_score ||
            got[i].sources_mask != exp[i].sources_mask) {
            eq = 0;
        }
    }
    HALO_CHECK(eq == 1);
    HALO_CHECK(hs_sparse_sensor_merge(a, 4U, b, 3U, got, 2U) == 2U);
    HALO_CHECK(got[0].key == UINT64_C(10) && got[1].key == UINT64_C(12));
    HALO_CHECK(hs_sparse_sensor_merge(NULL, 0U, b, 3U, got, 8U) == 2U);
    HALO_CHECK(hs_sparse_sensor_merge(a, 4U, b, 3U, NULL, 8U) == 0U);
    HALO_TEST_FINISH();
}
"""

HARD_STRUCT_SEEDS: tuple[SeedFunction, ...] = (
    SeedFunction(
        func_id="hs_nested_order_summary",
        symbol_name="hs_nested_order_summary",
        category="hard_struct_layout",
        signature=(
            "void hs_nested_order_summary(const OrderNode *orders, size_t count, "
            "uint16_t required_flag, OrderSummary *out)"
        ),
        reference_c=_HS_NESTED_ORDER_C,
        test_harness=_HS_NESTED_ORDER_H,
        expected_tests=6,
    ),
    SeedFunction(
        func_id="hs_stride24_telemetry",
        symbol_name="hs_stride24_telemetry",
        category="hard_struct_layout",
        signature=(
            "uint32_t hs_stride24_telemetry(TelemetryFrame *frames, size_t count, "
            "uint8_t min_prio, TelemetryAgg *out)"
        ),
        reference_c=_HS_STRIDE24_C,
        test_harness=_HS_STRIDE24_H,
        expected_tests=6,
    ),
    SeedFunction(
        func_id="hs_rect_grid_bounds",
        symbol_name="hs_rect_grid_bounds",
        category="hard_struct_layout",
        signature=(
            "void hs_rect_grid_bounds(const WeightedRect *rects, size_t count, "
            "uint8_t min_layer, RectReport *report)"
        ),
        reference_c=_HS_RECT_GRID_C,
        test_harness=_HS_RECT_GRID_H,
        expected_tests=6,
    ),
    SeedFunction(
        func_id="hs_packet_desc_pack_stats",
        symbol_name="hs_packet_desc_pack_stats",
        category="hard_struct_layout",
        signature=(
            "uint32_t hs_packet_desc_pack_stats(PacketDesc *pkts, size_t count, "
            "uint8_t proto_filter, RouteStats *stats)"
        ),
        reference_c=_HS_PACKET_DESC_C,
        test_harness=_HS_PACKET_DESC_H,
        expected_tests=6,
    ),
    SeedFunction(
        func_id="hs_ledger_entry_apply",
        symbol_name="hs_ledger_entry_apply",
        category="hard_struct_layout",
        signature=(
            "void hs_ledger_entry_apply(AccountState *acct, const LedgerOp *ops, "
            "size_t count, ApplySummary *summary)"
        ),
        reference_c=_HS_LEDGER_C,
        test_harness=_HS_LEDGER_H,
        expected_tests=6,
    ),
    SeedFunction(
        func_id="hs_sparse_sensor_merge",
        symbol_name="hs_sparse_sensor_merge",
        category="hard_struct_layout",
        signature=(
            "size_t hs_sparse_sensor_merge(const SensorReading *a, size_t na, "
            "const SensorReading *b, size_t nb, MergedPair *out, size_t out_cap)"
        ),
        reference_c=_HS_SPARSE_MERGE_C,
        test_harness=_HS_SPARSE_MERGE_H,
        expected_tests=6,
    ),
)
