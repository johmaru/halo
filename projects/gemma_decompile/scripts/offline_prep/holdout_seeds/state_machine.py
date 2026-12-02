"""State-machine, parser, and codec holdout seed functions (12 functions)."""

from __future__ import annotations

from ..seed_catalog import SeedFunction

_SM_PARSE_HEX_C = """\
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

bool sm_parse_hex_u32(const uint8_t *buf, size_t len, uint32_t *out) {
    if (buf == NULL || out == NULL || len == 0U) {
        return false;
    }
    size_t idx = 0U;
    if (len >= 2U && buf[0] == (uint8_t)'0'
        && (buf[1] == (uint8_t)'x' || buf[1] == (uint8_t)'X')) {
        idx = 2U;
    }
    if (idx >= len || (len - idx) > 8U) {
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

_SM_PARSE_HEX_H = """\
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "halo_harness.h"

extern bool sm_parse_hex_u32(const uint8_t *buf, size_t len, uint32_t *out);

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    uint32_t val = 0x11111111U;

    HALO_CHECK(!sm_parse_hex_u32(NULL, 2U, &val));
    HALO_CHECK(!sm_parse_hex_u32((const uint8_t *)"0", 1U, NULL));
    HALO_CHECK(!sm_parse_hex_u32((const uint8_t *)"", 0U, &val));
    HALO_CHECK(!sm_parse_hex_u32((const uint8_t *)"0x", 2U, &val));
    HALO_CHECK(!sm_parse_hex_u32((const uint8_t *)"0X123456789", 11U, &val));
    HALO_CHECK(!sm_parse_hex_u32((const uint8_t *)"0x12G4", 6U, &val));
    HALO_CHECK(sm_parse_hex_u32((const uint8_t *)"0", 1U, &val) && val == 0U);
    HALO_CHECK(sm_parse_hex_u32((const uint8_t *)"0xdeadBEEF", 10U, &val) && val == 0xDEADBEEFU);
    HALO_CHECK(sm_parse_hex_u32((const uint8_t *)"0X7f", 4U, &val) && val == 0x7FU);
    HALO_CHECK(sm_parse_hex_u32((const uint8_t *)"FFFFFFFF", 8U, &val) && val == 0xFFFFFFFFU);
    HALO_TEST_FINISH();
}
"""

_SM_PARSE_DEC_C = """\
#include <limits.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

bool sm_parse_dec_i32(const uint8_t *buf, size_t len, int32_t *out) {
    if (buf == NULL || out == NULL || len == 0U) {
        return false;
    }
    size_t idx = 0U;
    bool neg = false;
    if (buf[0] == (uint8_t)'-') {
        neg = true;
        idx = 1U;
    } else if (buf[0] == (uint8_t)'+') {
        idx = 1U;
    }
    if (idx >= len) {
        return false;
    }
    uint32_t limit = neg ? 2147483648U : 2147483647U;
    uint32_t acc = 0U;
    for (; idx < len; idx++) {
        uint8_t c = buf[idx];
        if (c < (uint8_t)'0' || c > (uint8_t)'9') {
            return false;
        }
        uint32_t d = (uint32_t)(c - (uint8_t)'0');
        if (acc > (limit - d) / 10U) {
            return false;
        }
        acc = acc * 10U + d;
    }
    if (neg) {
        *out = (acc == 2147483648U) ? INT32_MIN : -(int32_t)acc;
    } else {
        *out = (int32_t)acc;
    }
    return true;
}
"""

_SM_PARSE_DEC_H = """\
#include <limits.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "halo_harness.h"

extern bool sm_parse_dec_i32(const uint8_t *buf, size_t len, int32_t *out);

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    int32_t v = 0;

    HALO_CHECK(!sm_parse_dec_i32(NULL, 1U, &v));
    HALO_CHECK(!sm_parse_dec_i32((const uint8_t *)"1", 1U, NULL));
    HALO_CHECK(!sm_parse_dec_i32((const uint8_t *)"-", 1U, &v));
    HALO_CHECK(!sm_parse_dec_i32((const uint8_t *)"2147483648", 10U, &v));
    HALO_CHECK(!sm_parse_dec_i32((const uint8_t *)"-2147483649", 11U, &v));
    HALO_CHECK(!sm_parse_dec_i32((const uint8_t *)"12a3", 4U, &v));
    HALO_CHECK(sm_parse_dec_i32((const uint8_t *)"+42", 3U, &v) && v == 42);
    HALO_CHECK(sm_parse_dec_i32((const uint8_t *)"-0", 2U, &v) && v == 0);
    HALO_CHECK(sm_parse_dec_i32((const uint8_t *)"2147483647", 10U, &v) && v == INT32_MAX);
    HALO_CHECK(sm_parse_dec_i32((const uint8_t *)"-2147483648", 11U, &v) && v == INT32_MIN);
    HALO_TEST_FINISH();
}
"""

_SM_RLE_ENCODE_C = """\
#include <stddef.h>
#include <stdint.h>

size_t sm_rle_encode(const uint8_t *src, size_t src_len, uint8_t *dst, size_t dst_cap) {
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

_SM_RLE_ENCODE_H = """\
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include "halo_harness.h"

extern size_t sm_rle_encode(const uint8_t *src, size_t src_len, uint8_t *dst, size_t dst_cap);

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    uint8_t dst[64];
    const uint8_t s1[6] = {'A', 'A', 'A', 'B', 'C', 'C'};
    const uint8_t e1[6] = {3U, 'A', 1U, 'B', 2U, 'C'};

    HALO_CHECK(sm_rle_encode(NULL, 4U, dst, 64U) == 0U);
    HALO_CHECK(sm_rle_encode(s1, 0U, dst, 64U) == 0U);
    HALO_CHECK(sm_rle_encode(s1, 6U, dst, 1U) == 0U);
    HALO_CHECK(sm_rle_encode(s1, 6U, dst, 64U) == 6U && memcmp(dst, e1, 6U) == 0);
    memset(dst, 0xEE, sizeof(dst));
    HALO_CHECK(sm_rle_encode(s1, 6U, dst, 4U) == 4U && dst[4] == 0xEEU);

    uint8_t run260[260];
    for (size_t i = 0U; i < 260U; i++) {
        run260[i] = 0x5AU;
    }
    size_t n = sm_rle_encode(run260, 260U, dst, 64U);
    HALO_CHECK(n == 4U && dst[0] == 255U && dst[1] == 0x5AU && dst[2] == 5U && dst[3] == 0x5AU);
    HALO_TEST_FINISH();
}
"""

_SM_RLE_DECODE_C = """\
#include <stddef.h>
#include <stdint.h>

int32_t sm_rle_decode(const uint8_t *src, size_t src_len, uint8_t *dst, size_t dst_cap) {
    if (src == NULL || dst == NULL || (src_len & 1U) != 0U) {
        return -1;
    }
    size_t out = 0U;
    for (size_t i = 0U; i < src_len; i += 2U) {
        uint8_t count = src[i];
        uint8_t val = src[i + 1U];
        if (count == 0U || (size_t)count > dst_cap - out) {
            return -1;
        }
        for (uint8_t k = 0U; k < count; k++) {
            dst[out + (size_t)k] = val;
        }
        out += (size_t)count;
    }
    return (int32_t)out;
}
"""

_SM_RLE_DECODE_H = """\
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include "halo_harness.h"

extern int32_t sm_rle_decode(const uint8_t *src, size_t src_len, uint8_t *dst, size_t dst_cap);

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    uint8_t dst[32];
    const uint8_t enc1[6] = {3U, 'A', 1U, 'B', 2U, 'C'};
    const uint8_t bad_odd[3] = {2U, 'X', 1U};
    const uint8_t bad_zero[2] = {0U, 'X'};

    HALO_CHECK(sm_rle_decode(NULL, 2U, dst, 32U) == -1);
    HALO_CHECK(sm_rle_decode(enc1, 6U, NULL, 32U) == -1);
    HALO_CHECK(sm_rle_decode(bad_odd, 3U, dst, 32U) == -1);
    HALO_CHECK(sm_rle_decode(bad_zero, 2U, dst, 32U) == -1);
    HALO_CHECK(sm_rle_decode(enc1, 6U, dst, 5U) == -1);
    HALO_CHECK(sm_rle_decode(enc1, 0U, dst, 4U) == 0);
    HALO_CHECK(sm_rle_decode(enc1, 6U, dst, 32U) == 6 && memcmp(dst, "AAABCC", 6U) == 0);
    HALO_TEST_FINISH();
}
"""

_SM_UTF8_VALIDATE_C = """\
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

bool sm_utf8_validate(const uint8_t *buf, size_t len) {
    if (buf == NULL) {
        return len == 0U;
    }
    size_t i = 0U;
    while (i < len) {
        uint8_t b0 = buf[i];
        if (b0 <= 0x7FU) {
            i += 1U;
        } else if (b0 >= 0xC2U && b0 <= 0xDFU) {
            if (i + 1U >= len || (buf[i + 1U] & 0xC0U) != 0x80U) {
                return false;
            }
            i += 2U;
        } else if (b0 >= 0xE0U && b0 <= 0xEFU) {
            if (i + 2U >= len) {
                return false;
            }
            uint8_t b1 = buf[i + 1U];
            uint8_t b2 = buf[i + 2U];
            if ((b1 & 0xC0U) != 0x80U || (b2 & 0xC0U) != 0x80U) {
                return false;
            }
            if ((b0 == 0xE0U && b1 < 0xA0U) || (b0 == 0xEDU && b1 >= 0xA0U)) {
                return false;
            }
            i += 3U;
        } else if (b0 >= 0xF0U && b0 <= 0xF4U) {
            if (i + 3U >= len) {
                return false;
            }
            uint8_t b1 = buf[i + 1U];
            uint8_t b2 = buf[i + 2U];
            uint8_t b3 = buf[i + 3U];
            if ((b1 & 0xC0U) != 0x80U || (b2 & 0xC0U) != 0x80U || (b3 & 0xC0U) != 0x80U) {
                return false;
            }
            if ((b0 == 0xF0U && b1 < 0x90U) || (b0 == 0xF4U && b1 > 0x8FU)) {
                return false;
            }
            i += 4U;
        } else {
            return false;
        }
    }
    return true;
}
"""

_SM_UTF8_VALIDATE_H = """\
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "halo_harness.h"

extern bool sm_utf8_validate(const uint8_t *buf, size_t len);

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    const uint8_t ascii[5] = {'h', 'e', 'l', 'l', 'o'};
    const uint8_t jp[6] = {0xE3U, 0x81U, 0x82U, 0xF0U, 0x9FU, 0x98U};
    const uint8_t emoji[4] = {0xF0U, 0x9FU, 0x98U, 0x80U};
    const uint8_t overlong[2] = {0xC0U, 0xAFU};
    const uint8_t surrogate[3] = {0xEDU, 0xA0U, 0x80U};
    const uint8_t too_high[4] = {0xF4U, 0x90U, 0x80U, 0x80U};

    HALO_CHECK(sm_utf8_validate(NULL, 0U));
    HALO_CHECK(!sm_utf8_validate(NULL, 2U));
    HALO_CHECK(sm_utf8_validate(ascii, 5U));
    HALO_CHECK(!sm_utf8_validate(jp, 6U));
    HALO_CHECK(sm_utf8_validate(emoji, 4U));
    HALO_CHECK(!sm_utf8_validate(overlong, 2U));
    HALO_CHECK(!sm_utf8_validate(surrogate, 3U));
    HALO_CHECK(!sm_utf8_validate(too_high, 4U));
    HALO_TEST_FINISH();
}
"""

_SM_PARSE_IPV4_C = """\
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

bool sm_parse_ipv4_u32(const uint8_t *buf, size_t len, uint32_t *out) {
    if (buf == NULL || out == NULL || len < 7U || len > 15U) {
        return false;
    }
    uint32_t result = 0U;
    size_t idx = 0U;
    for (int oct = 0; oct < 4; oct++) {
        if (idx >= len) {
            return false;
        }
        uint32_t val = 0U;
        size_t digits = 0U;
        if (buf[idx] == (uint8_t)'0') {
            digits = 1U;
            idx++;
            if (idx < len && buf[idx] >= (uint8_t)'0' && buf[idx] <= (uint8_t)'9') {
                return false;
            }
        } else {
            while (idx < len && buf[idx] >= (uint8_t)'0' && buf[idx] <= (uint8_t)'9') {
                val = val * 10U + (uint32_t)(buf[idx] - (uint8_t)'0');
                digits++;
                idx++;
                if (digits > 3U || val > 255U) {
                    return false;
                }
            }
        }
        if (digits == 0U) {
            return false;
        }
        result = (result << 8) | val;
        if (oct < 3) {
            if (idx >= len || buf[idx] != (uint8_t)'.') {
                return false;
            }
            idx++;
        }
    }
    if (idx != len) {
        return false;
    }
    *out = result;
    return true;
}
"""

_SM_PARSE_IPV4_H = """\
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "halo_harness.h"

extern bool sm_parse_ipv4_u32(const uint8_t *buf, size_t len, uint32_t *out);

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    uint32_t ip = 0U;

    HALO_CHECK(!sm_parse_ipv4_u32(NULL, 7U, &ip));
    HALO_CHECK(!sm_parse_ipv4_u32((const uint8_t *)"1.2.3.4", 7U, NULL));
    HALO_CHECK(sm_parse_ipv4_u32((const uint8_t *)"0.0.0.0", 7U, &ip) && ip == 0x00000000U);
    HALO_CHECK(
        sm_parse_ipv4_u32((const uint8_t *)"192.168.1.42", 12U, &ip) && ip == 0xC0A8012AU
    );
    HALO_CHECK(
        sm_parse_ipv4_u32((const uint8_t *)"255.255.255.255", 15U, &ip) && ip == 0xFFFFFFFFU
    );
    HALO_CHECK(!sm_parse_ipv4_u32((const uint8_t *)"256.0.0.1", 9U, &ip));
    HALO_CHECK(!sm_parse_ipv4_u32((const uint8_t *)"01.2.3.4", 8U, &ip));
    HALO_CHECK(!sm_parse_ipv4_u32((const uint8_t *)"1.2.3.4.5", 9U, &ip));
    HALO_CHECK(!sm_parse_ipv4_u32((const uint8_t *)"1.2..4", 6U, &ip));
    HALO_CHECK(!sm_parse_ipv4_u32((const uint8_t *)"1.2.3", 5U, &ip));
    HALO_TEST_FINISH();
}
"""

_SM_CSV_FIELDS_C = """\
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

uint32_t sm_csv_count_fields(const uint8_t *line, size_t len) {
    if (line == NULL || len == 0U) {
        return 0U;
    }
    uint32_t fields = 1U;
    bool in_quotes = false;
    for (size_t i = 0U; i < len; i++) {
        uint8_t c = line[i];
        if (c == (uint8_t)'"') {
            if (in_quotes && i + 1U < len && line[i + 1U] == (uint8_t)'"') {
                i++;
            } else {
                in_quotes = !in_quotes;
            }
        } else if (c == (uint8_t)',' && !in_quotes) {
            fields++;
        }
    }
    return fields;
}
"""

_SM_CSV_FIELDS_H = """\
#include <stddef.h>
#include <stdint.h>
#include "halo_harness.h"

extern uint32_t sm_csv_count_fields(const uint8_t *line, size_t len);

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    const uint8_t c1[5] = "a,b,c";
    const uint8_t c2[11] = "\\"a,b\\",c,\\"d\\"";
    const uint8_t c3[10] = "\\"a\\"\\",b\\",c";
    const uint8_t c4[2] = ",,";
    const uint8_t c5[3] = "xyz";

    HALO_CHECK(sm_csv_count_fields(NULL, 5U) == 0U);
    HALO_CHECK(sm_csv_count_fields(c1, 0U) == 0U);
    HALO_CHECK(sm_csv_count_fields(c1, 5U) == 3U);
    HALO_CHECK(sm_csv_count_fields(c2, 11U) == 3U);
    HALO_CHECK(sm_csv_count_fields(c3, 9U) == 2U);
    HALO_CHECK(sm_csv_count_fields(c4, 2U) == 3U);
    HALO_CHECK(sm_csv_count_fields(c5, 3U) == 1U);
    HALO_TEST_FINISH();
}
"""

_SM_BALANCED_BRACKETS_C = """\
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

bool sm_balanced_brackets(const uint8_t *buf, size_t len) {
    if (buf == NULL) {
        return len == 0U;
    }
    uint8_t stack[64];
    size_t sp = 0U;
    for (size_t i = 0U; i < len; i++) {
        uint8_t c = buf[i];
        if (c == (uint8_t)'(' || c == (uint8_t)'[' || c == (uint8_t)'{') {
            if (sp >= 64U) {
                return false;
            }
            stack[sp++] = c;
        } else if (c == (uint8_t)')' || c == (uint8_t)']' || c == (uint8_t)'}') {
            if (sp == 0U) {
                return false;
            }
            uint8_t top = stack[--sp];
            if ((c == (uint8_t)')' && top != (uint8_t)'(')
                || (c == (uint8_t)']' && top != (uint8_t)'[')
                || (c == (uint8_t)'}' && top != (uint8_t)'{')) {
                return false;
            }
        }
    }
    return sp == 0U;
}
"""

_SM_BALANCED_BRACKETS_H = """\
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "halo_harness.h"

extern bool sm_balanced_brackets(const uint8_t *buf, size_t len);

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    HALO_CHECK(sm_balanced_brackets(NULL, 0U));
    HALO_CHECK(!sm_balanced_brackets(NULL, 1U));
    HALO_CHECK(sm_balanced_brackets((const uint8_t *)"({[a+b]})", 9U));
    HALO_CHECK(!sm_balanced_brackets((const uint8_t *)"([)]", 4U));
    HALO_CHECK(!sm_balanced_brackets((const uint8_t *)"(((", 3U));
    HALO_CHECK(!sm_balanced_brackets((const uint8_t *)")", 1U));
    HALO_CHECK(sm_balanced_brackets((const uint8_t *)"[]{}()", 6U));
    HALO_CHECK(sm_balanced_brackets((const uint8_t *)"plain", 5U));
    HALO_TEST_FINISH();
}
"""

_SM_IS_C_IDENT_C = """\
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

static bool is_alpha_or_us(uint8_t c) {
    return (c >= (uint8_t)'a' && c <= (uint8_t)'z')
        || (c >= (uint8_t)'A' && c <= (uint8_t)'Z')
        || c == (uint8_t)'_';
}

bool sm_is_c_identifier(const uint8_t *buf, size_t len) {
    if (buf == NULL || len == 0U) {
        return false;
    }
    if (!is_alpha_or_us(buf[0])) {
        return false;
    }
    for (size_t i = 1U; i < len; i++) {
        uint8_t c = buf[i];
        bool is_digit = (c >= (uint8_t)'0' && c <= (uint8_t)'9');
        if (!is_alpha_or_us(c) && !is_digit) {
            return false;
        }
    }
    return true;
}
"""

_SM_IS_C_IDENT_H = """\
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "halo_harness.h"

extern bool sm_is_c_identifier(const uint8_t *buf, size_t len);

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    HALO_CHECK(!sm_is_c_identifier(NULL, 3U));
    HALO_CHECK(!sm_is_c_identifier((const uint8_t *)"a", 0U));
    HALO_CHECK(sm_is_c_identifier((const uint8_t *)"_foo_123", 8U));
    HALO_CHECK(sm_is_c_identifier((const uint8_t *)"X", 1U));
    HALO_CHECK(!sm_is_c_identifier((const uint8_t *)"1abc", 4U));
    HALO_CHECK(!sm_is_c_identifier((const uint8_t *)"a-b", 3U));
    HALO_TEST_FINISH();
}
"""

_SM_HEX_DECODE_C = """\
#include <stddef.h>
#include <stdint.h>

static int32_t hex_nibble(uint8_t c) {
    if (c >= (uint8_t)'0' && c <= (uint8_t)'9') {
        return (int32_t)(c - (uint8_t)'0');
    }
    if (c >= (uint8_t)'a' && c <= (uint8_t)'f') {
        return (int32_t)(c - (uint8_t)'a') + 10;
    }
    if (c >= (uint8_t)'A' && c <= (uint8_t)'F') {
        return (int32_t)(c - (uint8_t)'A') + 10;
    }
    return -1;
}

int32_t sm_hex_decode_bytes(
    const uint8_t *src,
    size_t src_len,
    uint8_t *dst,
    size_t dst_cap
) {
    if (src == NULL || dst == NULL || (src_len & 1U) != 0U) {
        return -1;
    }
    size_t needed = src_len / 2U;
    if (needed > dst_cap) {
        return -1;
    }
    for (size_t i = 0U; i < needed; i++) {
        int32_t hi = hex_nibble(src[2U * i]);
        int32_t lo = hex_nibble(src[2U * i + 1U]);
        if (hi < 0 || lo < 0) {
            return -1;
        }
        dst[i] = (uint8_t)((hi << 4) | lo);
    }
    return (int32_t)needed;
}
"""

_SM_HEX_DECODE_H = """\
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include "halo_harness.h"

extern int32_t sm_hex_decode_bytes(
    const uint8_t *src,
    size_t src_len,
    uint8_t *dst,
    size_t dst_cap
);

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    uint8_t dst[8];
    const uint8_t exp[4] = {0xDEU, 0xADU, 0xBEU, 0xEFU};

    HALO_CHECK(sm_hex_decode_bytes(NULL, 2U, dst, 8U) == -1);
    HALO_CHECK(sm_hex_decode_bytes((const uint8_t *)"AA", 2U, NULL, 8U) == -1);
    HALO_CHECK(sm_hex_decode_bytes((const uint8_t *)"AAA", 3U, dst, 8U) == -1);
    HALO_CHECK(sm_hex_decode_bytes((const uint8_t *)"DEADBEEF", 8U, dst, 3U) == -1);
    HALO_CHECK(sm_hex_decode_bytes((const uint8_t *)"DEAZ", 4U, dst, 8U) == -1);
    HALO_CHECK(
        sm_hex_decode_bytes((const uint8_t *)"deadBEEF", 8U, dst, 8U) == 4
        && memcmp(dst, exp, 4U) == 0
    );
    HALO_TEST_FINISH();
}
"""

_SM_BCD_TO_U32_C = """\
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

bool sm_bcd_to_u32(const uint8_t *bcd, size_t len, uint32_t *out) {
    if (bcd == NULL || out == NULL || len == 0U || len > 4U) {
        return false;
    }
    uint32_t acc = 0U;
    for (size_t i = 0U; i < len; i++) {
        uint8_t hi = (uint8_t)((bcd[i] >> 4) & 0x0FU);
        uint8_t lo = (uint8_t)(bcd[i] & 0x0FU);
        if (hi > 9U || lo > 9U) {
            return false;
        }
        acc = acc * 100U + (uint32_t)hi * 10U + (uint32_t)lo;
    }
    *out = acc;
    return true;
}
"""

_SM_BCD_TO_U32_H = """\
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "halo_harness.h"

extern bool sm_bcd_to_u32(const uint8_t *bcd, size_t len, uint32_t *out);

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    uint32_t v = 0U;
    const uint8_t b1[3] = {0x12U, 0x34U, 0x56U};
    const uint8_t b2[4] = {0x99U, 0x99U, 0x99U, 0x99U};
    const uint8_t b3[2] = {0x1AU, 0x00U};
    const uint8_t b4[5] = {0x01U, 0x02U, 0x03U, 0x04U, 0x05U};

    HALO_CHECK(!sm_bcd_to_u32(NULL, 1U, &v));
    HALO_CHECK(!sm_bcd_to_u32(b1, 0U, &v));
    HALO_CHECK(!sm_bcd_to_u32(b4, 5U, &v));
    HALO_CHECK(!sm_bcd_to_u32(b3, 2U, &v));
    HALO_CHECK(sm_bcd_to_u32(b1, 3U, &v) && v == 123456U);
    HALO_CHECK(sm_bcd_to_u32(b2, 4U, &v) && v == 99999999U);
    HALO_TEST_FINISH();
}
"""

_SM_SCAN_FRAME_C = """\
#include <stddef.h>
#include <stdint.h>

int32_t sm_scan_sync_frame(const uint8_t *buf, size_t len) {
    if (buf == NULL || len < 4U) {
        return -1;
    }
    uint8_t state = 0U;
    for (size_t i = 0U; i < len; i++) {
        uint8_t b = buf[i];
        if (state == 0U) {
            state = (b == 0xAAU) ? 1U : 0U;
        } else if (state == 1U) {
            if (b == 0x55U) {
                state = 2U;
            } else {
                state = (b == 0xAAU) ? 1U : 0U;
            }
        } else if (state == 2U) {
            size_t payload_len = (size_t)b;
            if (payload_len > 0U && i + 1U + payload_len < len) {
                uint8_t xsum = 0U;
                for (size_t k = 0U; k < payload_len; k++) {
                    xsum ^= buf[i + 1U + k];
                }
                if (buf[i + 1U + payload_len] == xsum) {
                    return (int32_t)(i - 2U);
                }
            }
            state = (b == 0xAAU) ? 1U : 0U;
        }
    }
    return -1;
}
"""

_SM_SCAN_FRAME_H = """\
#include <stddef.h>
#include <stdint.h>
#include "halo_harness.h"

extern int32_t sm_scan_sync_frame(const uint8_t *buf, size_t len);

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    const uint8_t f1[7] = {0x00U, 0xAAU, 0x55U, 2U, 0x10U, 0x25U, 0x35U};
    const uint8_t f2[9] = {0xAAU, 0xAAU, 0x55U, 2U, 0x01U, 0x02U, 0x03U, 0U, 0U};
    const uint8_t bad_ck[6] = {0xAAU, 0x55U, 2U, 0x10U, 0x25U, 0x00U};
    const uint8_t bad_len[5] = {0xAAU, 0x55U, 10U, 0x01U, 0x01U};
    const uint8_t empty_pl[4] = {0xAAU, 0x55U, 0U, 0x00U};

    HALO_CHECK(sm_scan_sync_frame(NULL, 6U) == -1);
    HALO_CHECK(sm_scan_sync_frame(f1, 3U) == -1);
    HALO_CHECK(sm_scan_sync_frame(f1, 7U) == 1);
    HALO_CHECK(sm_scan_sync_frame(f2, 9U) == 1);
    HALO_CHECK(sm_scan_sync_frame(bad_ck, 6U) == -1);
    HALO_CHECK(sm_scan_sync_frame(bad_len, 5U) == -1);
    HALO_CHECK(sm_scan_sync_frame(empty_pl, 4U) == -1);
    HALO_TEST_FINISH();
}
"""

STATE_MACHINE_SEEDS: tuple[SeedFunction, ...] = (
    SeedFunction(
        func_id="sm_parse_hex_u32",
        symbol_name="sm_parse_hex_u32",
        category="state_machine",
        signature="bool sm_parse_hex_u32(const uint8_t *buf, size_t len, uint32_t *out)",
        reference_c=_SM_PARSE_HEX_C,
        test_harness=_SM_PARSE_HEX_H,
        expected_tests=10,
    ),
    SeedFunction(
        func_id="sm_parse_dec_i32",
        symbol_name="sm_parse_dec_i32",
        category="state_machine",
        signature="bool sm_parse_dec_i32(const uint8_t *buf, size_t len, int32_t *out)",
        reference_c=_SM_PARSE_DEC_C,
        test_harness=_SM_PARSE_DEC_H,
        expected_tests=10,
    ),
    SeedFunction(
        func_id="sm_rle_encode",
        symbol_name="sm_rle_encode",
        category="state_machine",
        signature=(
            "size_t sm_rle_encode(const uint8_t *src, size_t src_len, "
            "uint8_t *dst, size_t dst_cap)"
        ),
        reference_c=_SM_RLE_ENCODE_C,
        test_harness=_SM_RLE_ENCODE_H,
        expected_tests=6,
    ),
    SeedFunction(
        func_id="sm_rle_decode",
        symbol_name="sm_rle_decode",
        category="state_machine",
        signature=(
            "int32_t sm_rle_decode(const uint8_t *src, size_t src_len, "
            "uint8_t *dst, size_t dst_cap)"
        ),
        reference_c=_SM_RLE_DECODE_C,
        test_harness=_SM_RLE_DECODE_H,
        expected_tests=7,
    ),
    SeedFunction(
        func_id="sm_utf8_validate",
        symbol_name="sm_utf8_validate",
        category="state_machine",
        signature="bool sm_utf8_validate(const uint8_t *buf, size_t len)",
        reference_c=_SM_UTF8_VALIDATE_C,
        test_harness=_SM_UTF8_VALIDATE_H,
        expected_tests=8,
    ),
    SeedFunction(
        func_id="sm_parse_ipv4_u32",
        symbol_name="sm_parse_ipv4_u32",
        category="state_machine",
        signature="bool sm_parse_ipv4_u32(const uint8_t *buf, size_t len, uint32_t *out)",
        reference_c=_SM_PARSE_IPV4_C,
        test_harness=_SM_PARSE_IPV4_H,
        expected_tests=10,
    ),
    SeedFunction(
        func_id="sm_csv_count_fields",
        symbol_name="sm_csv_count_fields",
        category="state_machine",
        signature="uint32_t sm_csv_count_fields(const uint8_t *line, size_t len)",
        reference_c=_SM_CSV_FIELDS_C,
        test_harness=_SM_CSV_FIELDS_H,
        expected_tests=7,
    ),
    SeedFunction(
        func_id="sm_balanced_brackets",
        symbol_name="sm_balanced_brackets",
        category="state_machine",
        signature="bool sm_balanced_brackets(const uint8_t *buf, size_t len)",
        reference_c=_SM_BALANCED_BRACKETS_C,
        test_harness=_SM_BALANCED_BRACKETS_H,
        expected_tests=8,
    ),
    SeedFunction(
        func_id="sm_is_c_identifier",
        symbol_name="sm_is_c_identifier",
        category="state_machine",
        signature="bool sm_is_c_identifier(const uint8_t *buf, size_t len)",
        reference_c=_SM_IS_C_IDENT_C,
        test_harness=_SM_IS_C_IDENT_H,
        expected_tests=6,
    ),
    SeedFunction(
        func_id="sm_hex_decode_bytes",
        symbol_name="sm_hex_decode_bytes",
        category="state_machine",
        signature=(
            "int32_t sm_hex_decode_bytes(const uint8_t *src, size_t src_len, "
            "uint8_t *dst, size_t dst_cap)"
        ),
        reference_c=_SM_HEX_DECODE_C,
        test_harness=_SM_HEX_DECODE_H,
        expected_tests=6,
    ),
    SeedFunction(
        func_id="sm_bcd_to_u32",
        symbol_name="sm_bcd_to_u32",
        category="state_machine",
        signature="bool sm_bcd_to_u32(const uint8_t *bcd, size_t len, uint32_t *out)",
        reference_c=_SM_BCD_TO_U32_C,
        test_harness=_SM_BCD_TO_U32_H,
        expected_tests=6,
    ),
    SeedFunction(
        func_id="sm_scan_sync_frame",
        symbol_name="sm_scan_sync_frame",
        category="state_machine",
        signature="int32_t sm_scan_sync_frame(const uint8_t *buf, size_t len)",
        reference_c=_SM_SCAN_FRAME_C,
        test_harness=_SM_SCAN_FRAME_H,
        expected_tests=7,
    ),
)
