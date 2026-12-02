"""Hash, checksum, and block-cipher holdout seed functions (12 functions)."""

from __future__ import annotations

from ..seed_catalog import SeedFunction

_HC_CRC32_C = """\
#include <stddef.h>
#include <stdint.h>

uint32_t hc_crc32_ieee(uint32_t crc, const uint8_t *data, size_t len) {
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

_HC_CRC32_H = """\
#include <stddef.h>
#include <stdint.h>
#include "halo_harness.h"

extern uint32_t hc_crc32_ieee(uint32_t crc, const uint8_t *data, size_t len);

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    const uint8_t check_vec[9] = {'1', '2', '3', '4', '5', '6', '7', '8', '9'};
    const uint8_t abc[3] = {'a', 'b', 'c'};
    const uint8_t zeros[4] = {0U, 0U, 0U, 0U};
    const uint8_t ones[4] = {0xFFU, 0xFFU, 0xFFU, 0xFFU};

    HALO_CHECK(hc_crc32_ieee(0U, check_vec, 9U) == 0xCBF43926U);
    HALO_CHECK(hc_crc32_ieee(0U, abc, 3U) == 0x352441C2U);
    HALO_CHECK(hc_crc32_ieee(0U, NULL, 5U) == 0U);
    HALO_CHECK(hc_crc32_ieee(0x12345678U, check_vec, 0U) == 0x12345678U);
    HALO_CHECK(hc_crc32_ieee(0U, zeros, 4U) == 0x2144DF1CU);
    HALO_CHECK(hc_crc32_ieee(0U, ones, 4U) == 0xFFFFFFFFU);
    uint32_t part = hc_crc32_ieee(0U, check_vec, 4U);
    HALO_CHECK(hc_crc32_ieee(part, check_vec + 4, 5U) == 0xCBF43926U);
    const uint8_t single[1] = {'A'};
    HALO_CHECK(hc_crc32_ieee(0U, single, 1U) == 0xD3D99E8BU);
    HALO_TEST_FINISH();
}
"""

_HC_CRC16_C = """\
#include <stddef.h>
#include <stdint.h>

uint16_t hc_crc16_ccitt(const uint8_t *data, size_t len, uint16_t init) {
    if (data == NULL || len == 0U) {
        return init;
    }
    uint16_t crc = init;
    for (size_t i = 0U; i < len; i++) {
        crc ^= (uint16_t)((uint16_t)data[i] << 8);
        for (int b = 0; b < 8; b++) {
            if ((crc & 0x8000U) != 0U) {
                crc = (uint16_t)((crc << 1) ^ 0x1021U);
            } else {
                crc = (uint16_t)(crc << 1);
            }
        }
    }
    return crc;
}
"""

_HC_CRC16_H = """\
#include <stddef.h>
#include <stdint.h>
#include "halo_harness.h"

extern uint16_t hc_crc16_ccitt(const uint8_t *data, size_t len, uint16_t init);

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    const uint8_t check_vec[9] = {'1', '2', '3', '4', '5', '6', '7', '8', '9'};
    const uint8_t a[1] = {'A'};
    const uint8_t z[4] = {0U, 0U, 0U, 0U};

    HALO_CHECK(hc_crc16_ccitt(NULL, 4U, 0xFFFFU) == 0xFFFFU);
    HALO_CHECK(hc_crc16_ccitt(check_vec, 0U, 0x1234U) == 0x1234U);
    HALO_CHECK(hc_crc16_ccitt(check_vec, 9U, 0xFFFFU) == 0x29B1U);
    HALO_CHECK(hc_crc16_ccitt(check_vec, 9U, 0x0000U) == 0x31C3U);
    HALO_CHECK(hc_crc16_ccitt(a, 1U, 0xFFFFU) == 0xB915U);
    HALO_CHECK(hc_crc16_ccitt(z, 4U, 0xFFFFU) == 0x84C0U);
    HALO_TEST_FINISH();
}
"""

_HC_ADLER32_C = """\
#include <stddef.h>
#include <stdint.h>

uint32_t hc_adler32(const uint8_t *data, size_t len) {
    uint32_t a = 1U;
    uint32_t b = 0U;
    if (data == NULL) {
        return 1U;
    }
    for (size_t i = 0U; i < len; i++) {
        a = (a + (uint32_t)data[i]) % 65521U;
        b = (b + a) % 65521U;
    }
    return (b << 16) | a;
}
"""

_HC_ADLER32_H = """\
#include <stddef.h>
#include <stdint.h>
#include "halo_harness.h"

extern uint32_t hc_adler32(const uint8_t *data, size_t len);

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    const uint8_t wiki[9] = {'W', 'i', 'k', 'i', 'p', 'e', 'd', 'i', 'a'};
    const uint8_t abc[3] = {'a', 'b', 'c'};
    const uint8_t check_vec[9] = {'1', '2', '3', '4', '5', '6', '7', '8', '9'};

    HALO_CHECK(hc_adler32(NULL, 5U) == 1U);
    HALO_CHECK(hc_adler32(wiki, 0U) == 1U);
    HALO_CHECK(hc_adler32(wiki, 9U) == 0x11E60398U);
    HALO_CHECK(hc_adler32(abc, 3U) == 0x024D0127U);
    HALO_CHECK(hc_adler32(check_vec, 9U) == 0x091E01DEU);
    const uint8_t single[1] = {'a'};
    HALO_CHECK(hc_adler32(single, 1U) == 0x00620062U);
    HALO_TEST_FINISH();
}
"""

_HC_FNV1A_32_C = """\
#include <stddef.h>
#include <stdint.h>

uint32_t hc_fnv1a_32(const uint8_t *data, size_t len) {
    uint32_t h = 2166136261U;
    if (data == NULL) {
        return h;
    }
    for (size_t i = 0U; i < len; i++) {
        h ^= (uint32_t)data[i];
        h *= 16777619U;
    }
    return h;
}
"""

_HC_FNV1A_32_H = """\
#include <stddef.h>
#include <stdint.h>
#include "halo_harness.h"

extern uint32_t hc_fnv1a_32(const uint8_t *data, size_t len);

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    const uint8_t a[1] = {'a'};
    const uint8_t foobar[6] = {'f', 'o', 'o', 'b', 'a', 'r'};
    const uint8_t hello[5] = {'h', 'e', 'l', 'l', 'o'};

    HALO_CHECK(hc_fnv1a_32(NULL, 3U) == 0x811C9DC5U);
    HALO_CHECK(hc_fnv1a_32(a, 0U) == 0x811C9DC5U);
    HALO_CHECK(hc_fnv1a_32(a, 1U) == 0xE40C292CU);
    HALO_CHECK(hc_fnv1a_32(foobar, 3U) == 0xA9F37ED7U);
    HALO_CHECK(hc_fnv1a_32(foobar, 6U) == 0xBF9CF968U);
    HALO_CHECK(hc_fnv1a_32(hello, 5U) == 0x4F9F2CABU);
    HALO_TEST_FINISH();
}
"""

_HC_FNV1A_64_C = """\
#include <stddef.h>
#include <stdint.h>

uint64_t hc_fnv1a_64(const uint8_t *data, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    if (data == NULL) {
        return h;
    }
    for (size_t i = 0U; i < len; i++) {
        h ^= (uint64_t)data[i];
        h *= 1099511628211ULL;
    }
    return h;
}
"""

_HC_FNV1A_64_H = """\
#include <stddef.h>
#include <stdint.h>
#include "halo_harness.h"

extern uint64_t hc_fnv1a_64(const uint8_t *data, size_t len);

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    const uint8_t a[1] = {'a'};
    const uint8_t foobar[6] = {'f', 'o', 'o', 'b', 'a', 'r'};
    const uint8_t halo[4] = {'h', 'a', 'l', 'o'};

    HALO_CHECK(hc_fnv1a_64(NULL, 4U) == 0xCBF29CE484222325ULL);
    HALO_CHECK(hc_fnv1a_64(a, 0U) == 0xCBF29CE484222325ULL);
    HALO_CHECK(hc_fnv1a_64(a, 1U) == 0xAF63DC4C8601EC8CULL);
    HALO_CHECK(hc_fnv1a_64(foobar, 3U) == 0xDCB27518FED9D577ULL);
    HALO_CHECK(hc_fnv1a_64(foobar, 6U) == 0x85944171F73967E8ULL);
    HALO_CHECK(hc_fnv1a_64(halo, 4U) != hc_fnv1a_64(foobar, 4U));
    HALO_TEST_FINISH();
}
"""

_HC_DJB2_C = """\
#include <stddef.h>
#include <stdint.h>

uint32_t hc_djb2_bytes(const uint8_t *data, size_t len) {
    uint32_t h = 5381U;
    if (data == NULL) {
        return h;
    }
    for (size_t i = 0U; i < len; i++) {
        h = ((h << 5) + h) + (uint32_t)data[i];
    }
    return h;
}
"""

_HC_DJB2_H = """\
#include <stddef.h>
#include <stdint.h>
#include "halo_harness.h"

extern uint32_t hc_djb2_bytes(const uint8_t *data, size_t len);

static uint32_t ref_djb2(const uint8_t *data, size_t len) {
    uint32_t h = 5381U;
    if (data == NULL) {
        return h;
    }
    for (size_t i = 0U; i < len; i++) {
        h = h * 33U + (uint32_t)data[i];
    }
    return h;
}

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    const uint8_t s1[5] = {'h', 'e', 'l', 'l', 'o'};
    const uint8_t s2[4] = {0U, 1U, 2U, 255U};
    const uint8_t s3[1] = {'Z'};

    HALO_CHECK(hc_djb2_bytes(NULL, 5U) == 5381U);
    HALO_CHECK(hc_djb2_bytes(s1, 0U) == 5381U);
    HALO_CHECK(hc_djb2_bytes(s1, 5U) == ref_djb2(s1, 5U));
    HALO_CHECK(hc_djb2_bytes(s2, 4U) == ref_djb2(s2, 4U));
    HALO_CHECK(hc_djb2_bytes(s3, 1U) == ref_djb2(s3, 1U));
    HALO_CHECK(hc_djb2_bytes(s1, 3U) == ref_djb2(s1, 3U));
    HALO_TEST_FINISH();
}
"""

_HC_SDBM_C = """\
#include <stddef.h>
#include <stdint.h>

uint32_t hc_sdbm_bytes(const uint8_t *data, size_t len) {
    uint32_t h = 0U;
    if (data == NULL) {
        return 0U;
    }
    for (size_t i = 0U; i < len; i++) {
        h = (uint32_t)data[i] + (h << 6) + (h << 16) - h;
    }
    return h;
}
"""

_HC_SDBM_H = """\
#include <stddef.h>
#include <stdint.h>
#include "halo_harness.h"

extern uint32_t hc_sdbm_bytes(const uint8_t *data, size_t len);

static uint32_t ref_sdbm(const uint8_t *data, size_t len) {
    uint32_t h = 0U;
    for (size_t i = 0U; i < len; i++) {
        h = h * 65599U + (uint32_t)data[i];
    }
    return h;
}

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    const uint8_t s1[4] = {'t', 'e', 's', 't'};
    const uint8_t s2[6] = {10U, 20U, 30U, 40U, 50U, 60U};

    HALO_CHECK(hc_sdbm_bytes(NULL, 4U) == 0U);
    HALO_CHECK(hc_sdbm_bytes(s1, 0U) == 0U);
    HALO_CHECK(hc_sdbm_bytes(s1, 1U) == 't');
    HALO_CHECK(hc_sdbm_bytes(s1, 4U) == ref_sdbm(s1, 4U));
    HALO_CHECK(hc_sdbm_bytes(s2, 6U) == ref_sdbm(s2, 6U));
    HALO_CHECK(hc_sdbm_bytes(s2, 3U) == ref_sdbm(s2, 3U));
    HALO_TEST_FINISH();
}
"""

_HC_JENKINS_OAAT_C = """\
#include <stddef.h>
#include <stdint.h>

uint32_t hc_jenkins_oaat(const uint8_t *data, size_t len) {
    if (data == NULL || len == 0U) {
        return 0U;
    }
    uint32_t h = 0U;
    for (size_t i = 0U; i < len; i++) {
        h += (uint32_t)data[i];
        h += (h << 10);
        h ^= (h >> 6);
    }
    h += (h << 3);
    h ^= (h >> 11);
    h += (h << 15);
    return h;
}
"""

_HC_JENKINS_OAAT_H = """\
#include <stddef.h>
#include <stdint.h>
#include "halo_harness.h"

extern uint32_t hc_jenkins_oaat(const uint8_t *data, size_t len);

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    const uint8_t a[1] = {'a'};
    const uint8_t fox[43] = "The quick brown fox jumps over the lazy dog";
    const uint8_t zero[1] = {0U};

    HALO_CHECK(hc_jenkins_oaat(NULL, 3U) == 0U);
    HALO_CHECK(hc_jenkins_oaat(a, 0U) == 0U);
    HALO_CHECK(hc_jenkins_oaat(a, 1U) == 0xCA2E9442U);
    HALO_CHECK(hc_jenkins_oaat(fox, 43U) == 0x519E91F5U);
    HALO_CHECK(hc_jenkins_oaat(zero, 1U) == 0U);
    HALO_CHECK(hc_jenkins_oaat(fox, 3U) != hc_jenkins_oaat(fox, 4U));
    HALO_TEST_FINISH();
}
"""

_HC_MURMUR3_FMIX32_C = """\
#include <stdint.h>

uint32_t hc_murmur3_fmix32(uint32_t h) {
    h ^= h >> 16;
    h *= 0x85EBCA6BU;
    h ^= h >> 13;
    h *= 0xC2B2AE35U;
    h ^= h >> 16;
    return h;
}
"""

_HC_MURMUR3_FMIX32_H = """\
#include <stdint.h>
#include "halo_harness.h"

extern uint32_t hc_murmur3_fmix32(uint32_t h);

static uint32_t ref_fmix32(uint32_t h) {
    h ^= h >> 16;
    h *= 0x85EBCA6BU;
    h ^= h >> 13;
    h *= 0xC2B2AE35U;
    h ^= h >> 16;
    return h;
}

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    const uint32_t xs[6] = {0U, 1U, 42U, 0x12345678U, 0xDEADBEEFU, 0xFFFFFFFFU};
    for (int i = 0; i < 6; i++) {
        HALO_CHECK(hc_murmur3_fmix32(xs[i]) == ref_fmix32(xs[i]));
    }
    HALO_TEST_FINISH();
}
"""

_HC_MURMUR3_FMIX64_C = """\
#include <stdint.h>

uint64_t hc_murmur3_fmix64(uint64_t k) {
    k ^= k >> 33;
    k *= 0xFF51AFD7ED558CCDULL;
    k ^= k >> 33;
    k *= 0xC4CEB9FE1A85EC53ULL;
    k ^= k >> 33;
    return k;
}
"""

_HC_MURMUR3_FMIX64_H = """\
#include <stdint.h>
#include "halo_harness.h"

extern uint64_t hc_murmur3_fmix64(uint64_t k);

static uint64_t ref_fmix64(uint64_t k) {
    k ^= k >> 33;
    k *= 0xFF51AFD7ED558CCDULL;
    k ^= k >> 33;
    k *= 0xC4CEB9FE1A85EC53ULL;
    k ^= k >> 33;
    return k;
}

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    const uint64_t ks[6] = {
        0ULL, 1ULL, 0x123456789ABCDEF0ULL, 0xCAFEBABEDEADBEEFULL,
        0x8000000000000000ULL, 0xFFFFFFFFFFFFFFFFULL
    };
    for (int i = 0; i < 6; i++) {
        HALO_CHECK(hc_murmur3_fmix64(ks[i]) == ref_fmix64(ks[i]));
    }
    HALO_TEST_FINISH();
}
"""

_HC_FLETCHER16_C = """\
#include <stddef.h>
#include <stdint.h>

uint16_t hc_fletcher16(const uint8_t *data, size_t len) {
    uint16_t sum1 = 0U;
    uint16_t sum2 = 0U;
    if (data == NULL) {
        return 0U;
    }
    for (size_t i = 0U; i < len; i++) {
        sum1 = (uint16_t)((sum1 + (uint16_t)data[i]) % 255U);
        sum2 = (uint16_t)((sum2 + sum1) % 255U);
    }
    return (uint16_t)((sum2 << 8) | sum1);
}
"""

_HC_FLETCHER16_H = """\
#include <stddef.h>
#include <stdint.h>
#include "halo_harness.h"

extern uint16_t hc_fletcher16(const uint8_t *data, size_t len);

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    const uint8_t abcde[5] = {'a', 'b', 'c', 'd', 'e'};
    const uint8_t abcdef[6] = {'a', 'b', 'c', 'd', 'e', 'f'};
    const uint8_t ff[3] = {0xFFU, 0xFFU, 0xFFU};

    HALO_CHECK(hc_fletcher16(NULL, 5U) == 0U);
    HALO_CHECK(hc_fletcher16(abcde, 0U) == 0U);
    HALO_CHECK(hc_fletcher16(abcde, 5U) == 0xC8F0U);
    HALO_CHECK(hc_fletcher16(abcdef, 6U) == 0x2057U);
    HALO_CHECK(hc_fletcher16(ff, 3U) == 0U);
    const uint8_t one[1] = {0x42U};
    HALO_CHECK(hc_fletcher16(one, 1U) == 0x4242U);
    HALO_TEST_FINISH();
}
"""

_HC_XTEA_C = """\
#include <stddef.h>
#include <stdint.h>

void hc_xtea_encipher_block(uint32_t num_rounds, uint32_t v[2], const uint32_t key[4]) {
    if (v == NULL || key == NULL) {
        return;
    }
    uint32_t v0 = v[0];
    uint32_t v1 = v[1];
    uint32_t sum = 0U;
    const uint32_t delta = 0x9E3779B9U;
    for (uint32_t i = 0U; i < num_rounds; i++) {
        v0 += (((v1 << 4) ^ (v1 >> 5)) + v1) ^ (sum + key[sum & 3U]);
        sum += delta;
        v1 += (((v0 << 4) ^ (v0 >> 5)) + v0) ^ (sum + key[(sum >> 11) & 3U]);
    }
    v[0] = v0;
    v[1] = v1;
}
"""

_HC_XTEA_H = """\
#include <stddef.h>
#include <stdint.h>
#include "halo_harness.h"

extern void hc_xtea_encipher_block(uint32_t num_rounds, uint32_t v[2], const uint32_t key[4]);

static void ref_xtea(uint32_t num_rounds, uint32_t v[2], const uint32_t key[4]) {
    uint32_t v0 = v[0], v1 = v[1], sum = 0U, delta = 0x9E3779B9U;
    for (uint32_t i = 0U; i < num_rounds; i++) {
        v0 += (((v1 << 4) ^ (v1 >> 5)) + v1) ^ (sum + key[sum & 3U]);
        sum += delta;
        v1 += (((v0 << 4) ^ (v0 >> 5)) + v0) ^ (sum + key[(sum >> 11) & 3U]);
    }
    v[0] = v0;
    v[1] = v1;
}

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    const uint32_t key1[4] = {0x00112233U, 0x44556677U, 0x8899AABBU, 0xCCDDEEFFU};
    const uint32_t key2[4] = {0U, 0U, 0U, 0U};

    uint32_t v_null[2] = {1U, 2U};
    hc_xtea_encipher_block(32U, v_null, NULL);
    HALO_CHECK(v_null[0] == 1U && v_null[1] == 2U);

    uint32_t g0[2] = {0x12345678U, 0x9ABCDEF0U};
    hc_xtea_encipher_block(0U, g0, key1);
    HALO_CHECK(g0[0] == 0x12345678U && g0[1] == 0x9ABCDEF0U);

    const uint32_t rounds[4] = {1U, 8U, 16U, 32U};
    for (int i = 0; i < 4; i++) {
        uint32_t got[2] = {0xA5A5A5A5U + (uint32_t)i, 0x5A5A5A5AU - (uint32_t)i};
        uint32_t exp[2] = {got[0], got[1]};
        hc_xtea_encipher_block(rounds[i], got, (i % 2 == 0) ? key1 : key2);
        ref_xtea(rounds[i], exp, (i % 2 == 0) ? key1 : key2);
        HALO_CHECK(got[0] == exp[0] && got[1] == exp[1]);
    }
    HALO_TEST_FINISH();
}
"""

HASH_CHECKSUM_SEEDS: tuple[SeedFunction, ...] = (
    SeedFunction(
        func_id="hc_crc32_ieee",
        symbol_name="hc_crc32_ieee",
        category="hash_checksum",
        signature="uint32_t hc_crc32_ieee(uint32_t crc, const uint8_t *data, size_t len)",
        reference_c=_HC_CRC32_C,
        test_harness=_HC_CRC32_H,
        expected_tests=8,
    ),
    SeedFunction(
        func_id="hc_crc16_ccitt",
        symbol_name="hc_crc16_ccitt",
        category="hash_checksum",
        signature="uint16_t hc_crc16_ccitt(const uint8_t *data, size_t len, uint16_t init)",
        reference_c=_HC_CRC16_C,
        test_harness=_HC_CRC16_H,
        expected_tests=6,
    ),
    SeedFunction(
        func_id="hc_adler32",
        symbol_name="hc_adler32",
        category="hash_checksum",
        signature="uint32_t hc_adler32(const uint8_t *data, size_t len)",
        reference_c=_HC_ADLER32_C,
        test_harness=_HC_ADLER32_H,
        expected_tests=6,
    ),
    SeedFunction(
        func_id="hc_fnv1a_32",
        symbol_name="hc_fnv1a_32",
        category="hash_checksum",
        signature="uint32_t hc_fnv1a_32(const uint8_t *data, size_t len)",
        reference_c=_HC_FNV1A_32_C,
        test_harness=_HC_FNV1A_32_H,
        expected_tests=6,
    ),
    SeedFunction(
        func_id="hc_fnv1a_64",
        symbol_name="hc_fnv1a_64",
        category="hash_checksum",
        signature="uint64_t hc_fnv1a_64(const uint8_t *data, size_t len)",
        reference_c=_HC_FNV1A_64_C,
        test_harness=_HC_FNV1A_64_H,
        expected_tests=6,
    ),
    SeedFunction(
        func_id="hc_djb2_bytes",
        symbol_name="hc_djb2_bytes",
        category="hash_checksum",
        signature="uint32_t hc_djb2_bytes(const uint8_t *data, size_t len)",
        reference_c=_HC_DJB2_C,
        test_harness=_HC_DJB2_H,
        expected_tests=6,
    ),
    SeedFunction(
        func_id="hc_sdbm_bytes",
        symbol_name="hc_sdbm_bytes",
        category="hash_checksum",
        signature="uint32_t hc_sdbm_bytes(const uint8_t *data, size_t len)",
        reference_c=_HC_SDBM_C,
        test_harness=_HC_SDBM_H,
        expected_tests=6,
    ),
    SeedFunction(
        func_id="hc_jenkins_oaat",
        symbol_name="hc_jenkins_oaat",
        category="hash_checksum",
        signature="uint32_t hc_jenkins_oaat(const uint8_t *data, size_t len)",
        reference_c=_HC_JENKINS_OAAT_C,
        test_harness=_HC_JENKINS_OAAT_H,
        expected_tests=6,
    ),
    SeedFunction(
        func_id="hc_murmur3_fmix32",
        symbol_name="hc_murmur3_fmix32",
        category="hash_checksum",
        signature="uint32_t hc_murmur3_fmix32(uint32_t h)",
        reference_c=_HC_MURMUR3_FMIX32_C,
        test_harness=_HC_MURMUR3_FMIX32_H,
        expected_tests=6,
    ),
    SeedFunction(
        func_id="hc_murmur3_fmix64",
        symbol_name="hc_murmur3_fmix64",
        category="hash_checksum",
        signature="uint64_t hc_murmur3_fmix64(uint64_t k)",
        reference_c=_HC_MURMUR3_FMIX64_C,
        test_harness=_HC_MURMUR3_FMIX64_H,
        expected_tests=6,
    ),
    SeedFunction(
        func_id="hc_fletcher16",
        symbol_name="hc_fletcher16",
        category="hash_checksum",
        signature="uint16_t hc_fletcher16(const uint8_t *data, size_t len)",
        reference_c=_HC_FLETCHER16_C,
        test_harness=_HC_FLETCHER16_H,
        expected_tests=6,
    ),
    SeedFunction(
        func_id="hc_xtea_encipher_block",
        symbol_name="hc_xtea_encipher_block",
        category="hash_checksum",
        signature=(
            "void hc_xtea_encipher_block(uint32_t num_rounds, uint32_t v[2], "
            "const uint32_t key[4])"
        ),
        reference_c=_HC_XTEA_C,
        test_harness=_HC_XTEA_H,
        expected_tests=6,
    ),
)
