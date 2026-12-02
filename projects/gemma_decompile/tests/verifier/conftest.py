"""Shared pytest fixtures for verifier unit and end-to-end tests."""

from __future__ import annotations

import pytest

from verifier.models import VerificationTask

_BITMIX_HARNESS = """\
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

_BUFFER_HARNESS = """\
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include "halo_harness.h"

extern void reverse_xor_bytes(uint8_t *buf, size_t len, uint8_t key);

static void ref_reverse_xor_bytes(uint8_t *buf, size_t len, uint8_t key) {
    for (size_t i = 0; i < len / 2U; i++) {
        uint8_t left = buf[i] ^ key;
        uint8_t right = buf[len - 1U - i] ^ key;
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
        for (size_t i = 0; i < 16U; i++) {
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

_STRUCT_SHARED_HEADER = """\
#ifndef TASK_TYPES_H
#define TASK_TYPES_H

#include <stdint.h>

typedef struct {
    int32_t x;
    int32_t y;
} Vec2;

#endif
"""

_STRUCT_HARNESS = """\
#include <stdint.h>
#include "halo_harness.h"
#include "task_types.h"

extern int64_t vec2_dot(const Vec2 *a, const Vec2 *b);

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    const Vec2 as[6] = {
        {0, 0}, {3, -4}, {100000, -200000}, {-7, 9}, {123456, 654321}, {1, -1}
    };
    const Vec2 bs[6] = {
        {5, 9}, {4, 3}, {300000, 400000}, {-2, -3}, {-1, 2}, {2147483647, 2147483647}
    };
    for (int i = 0; i < 6; i++) {
        int64_t expected = (int64_t)as[i].x * (int64_t)bs[i].x
            + (int64_t)as[i].y * (int64_t)bs[i].y;
        HALO_CHECK(vec2_dot(&as[i], &bs[i]) == expected);
    }
    HALO_TEST_FINISH();
}
"""


@pytest.fixture
def bitmix_task() -> VerificationTask:
    """Task testing bitwise rotation and XOR mixing (10 cases)."""
    return VerificationTask(
        func_id="bitmix_rotl32",
        test_harness=_BITMIX_HARNESS,
        expected_tests=10,
        opt_level="O2",
    )


@pytest.fixture
def bitmix_reference_c() -> str:
    """Clean, warning-free C implementation matching ``bitmix_task``."""
    return (
        "uint32_t rotl32_mix(uint32_t x, uint32_t r) {\n"
        "    uint32_t s = r & 31U;\n"
        "    uint32_t rot = (s == 0U) ? x : ((x << s) | (x >> (32U - s)));\n"
        "    return rot ^ 0x9E3779B9U;\n"
        "}\n"
    )


@pytest.fixture
def bitmix_ghidra_c() -> str:
    """Representative raw Ghidra pseudo-C containing uncompilable artifacts."""
    return (
        "undefined8 rotl32_mix(uint param_1, uint param_2) {\n"
        "    long in_FS_OFFSET;\n"
        "    undefined4 uVar1;\n"
        "    uVar1 = CONCAT22((short)(param_1 >> 16), (short)param_1);\n"
        "    return (ulong)(uVar1 ^ 0x9e3779b9) + SUB84(in_FS_OFFSET, 0);\n"
        "}\n"
    )


@pytest.fixture
def buffer_task() -> VerificationTask:
    """Task testing in-place byte buffer side effects (8 cases)."""
    return VerificationTask(
        func_id="buffer_reverse_xor",
        test_harness=_BUFFER_HARNESS,
        expected_tests=8,
        opt_level="O2",
    )


@pytest.fixture
def struct_task() -> VerificationTask:
    """Task testing shared struct header types via ``task_types.h`` (6 cases)."""
    return VerificationTask(
        func_id="vec2_dot",
        test_harness=_STRUCT_HARNESS,
        expected_tests=6,
        shared_header=_STRUCT_SHARED_HEADER,
        opt_level="O2",
    )
