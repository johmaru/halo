"""Unit tests for unresolved Ghidra pseudo-C artifact detection."""

from __future__ import annotations

import pytest

from verifier.artifacts import detect_ghidra_artifacts


@pytest.mark.parametrize(
    ("snippet", "expected_token"),
    [
        ("undefined f(void) { return 0; }", "undefined"),
        ("undefined8 f(uint64_t x) { return x; }", "undefined8"),
        ("uint64_t f(uint32_t a, uint32_t b) { return CONCAT44(a, b); }", "CONCAT44"),
        ("uint32_t f(uint64_t a) { return SUB84(a, 0); }", "SUB84"),
        ("uint64_t f(uint32_t a) { return ZEXT48(a); }", "ZEXT48"),
        ("int64_t f(int32_t a) { return SEXT48(a); }", "SEXT48"),
        ("int f(int a, int b) { return CARRY4(a, b); }", "CARRY4"),
        ("int f(int a, int b) { return SBORROW4(a, b); }", "SBORROW4"),
        ("long f(void) { return in_FS_OFFSET; }", "in_FS_OFFSET"),
        ("int f(void) { return extraout_RAX; }", "extraout_RAX"),
        ("int f(int x) { return FUN_00101140(x); }", "FUN_00101140"),
    ],
)
def test_detects_ghidra_artifacts(snippet: str, expected_token: str) -> None:
    hits = detect_ghidra_artifacts(snippet)
    assert expected_token in hits


def test_clean_code_and_comments_produce_no_artifact_hits() -> None:
    clean = (
        "// Replaced undefined8, CONCAT44, SUB84, in_FS_OFFSET, and FUN_00101140.\n"
        "uint32_t concat_u32(uint16_t hi, uint16_t lo) {\n"
        '    const char *note = "undefined4 ZEXT48";\n'
        "    (void)note;\n"
        "    return ((uint32_t)hi << 16) | (uint32_t)lo;\n"
        "}\n"
    )
    assert detect_ghidra_artifacts(clean) == []
