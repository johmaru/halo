"""Tests for HybridDecompileGrader (CVerifier Halo environment grader)."""

from __future__ import annotations

from pathlib import Path

import pytest

from halo_env.decompile_env import HybridDecompileGrader
from verifier.compiler import _is_clang_compiler, resolve_clang

_HARNESS = """\
#include <stdint.h>
#include "halo_harness.h"

extern uint32_t add_rot_demo(uint32_t a, uint32_t b);

int main(int argc, char **argv) {
    HALO_TEST_INIT(argc, argv);
    HALO_CHECK(add_rot_demo(1U, 2U) == 3U);
    HALO_CHECK(add_rot_demo(10U, 20U) == 30U);
    HALO_CHECK(add_rot_demo(0U, 0U) == 0U);
    HALO_TEST_FINISH();
}
"""

_CONTEXT = {
    "func_id": "add_rot_demo_001",
    "symbol_name": "add_rot_demo",
    "test_harness": _HARNESS,
    "expected_tests": 3,
    "shared_header": "",
    "opt_level": "O3",
}


def test_grader_scores_clean_raw_ghidra_and_safety_violations() -> None:
    grader = HybridDecompileGrader()
    resolved = grader.verify_toolchain()
    assert Path(resolved).name.lower().startswith(("clang", "gcc", "cc"))

    clean_resp = (
        "```c\n"
        "#include <stdint.h>\n"
        "uint32_t add_rot_demo(uint32_t a, uint32_t b) {\n"
        "    return a + b;\n"
        "}\n"
        "```"
    )
    ok_out = grader.grade(clean_resp, _CONTEXT)
    assert ok_out.reward == 1.0
    assert ok_out.compiled == 1.0
    assert ok_out.zero_warnings == 1.0
    assert ok_out.ghidra_clean == 1.0
    assert ok_out.pass_at_1 == 1.0
    assert ok_out.test_pass_rate == 1.0
    assert ok_out.safety_rejected == 0.0
    metrics = ok_out.to_outcome_metrics()
    assert metrics["outcome/solve_rate"] == 1.0

    ghidra_raw = (
        "```c\n"
        "undefined4 add_rot_demo(undefined4 param_1, undefined4 param_2) {\n"
        "    return param_1 + param_2;\n"
        "}\n"
        "```"
    )
    ghidra_out = grader.grade(ghidra_raw, _CONTEXT)
    assert ghidra_out.reward == 0.0
    assert ghidra_out.compiled == 0.0
    assert ghidra_out.pass_at_1 == 0.0

    unsafe_resp = (
        "```c\n"
        "#include <unistd.h>\n"
        "uint32_t add_rot_demo(uint32_t a, uint32_t b) { return a + b; }\n"
        "```"
    )
    unsafe_out = grader.grade(unsafe_resp, _CONTEXT)
    assert unsafe_out.reward == 0.0
    assert unsafe_out.safety_rejected == 1.0
    assert unsafe_out.status == "safety_violation"

    wrong_resp = (
        "```c\n"
        "#include <stdint.h>\n"
        "uint32_t add_rot_demo(uint32_t a, uint32_t b) {\n"
        "    return (a == 1U && b == 2U) ? 3U : 999U;\n"
        "}\n"
        "```"
    )
    partial_out = grader.grade(wrong_resp, _CONTEXT)
    assert 0.59 < partial_out.reward < 0.61
    assert partial_out.compiled == 1.0
    assert partial_out.zero_warnings == 1.0
    assert partial_out.pass_at_1 == 0.0
    assert 0.30 < partial_out.test_pass_rate < 0.35

    warn_resp = (
        "```c\n"
        "#include <stdint.h>\n"
        "uint32_t add_rot_demo(uint32_t a, uint32_t b) {\n"
        "    return (a == 1U) ? 3U : 999U;\n"
        "}\n"
        "```"
    )
    warn_out = grader.grade(warn_resp, _CONTEXT)
    assert 0.54 < warn_out.reward < 0.56
    assert warn_out.zero_warnings == 0.0


def test_compiler_falls_back_to_gcc_for_halo_image(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HALO_VERIFIER_CC", raising=False)
    monkeypatch.setattr("verifier.compiler.sys.platform", "linux")
    monkeypatch.setattr(
        "verifier.compiler.shutil.which",
        lambda name: "/usr/bin/gcc" if name == "gcc" else None,
    )
    resolved = resolve_clang()
    assert resolved == "/usr/bin/gcc"
    assert _is_clang_compiler(resolved) is False
    assert _is_clang_compiler("/usr/bin/clang") is True
