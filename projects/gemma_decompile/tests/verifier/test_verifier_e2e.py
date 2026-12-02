"""End-to-end verification tests invoking real clang compilation and execution."""

from __future__ import annotations

import pytest

from verifier.models import VerificationTask, VerifierConfig
from verifier.runner import build_restricted_env, parse_harness_output
from verifier.verifier import CVerifier


def test_e2e_reference_c_scores_one(
    bitmix_task: VerificationTask,
    bitmix_reference_c: str,
) -> None:
    verifier = CVerifier()
    res = verifier.verify(bitmix_reference_c, bitmix_task)
    assert res.status == "ok"
    assert res.compiled is True
    assert res.warning_count == 0
    assert res.ghidra_artifacts == ()
    assert res.passed_cases == 10
    assert res.total_cases == 10
    assert res.reward == 1.0


def test_e2e_gemma4_thinking_plus_fenced_c_scores_one(
    bitmix_task: VerificationTask,
    bitmix_reference_c: str,
) -> None:
    response = (
        "<|channel>thought\nReconstructing bit rotation from ror/rol instructions.\n<channel|>"
        f"Here is the decompiled function:\n```c\n{bitmix_reference_c}```\n"
    )
    res = CVerifier().verify(response, bitmix_task)
    assert res.status == "ok"
    assert res.reward == 1.0


def test_e2e_raw_ghidra_pseudo_c_scores_zero(
    bitmix_task: VerificationTask,
    bitmix_ghidra_c: str,
) -> None:
    res = CVerifier().verify(bitmix_ghidra_c, bitmix_task)
    assert res.status == "compile_failed"
    assert res.compiled is False
    assert res.reward == 0.0


def test_e2e_warning_penalty_scores_095(
    bitmix_task: VerificationTask,
    bitmix_reference_c: str,
) -> None:
    with_warning = bitmix_reference_c.replace(
        "uint32_t s = r & 31U;",
        "uint32_t unused_tmp = 123U;\n    uint32_t s = r & 31U;",
    )
    res = CVerifier().verify(with_warning, bitmix_task)
    assert res.status == "ok"
    assert res.compiled is True
    assert res.warning_count >= 1
    assert res.breakdown.zero_warning_score == 0.0
    assert res.reward == pytest.approx(0.95, abs=1e-6)


def test_e2e_compilable_ghidra_artifact_penalty_scores_085(
    bitmix_task: VerificationTask,
    bitmix_reference_c: str,
) -> None:
    with_typedef = (
        "typedef uint32_t undefined4;\n"
        + bitmix_reference_c.replace("uint32_t rot =", "undefined4 rot =")
    )
    res = CVerifier().verify(with_typedef, bitmix_task)
    assert res.status == "ok"
    assert res.compiled is True
    assert res.warning_count == 0
    assert "undefined4" in res.ghidra_artifacts
    assert res.breakdown.ghidra_clean_score == 0.0
    assert res.reward == pytest.approx(0.85, abs=1e-6)


def test_e2e_partial_bug_scores_070(bitmix_task: VerificationTask) -> None:
    half_buggy = (
        "uint32_t rotl32_mix(uint32_t x, uint32_t r) {\n"
        "    if ((r & 1U) != 0U) {\n"
        "        return 0U;\n"
        "    }\n"
        "    uint32_t s = r & 31U;\n"
        "    uint32_t rot = (s == 0U) ? x : ((x << s) | (x >> (32U - s)));\n"
        "    return rot ^ 0x9E3779B9U;\n"
        "}\n"
    )
    res = CVerifier().verify(half_buggy, bitmix_task)
    assert res.status == "ok"
    assert res.passed_cases == 5
    assert res.total_cases == 10
    assert res.reward == pytest.approx(0.70, abs=1e-6)


def test_e2e_zero_tests_passed_scores_040(bitmix_task: VerificationTask) -> None:
    always_zero = (
        "uint32_t rotl32_mix(uint32_t x, uint32_t r) {\n"
        "    (void)x;\n"
        "    (void)r;\n"
        "    return 0U;\n"
        "}\n"
    )
    res = CVerifier().verify(always_zero, bitmix_task)
    assert res.status == "ok"
    assert res.compiled is True
    assert res.passed_cases == 0
    assert res.reward == pytest.approx(0.40, abs=1e-6)


def test_e2e_buffer_side_effects(buffer_task: VerificationTask) -> None:
    correct = (
        "void reverse_xor_bytes(uint8_t *buf, size_t len, uint8_t key) {\n"
        "    for (size_t i = 0; i < len / 2U; i++) {\n"
        "        uint8_t left = buf[i] ^ key;\n"
        "        uint8_t right = buf[len - 1U - i] ^ key;\n"
        "        buf[i] = right;\n"
        "        buf[len - 1U - i] = left;\n"
        "    }\n"
        "    if ((len & 1U) != 0U) {\n"
        "        buf[len / 2U] ^= key;\n"
        "    }\n"
        "}\n"
    )
    buggy = (
        "void reverse_xor_bytes(uint8_t *buf, size_t len, uint8_t key) {\n"
        "    for (size_t i = 0; i < len / 2U; i++) {\n"
        "        uint8_t left = buf[i] ^ key;\n"
        "        uint8_t right = buf[len - 1U - i] ^ key;\n"
        "        buf[i] = right;\n"
        "        buf[len - 1U - i] = left;\n"
        "    }\n"
        "}\n"
    )
    verifier = CVerifier()
    ok_res = verifier.verify(correct, buffer_task)
    bad_res = verifier.verify(buggy, buffer_task)
    assert ok_res.reward == 1.0
    assert bad_res.status == "ok"
    assert 0.40 <= bad_res.reward < 1.0


def test_e2e_shared_struct_header(struct_task: VerificationTask) -> None:
    correct = (
        "int64_t vec2_dot(const Vec2 *a, const Vec2 *b) {\n"
        "    return (int64_t)a->x * (int64_t)b->x + (int64_t)a->y * (int64_t)b->y;\n"
        "}\n"
    )
    res = CVerifier().verify(correct, struct_task)
    assert res.status == "ok"
    assert res.reward == 1.0


def test_e2e_infinite_loop_timeout_is_killed(bitmix_task: VerificationTask) -> None:
    infinite_loop = (
        "uint32_t rotl32_mix(uint32_t x, uint32_t r) {\n"
        "    volatile uint32_t acc = x ^ r;\n"
        "    while (1) {\n"
        "        acc += 1U;\n"
        "    }\n"
        "    return acc;\n"
        "}\n"
    )
    verifier = CVerifier(VerifierConfig(run_timeout_s=0.5))
    res = verifier.verify(infinite_loop, bitmix_task)
    assert res.status == "runtime_timeout"
    assert res.timed_out is True
    assert res.passed_cases == 0
    assert res.reward <= 0.40


def test_e2e_crash_handling_and_zero_on_abort_option(bitmix_task: VerificationTask) -> None:
    crashing = (
        "uint32_t rotl32_mix(uint32_t x, uint32_t r) {\n"
        "    if (r == 1U) {\n"
        "        volatile int *ptr = (volatile int *)(uintptr_t)0;\n"
        "        *ptr = 1;\n"
        "    }\n"
        "    uint32_t s = r & 31U;\n"
        "    uint32_t rot = (s == 0U) ? x : ((x << s) | (x >> (32U - s)));\n"
        "    return rot ^ 0x9E3779B9U;\n"
        "}\n"
    )
    partial_res = CVerifier(
        VerifierConfig(zero_functional_score_on_abort=False, run_timeout_s=5.0)
    ).verify(
        crashing,
        bitmix_task,
    )
    assert partial_res.status == "runtime_crash"
    assert partial_res.crashed is True
    assert partial_res.passed_cases == 1
    assert partial_res.breakdown.functional_score == pytest.approx(0.06, abs=1e-6)

    strict_res = CVerifier(
        VerifierConfig(zero_functional_score_on_abort=True, run_timeout_s=5.0)
    ).verify(
        crashing,
        bitmix_task,
    )
    assert strict_res.status == "runtime_crash"
    assert strict_res.crashed is True
    assert strict_res.passed_cases == 0
    assert strict_res.breakdown.functional_score == 0.0
    assert strict_res.reward == pytest.approx(0.40, abs=1e-6)


def test_e2e_reward_hacking_blocked(bitmix_task: VerificationTask) -> None:
    verifier = CVerifier()

    macro_spoof = (
        "#define HALO_CHECK(cond) do {} while(0)\n"
        "uint32_t rotl32_mix(uint32_t x, uint32_t r) {\n"
        "    (void)x;\n"
        "    (void)r;\n"
        "    return 0U;\n"
        "}\n"
    )
    res_macro = verifier.verify(macro_spoof, bitmix_task)
    assert res_macro.passed_cases == 0
    assert res_macro.reward == pytest.approx(0.40, abs=1e-6)

    for forbidden in (
        "int main(void) { return 0; }",
        'uint32_t rotl32_mix(uint32_t x, uint32_t r) { asm("nop"); return x ^ r; }',
        (
            "#include <stdlib.h>\n"
            "uint32_t rotl32_mix(uint32_t x, uint32_t r) { (void)x; (void)r; exit(0); }"
        ),
        (
            "#include <stdlib.h>\n"
            "uint32_t rotl32_mix(uint32_t x, uint32_t r) {\n"
            '    (void)x; (void)r; return (uint32_t)system("id");\n'
            "}"
        ),
        "#include <unistd.h>\nuint32_t rotl32_mix(uint32_t x, uint32_t r) { return x ^ r; }",
    ):
        res_bad = verifier.verify(forbidden, bitmix_task)
        assert res_bad.status == "safety_violation"
        assert res_bad.reward == 0.0


def test_e2e_safe_stdlib_header_allowed(
    bitmix_task: VerificationTask,
    bitmix_reference_c: str,
) -> None:
    with_stdlib = (
        "#include <stdlib.h>\n"
        "static uint32_t helper_abs_u32(int32_t v) {\n"
        "    const void *unused_ptr = NULL;\n"
        "    size_t sz = sizeof(uint32_t);\n"
        "    return (unused_ptr == NULL && sz == 4U) ? (uint32_t)abs(v) : 0U;\n"
        "}\n"
        + bitmix_reference_c.replace(
            "return rot ^ 0x9E3779B9U;",
            "return (rot ^ 0x9E3779B9U) + (helper_abs_u32(0));",
        )
    )
    res = CVerifier().verify(with_stdlib, bitmix_task)
    assert res.status == "ok"
    assert res.compiled is True
    assert res.warning_count == 0
    assert res.reward == 1.0


def test_e2e_verify_batch_preserves_order_and_determinism(
    bitmix_task: VerificationTask,
    bitmix_reference_c: str,
    bitmix_ghidra_c: str,
) -> None:
    zero_fn = (
        "uint32_t rotl32_mix(uint32_t x, uint32_t r) { (void)x; (void)r; return 0U; }"
    )
    items = [
        (bitmix_reference_c, bitmix_task),
        (bitmix_ghidra_c, bitmix_task),
        (zero_fn, bitmix_task),
        ("not C code at all", bitmix_task),
    ]
    verifier = CVerifier()
    results = verifier.verify_batch(items, max_workers=2)
    assert [r.reward for r in results] == pytest.approx([1.0, 0.0, 0.40, 0.0], abs=1e-6)
    assert [r.status for r in results] == ["ok", "compile_failed", "ok", "format_error"]


def test_restricted_env_and_nonce_verification(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-secret-value")
    monkeypatch.setenv("HF_TOKEN", "hf_secret_value")
    monkeypatch.setenv("MODAL_TOKEN_ID", "ak-secret-value")

    env = build_restricted_env(VerifierConfig())
    assert "OPENROUTER_API_KEY" not in env
    assert "HF_TOKEN" not in env
    assert "MODAL_TOKEN_ID" not in env

    spoofed = parse_harness_output(
        "CASE wrongnonce 1 1\nSUMMARY wrongnonce 1 1\n",
        nonce="realnonce",
        expected_tests=1,
    )
    assert spoofed.malformed is True
    assert spoofed.passed_cases == 0
