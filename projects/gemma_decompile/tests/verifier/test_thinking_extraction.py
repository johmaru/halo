"""Tests for Gemma-4 Thinking-ON extraction guards and single-pass FP32 LoRA soup math."""

from __future__ import annotations

from pathlib import Path

import pytest
from verifier.extractor import extract_c_code, strip_thinking_blocks
from verifier.models import VerificationTask, VerifierConfig
from verifier.verifier import CVerifier


def test_thinking_on_ignores_draft_c_block_inside_thought_channel() -> None:
    """Draft ```c blocks inside <|channel>thought...<channel|> must never be extracted."""
    response = (
        "<|channel>thought\n"
        "Let me draft a buggy attempt first:\n"
        "```c\nint add_u32(int a, int b) { return a - b; }\n```\n"
        "Wait, the assembly uses addl, not subl!\n"
        "<channel|>\n"
        "Here is the verified C11 implementation:\n"
        "```c\nint add_u32(int a, int b) { return a + b; }\n```\n"
    )
    visible, unclosed = strip_thinking_blocks(response)
    assert not unclosed
    assert "a - b" not in visible
    code, err = extract_c_code(response)
    assert err is None
    assert code == "int add_u32(int a, int b) { return a + b; }"


def test_thinking_on_closing_channel_without_opening_tag_slices_after_delimiter() -> None:
    """When opening <|channel>thought was prefilled/stripped, slice strictly after <channel|>."""
    response = (
        "Draft inside prefilled thought:\n"
        "```c\nint f(int x) { return 0; }\n```\n"
        "No, that's wrong.\n"
        "<channel|>\n"
        "```c\nint f(int x) { return x + 1; }\n```\n"
    )
    code, err = extract_c_code(response)
    assert err is None
    assert code == "int f(int x) { return x + 1; }"


def test_thinking_on_unclosed_thought_channel_fails_verification() -> None:
    """Truncated mid-thought response with draft ```c must yield unclosed_thinking_block."""
    truncated = (
        "<|channel>thought\n"
        "Trying candidate:\n"
        "```c\nint f(int x) { return x + 1; }\n```\n"
        "Let me double check edge cases..."
    )
    visible, unclosed = strip_thinking_blocks(truncated)
    assert unclosed is True
    assert visible == ""
    code, err = extract_c_code(truncated)
    assert code is None
    assert err == "unclosed_thinking_block"

    verifier = CVerifier(VerifierConfig())
    task = VerificationTask(
        func_id="f",
        test_harness="int main(void){return 0;}",
        expected_tests=1,
    )
    res = verifier.verify(truncated, task)
    assert res.compiled is False
    assert res.status == "format_error"
    assert res.reward == 0.0


def test_gemma4_thinking_toggle_template_emits_think_token_when_enabled() -> None:
    """gemma4-text-thinking-toggle.jinja must emit <|think|> when enable_thinking=True."""
    jinja2 = pytest.importorskip("jinja2")
    tmpl_path = (
        Path(__file__).resolve().parents[2]
        / "configs"
        / "halo"
        / "templates"
        / "gemma4-text-thinking-toggle.jinja"
    )
    tmpl = jinja2.Template(tmpl_path.read_text(encoding="utf-8"))
    msgs = [{"role": "system", "content": "SYS"}, {"role": "user", "content": "USR"}]
    rendered_on = tmpl.render(
        bos_token="<bos>", messages=msgs, add_generation_prompt=True, enable_thinking=True
    )
    rendered_off = tmpl.render(
        bos_token="<bos>", messages=msgs, add_generation_prompt=True, enable_thinking=False
    )
    assert "<|turn>system\n<|think|>\nSYS<turn|>\n" in rendered_on
    assert "<|think|>" not in rendered_off
    assert rendered_on.endswith("<|turn>model\n")


def test_single_pass_fp32_soup_matches_rank_concatenated_delta() -> None:
    """Single-pass FP32 soup fold must equal Gate A rank-128 concatenated LoRA delta."""
    torch = pytest.importorskip("torch")
    from scripts.train.merge_lora_soup import fold_lora_soup_tensor_fp32  # noqa: PLC0415

    gen = torch.Generator().manual_seed(7)
    base_w = torch.randn((32, 24), generator=gen, dtype=torch.bfloat16)
    a2 = torch.randn((8, 24), generator=gen, dtype=torch.float32) * 0.05
    b2 = torch.randn((32, 8), generator=gen, dtype=torch.float32) * 0.05
    a3 = torch.randn((8, 24), generator=gen, dtype=torch.float32) * 0.05
    b3 = torch.randn((32, 8), generator=gen, dtype=torch.float32) * 0.05

    w_v2, w_v3, base_scale = 0.25, 0.65, 2.0  # lora_alpha=128, r=64 -> 2.0
    folded = fold_lora_soup_tensor_fp32(
        base_w,
        [(w_v2 * base_scale, a2, b2), (w_v3 * base_scale, a3, b3)],
        target_dtype=torch.bfloat16,
    )
    # Exact rank-concatenated Gate A soup formula
    a_cat = torch.cat([a2, a3], dim=0)
    b_cat = torch.cat([b2 * (w_v2 * base_scale), b3 * (w_v3 * base_scale)], dim=1)
    expected = (base_w.to(torch.float32) + torch.matmul(b_cat, a_cat)).to(torch.bfloat16)
    assert torch.equal(folded, expected)
