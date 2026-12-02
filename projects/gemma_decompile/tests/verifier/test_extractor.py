"""Unit tests for response cleaning, code extraction, and C comment stripping."""

from __future__ import annotations

from verifier.extractor import extract_c_code, strip_c_comments, strip_thinking_blocks


def test_strip_gemma4_and_generic_thinking_blocks() -> None:
    response = (
        "<|channel>thought\nLet me analyze the assembly...\n<channel|>"
        "Here is the C function:\n```c\nint add(int a, int b) { return a + b; }\n```"
    )
    visible, unclosed = strip_thinking_blocks(response)
    assert not unclosed
    assert "<|channel>thought" not in visible
    assert "int add(int a, int b)" in visible

    generic = "<think>scratchpad</think>\nint id(int x) { return x; }"
    visible2, unclosed2 = strip_thinking_blocks(generic)
    assert not unclosed2
    assert "scratchpad" not in visible2

    alt_gemma = "<|thought>\nreasoning step\n<channel|>\n```c\nint f(void) { return 1; }\n```"
    visible3, unclosed3 = strip_thinking_blocks(alt_gemma)
    assert not unclosed3
    assert "reasoning step" not in visible3
    assert "int f(void)" in visible3

    xml_thought = "<thought>\nreasoning step\n</thought>\n```c\nint g(void) { return 2; }\n```"
    visible4, unclosed4 = strip_thinking_blocks(xml_thought)
    assert not unclosed4
    assert "reasoning step" not in visible4
    assert "int g(void)" in visible4


def test_reject_unclosed_thinking_block() -> None:
    code, err = extract_c_code("<|channel>thought\ntruncated before answer")
    assert code is None
    assert err == "unclosed_thinking_block"

    code_alt, err_alt = extract_c_code("<|thought>\ntruncated alt thought")
    assert code_alt is None
    assert err_alt == "unclosed_thinking_block"

    code2, err2 = extract_c_code("<think>still thinking...")
    assert code2 is None
    assert err2 == "unclosed_thinking_block"

    code3, err3 = extract_c_code("<thought>still thinking...")
    assert code3 is None
    assert err3 == "unclosed_thinking_block"


def test_extract_prefers_last_c_fence_then_untagged() -> None:
    response = (
        "Draft:\n```c\nint old(void) { return 0; }\n```\n"
        "Notes:\n```text\nsome explanation\n```\n"
        "Final:\n```c11\nint final_fn(void) { return 42; }\n```\n"
    )
    code, err = extract_c_code(response)
    assert err is None
    assert code == "int final_fn(void) { return 42; }"

    untagged = "```\nint untagged(void) { return 7; }\n```"
    code2, err2 = extract_c_code(untagged)
    assert err2 is None
    assert code2 == "int untagged(void) { return 7; }"


def test_extract_raw_c_fallback_and_require_fence() -> None:
    raw = "int mul(int a, int b) {\n    return a * b;\n}\n"
    code, err = extract_c_code(raw, require_code_fence=False)
    assert err is None
    assert code == raw.strip()

    code_req, err_req = extract_c_code(raw, require_code_fence=True)
    assert code_req is None
    assert err_req == "missing_code_fence"

    prose_code, prose_err = extract_c_code("I do not know how to solve this task.")
    assert prose_code is None
    assert prose_err == "no_c_code_block"


def test_strip_c_comments_preserves_string_literals_and_line_breaks() -> None:
    src = (
        "const char *s = \"/* not a comment */ // still string \\\"quote\\\"\";\n"
        "int x = 1; // line comment /* ignored\n"
        "/* multi\nline comment */\n"
        "int y = 2;\n"
    )
    stripped, unclosed = strip_c_comments(src, blank_string_literals=False)
    assert not unclosed
    assert "/* not a comment */" in stripped
    assert "line comment" not in stripped
    assert "multi" not in stripped
    assert stripped.count("\n") == src.count("\n")

    blanked, unclosed_b = strip_c_comments(src, blank_string_literals=True)
    assert not unclosed_b
    assert "not a comment" not in blanked
    assert '""' not in blanked  # quotes preserved, length preserved with spaces

    _, unclosed_err = strip_c_comments("int a = 0; /* oops")
    assert unclosed_err is True
