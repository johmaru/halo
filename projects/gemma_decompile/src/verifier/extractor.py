"""Response cleaning, C code block extraction, and C comment stripping."""

from __future__ import annotations

import re

_GEMMA4_THOUGHT_RE = re.compile(r"<\|channel>thought.*?<channel\|>", re.DOTALL)
_GEMMA4_ALT_THOUGHT_RE = re.compile(
    r"<\|thought>.*?(?:<channel\|>|</\|thought>|</thought>)",
    re.DOTALL,
)
_GENERIC_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_GENERIC_THOUGHT_RE = re.compile(r"<thought>.*?</thought>", re.DOTALL)
_CLOSING_THOUGHT_DELIMS: tuple[str, ...] = (
    "<channel|>",
    "</|thought>",
    "</thought>",
    "</think>",
)
_FENCED_BLOCK_RE = re.compile(r"```([A-Za-z0-9_+-]*)[ \t]*\r?\n(.*?)```", re.DOTALL)

_C_FENCE_LANGS: frozenset[str] = frozenset({"c", "c99", "c11", "c17", "c23", "h"})


def strip_thinking_blocks(text: str) -> tuple[str, bool]:
    """Strip Gemma 4 and generic reasoning blocks from a model response.

    Returns ``(visible_text, has_unclosed_thinking)``. An unclosed thinking block
    indicates generation truncated before producing a final C answer. When a
    closing delimiter (e.g. ``<channel|>``) appears without a matched opening
    tag (for instance when the opening tag was prefilled or stripped by the
    serving layer), everything up through the last closing delimiter is dropped
    so draft code inside reasoning is never extracted.
    """
    cleaned = _GEMMA4_THOUGHT_RE.sub("", text)
    cleaned = _GEMMA4_ALT_THOUGHT_RE.sub("", cleaned)
    cleaned = _GENERIC_THINK_RE.sub("", cleaned)
    cleaned = _GENERIC_THOUGHT_RE.sub("", cleaned)
    for delim in _CLOSING_THOUGHT_DELIMS:
        if delim in cleaned:
            cleaned = cleaned.rsplit(delim, 1)[1]
    if (
        "<|channel>thought" in cleaned
        or "<|thought>" in cleaned
        or "<think>" in cleaned
        or "<thought>" in cleaned
    ):
        return "", True
    return cleaned, False


def extract_c_code(
    response: str,
    *,
    require_code_fence: bool = False,
) -> tuple[str | None, str | None]:
    """Extract C source code from a raw model response.

    Prefers the last C-tagged Markdown fence, falling back to the last untagged
    fence, and optionally to raw C syntax when ``require_code_fence`` is False.
    Returns ``(code, error_reason)``.
    """
    if not response or not response.strip():
        return None, "empty_response"

    visible, unclosed_thinking = strip_thinking_blocks(response)
    if unclosed_thinking:
        return None, "unclosed_thinking_block"

    stripped_visible = visible.strip()
    if not stripped_visible:
        return None, "empty_response"

    matches = _FENCED_BLOCK_RE.findall(visible)
    if matches:
        c_blocks = [
            body.strip()
            for lang, body in matches
            if lang.lower() in _C_FENCE_LANGS and body.strip()
        ]
        if c_blocks:
            return c_blocks[-1], None

        untagged_blocks = [
            body.strip() for lang, body in matches if lang == "" and body.strip()
        ]
        if untagged_blocks:
            return untagged_blocks[-1], None

        return None, "no_c_code_block"

    if require_code_fence:
        return None, "missing_code_fence"

    if ("{" in stripped_visible and "}" in stripped_visible) or ";" in stripped_visible:
        return stripped_visible, None

    return None, "no_c_code_block"


def strip_c_comments(
    code: str,
    *,
    blank_string_literals: bool = False,
) -> tuple[str, bool]:
    """Replace C comments (and optionally string/char contents) with spaces.

    Preserves line breaks so source line numbers remain unchanged. Uses a lexical
    state machine so comment delimiters inside string or character literals are not
    misinterpreted. Returns ``(stripped_code, has_unclosed_block_comment)``.
    """
    normal = 0
    line_comment = 1
    block_comment = 2
    string_lit = 3
    char_lit = 4

    state = normal
    out: list[str] = []
    i = 0
    n = len(code)

    while i < n:
        ch = code[i]
        if state == normal:
            if ch == "/" and i + 1 < n and code[i + 1] == "/":
                out.append("  ")
                i += 2
                state = line_comment
            elif ch == "/" and i + 1 < n and code[i + 1] == "*":
                out.append("  ")
                i += 2
                state = block_comment
            elif ch == '"':
                out.append('"')
                i += 1
                state = string_lit
            elif ch == "'":
                out.append("'")
                i += 1
                state = char_lit
            else:
                out.append(ch)
                i += 1
        elif state == line_comment:
            if ch == "\n":
                out.append("\n")
                state = normal
                i += 1
            elif ch == "\r":
                out.append("\r")
                i += 1
            else:
                out.append(" ")
                i += 1
        elif state == block_comment:
            if ch == "*" and i + 1 < n and code[i + 1] == "/":
                out.append("  ")
                i += 2
                state = normal
            elif ch in ("\n", "\r"):
                out.append(ch)
                i += 1
            else:
                out.append(" ")
                i += 1
        else:
            quote = '"' if state == string_lit else "'"
            if ch == "\\":
                if i + 1 < n:
                    nxt = code[i + 1]
                    if blank_string_literals:
                        out.append(" ")
                        out.append(nxt if nxt in ("\n", "\r") else " ")
                    else:
                        out.append(ch)
                        out.append(nxt)
                    i += 2
                else:
                    out.append(" " if blank_string_literals else ch)
                    i += 1
            elif ch == quote:
                out.append(quote)
                i += 1
                state = normal
            elif ch == "\n":
                out.append("\n")
                i += 1
                state = normal
            elif ch == "\r":
                out.append("\r")
                i += 1
            else:
                out.append(" " if blank_string_literals else ch)
                i += 1

    return "".join(out), (state == block_comment)
