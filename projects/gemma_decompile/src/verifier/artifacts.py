"""Detection of unresolved Ghidra pseudo-C artifacts in candidate code."""

from __future__ import annotations

import re
from collections.abc import Sequence

from .extractor import strip_c_comments

DEFAULT_GHIDRA_PATTERNS: tuple[str, ...] = (
    r"\bundefined\d*\b",
    r"\bCONCAT\d+\b",
    r"\bSUB\d+\b",
    r"\bZEXT\d+\b",
    r"\bSEXT\d+\b",
    r"\b(?:CARRY|SCARRY|SBORROW)\d+\b",
    r"\bin_[FG]S_OFFSET\b",
    r"\b(?:extraout|unaff|in_stack)_[A-Za-z0-9_]+\b",
    r"\b(?:FUN|DAT|LAB)_[0-9a-fA-F]{4,}\b",
)

_COMPILED_DEFAULT_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern) for pattern in DEFAULT_GHIDRA_PATTERNS
)


def detect_ghidra_artifacts(
    code: str,
    *,
    extra_patterns: Sequence[str] = (),
) -> list[str]:
    """Detect unresolved Ghidra pseudo-C identifiers/macros outside comments and strings.

    Returns unique matched tokens ordered by first appearance in the cleaned code.
    """
    cleaned, _ = strip_c_comments(code, blank_string_literals=True)
    patterns: list[re.Pattern[str]] = list(_COMPILED_DEFAULT_PATTERNS)
    if extra_patterns:
        patterns.extend(re.compile(p) for p in extra_patterns)

    hits: list[tuple[int, str]] = []
    for pattern in patterns:
        for match in pattern.finditer(cleaned):
            hits.append((match.start(), match.group(0)))

    hits.sort(key=lambda item: item[0])
    return list(dict.fromkeys(token for _, token in hits))
