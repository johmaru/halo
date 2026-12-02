"""Static safety filtering for untrusted decompiled C candidates."""

from __future__ import annotations

import re

from .extractor import strip_c_comments
from .models import VerifierConfig

_LINE_CONTINUATION_RE = re.compile(r"\\\r?\n")

_INCLUDE_NEXT_RE = re.compile(r"^[ \t]*#[ \t]*include_next\b", re.MULTILINE)
_IMPORT_RE = re.compile(r"^[ \t]*#[ \t]*import\b", re.MULTILINE)
_PRAGMA_RE = re.compile(r"^[ \t]*#[ \t]*pragma\b", re.MULTILINE)
_EMBED_RE = re.compile(r"^[ \t]*#[ \t]*embed\b", re.MULTILINE)
_INCLUDE_LINE_RE = re.compile(r"^[ \t]*#[ \t]*include\b(.*)$", re.MULTILINE)

_ASM_ATTR_RE = re.compile(
    r"\b(?:asm|__asm|__asm__|__attribute__|__declspec|__pragma|_Pragma)\b"
)

_BANNED_IDENTIFIERS: tuple[str, ...] = (
    "system",
    "popen",
    "pclose",
    "execl",
    "execle",
    "execlp",
    "execv",
    "execve",
    "execvp",
    "execvpe",
    "fexecve",
    "fork",
    "vfork",
    "syscall",
    "socket",
    "fopen",
    "freopen",
    "fdopen",
    "openat",
    "creat",
    "unlink",
    "chmod",
    "chown",
    "sigaction",
    "_exit",
    "_Exit",
    "quick_exit",
    "at_quick_exit",
    "atexit",
    "abort",
    "dlopen",
    "dlsym",
    "mmap",
    "mprotect",
    "getenv",
    "setenv",
    "putenv",
    "unsetenv",
    "mkstemp",
    "mkdtemp",
    "mktemp",
    "realpath",
    "printf",
    "fprintf",
    "vprintf",
    "vfprintf",
    "puts",
    "fputs",
    "putchar",
    "fwrite",
    "fread",
    "scanf",
    "fscanf",
    "gets",
    "fgets",
    "WinExec",
    "ShellExecute",
    "ShellExecuteA",
    "ShellExecuteW",
    "CreateProcess",
    "CreateProcessA",
    "CreateProcessW",
    "LoadLibrary",
    "LoadLibraryA",
    "LoadLibraryW",
    "VirtualAlloc",
    "VirtualProtect",
)
# Common English words not declared by any allowed standard header; only flag
# calls or explicit function declarations (`name(...)`) so benign local variables
# such as `int open` or `bool accept` do not trigger false positives.
_BANNED_CALL_ONLY_APIS: tuple[str, ...] = (
    "open",
    "remove",
    "rename",
    "accept",
    "bind",
    "connect",
    "listen",
    "clone",
    "kill",
    "raise",
    "signal",
)
_BANNED_API_RE = re.compile(r"\b(?:" + "|".join(_BANNED_IDENTIFIERS) + r")\b")
_BANNED_CALL_API_RE = re.compile(r"\b(" + "|".join(_BANNED_CALL_ONLY_APIS) + r")\s*\(")
_EXIT_LABEL_RE = re.compile(r"\bgoto\s+exit\b|\bexit\s*:")
_EXIT_RE = re.compile(r"\bexit\b")
_MAIN_FUNC_RE = re.compile(r"\bmain\s*\(")


def _check_include_arg(
    arg: str,
    config: VerifierConfig,
    *,
    has_shared_header: bool,
) -> str | None:
    """Validate a single ``#include`` argument; return violation string or None."""
    stripped = arg.strip()
    if stripped.startswith("<") and ">" in stripped:
        end_idx = stripped.index(">")
        header = stripped[1:end_idx]
        trailing = stripped[end_idx + 1 :].strip()
        if (
            not header
            or trailing
            or "/" in header
            or "\\" in header
            or ".." in header
            or header not in config.allowed_headers
        ):
            return f"disallowed_include:<{header}>"
        return None

    if stripped.startswith('"') and stripped.count('"') >= 2:
        end_idx = stripped.index('"', 1)
        header = stripped[1:end_idx]
        trailing = stripped[end_idx + 1 :].strip()
        if (
            has_shared_header
            and not trailing
            and header == "task_types.h"
        ):
            return None
        return f'disallowed_include:"{header}"'

    return "disallowed_include:computed_or_malformed"


def check_safety(
    code: str,
    config: VerifierConfig,
    *,
    has_shared_header: bool = False,
) -> list[str]:
    """Run static safety checks on candidate C code.

    Returns an ordered, deduplicated list of violation codes. An empty list
    indicates that the candidate passed all static safety gates.
    """
    violations: list[str] = []

    if "\x00" in code:
        violations.append("nul_byte")
        return violations

    if len(code.encode("utf-8", errors="replace")) > config.max_source_bytes:
        violations.append("source_too_large")
        return violations

    comment_stripped, unclosed_comment = strip_c_comments(
        code,
        blank_string_literals=False,
    )
    if unclosed_comment:
        violations.append("unclosed_block_comment")
        return violations

    spliced_directives = _LINE_CONTINUATION_RE.sub("", comment_stripped)

    if _INCLUDE_NEXT_RE.search(spliced_directives):
        violations.append("forbidden_directive:include_next")
    if _IMPORT_RE.search(spliced_directives):
        violations.append("forbidden_directive:import")
    if _PRAGMA_RE.search(spliced_directives):
        violations.append("forbidden_directive:pragma")
    if _EMBED_RE.search(spliced_directives):
        violations.append("forbidden_directive:embed")

    for match in _INCLUDE_LINE_RE.finditer(spliced_directives):
        err = _check_include_arg(
            match.group(1),
            config,
            has_shared_header=has_shared_header,
        )
        if err is not None:
            violations.append(err)

    blanked, _ = strip_c_comments(code, blank_string_literals=True)
    spliced_code = _LINE_CONTINUATION_RE.sub("", blanked)

    for match in _ASM_ATTR_RE.finditer(spliced_code):
        violations.append(f"forbidden_keyword:{match.group(0)}")

    for match in _BANNED_API_RE.finditer(spliced_code):
        violations.append(f"forbidden_api:{match.group(0)}")

    for match in _BANNED_CALL_API_RE.finditer(spliced_code):
        violations.append(f"forbidden_api:{match.group(1)}")

    exit_cleaned = _EXIT_LABEL_RE.sub(" ", spliced_code)
    if _EXIT_RE.search(exit_cleaned):
        violations.append("forbidden_api:exit")

    if _MAIN_FUNC_RE.search(spliced_code):
        violations.append("forbidden_main_definition")

    return list(dict.fromkeys(violations))
