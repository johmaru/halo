"""C compiler resolution (clang/gcc), single-invocation multi-TU compilation, and warning parsing."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

from .models import VerificationTask, VerifierConfig
from .runner import HALO_HARNESS_HEADER, terminate_process_tree

_STD_HEADER_PREAMBLE = (
    "#include <stdint.h>\n"
    "#include <stddef.h>\n"
    "#include <stdbool.h>\n"
    "#include <limits.h>\n"
    "#include <string.h>\n"
    "#include <math.h>\n"
)

_CANDIDATE_WARNING_RE = re.compile(
    r"(?:^|[\\/])candidate\.c:\d+:\d+:\s*warning:.*$"
)


@dataclass(frozen=True)
class CompileResult:
    """Outcome of compiling candidate.c and harness.c into one test binary."""

    success: bool
    binary_path: Path | None
    warnings: tuple[str, ...]
    stderr: str
    timed_out: bool
    elapsed_ms: float


def _is_clang_compiler(compiler_path: str) -> bool:
    """Return True when ``compiler_path`` invokes a Clang binary."""
    return "clang" in Path(compiler_path).name.lower()


def resolve_clang(configured: str | None = None) -> str:
    """Resolve a C11 compiler executable (prefer ``clang``, fallback to ``gcc``/``cc``)."""
    if configured:
        resolved = shutil.which(configured) or (
            configured if Path(configured).is_file() else None
        )
        if resolved:
            return resolved
        raise FileNotFoundError(f"Configured C compiler not found: {configured}")

    env_cc = os.environ.get("HALO_VERIFIER_CC")
    if env_cc:
        resolved = shutil.which(env_cc) or (env_cc if Path(env_cc).is_file() else None)
        if resolved:
            return resolved
        raise FileNotFoundError(f"HALO_VERIFIER_CC compiler not found: {env_cc}")

    which_clang = shutil.which("clang")
    if which_clang:
        return which_clang

    if sys.platform == "win32":
        for env_key in ("ProgramFiles", "ProgramFiles(x86)"):
            base_dir = os.environ.get(env_key)
            if not base_dir:
                continue
            candidate = Path(base_dir) / "LLVM" / "bin" / "clang.exe"
            if candidate.is_file():
                return str(candidate)

    for fallback in ("gcc", "cc"):
        which_fallback = shutil.which(fallback)
        if which_fallback:
            return which_fallback

    raise FileNotFoundError(
        "Could not locate a C compiler ('clang', 'gcc', or 'cc'). "
        "Install LLVM clang / build-essential or set HALO_VERIFIER_CC."
    )


def prepare_candidate_source(
    code: str,
    *,
    auto_include_std_headers: bool,
    has_shared_header: bool,
) -> str:
    """Prepend optional standard headers and shared types with a ``#line`` reset."""
    prefix_parts: list[str] = []
    if auto_include_std_headers:
        prefix_parts.append(_STD_HEADER_PREAMBLE)
    if has_shared_header:
        prefix_parts.append('#include "task_types.h"\n')
    if not prefix_parts:
        return code
    return "".join(prefix_parts) + '#line 1 "candidate.c"\n' + code


def parse_candidate_warnings(stderr: str) -> list[str]:
    """Extract warning diagnostic lines originating strictly from ``candidate.c``."""
    warnings: list[str] = []
    for raw_line in stderr.splitlines():
        line = raw_line.strip()
        if _CANDIDATE_WARNING_RE.search(line):
            warnings.append(line)
    return warnings


def compile_pair(
    candidate_code: str,
    task: VerificationTask,
    workdir: Path,
    config: VerifierConfig,
    compiler_path: str,
) -> CompileResult:
    """Compile candidate.c and harness.c as separate translation units in one call."""
    if sys.platform == "win32" and config.sanitizers == "asan_ubsan":
        raise ValueError(
            "sanitizers='asan_ubsan' is not supported on Windows MSVC targets; "
            "use 'asan' or 'none'."
        )

    has_shared = bool(task.shared_header.strip())
    (workdir / "halo_harness.h").write_text(HALO_HARNESS_HEADER, encoding="utf-8")
    if has_shared:
        (workdir / "task_types.h").write_text(task.shared_header, encoding="utf-8")

    prepared_candidate = prepare_candidate_source(
        candidate_code,
        auto_include_std_headers=config.auto_include_std_headers,
        has_shared_header=has_shared,
    )
    candidate_path = workdir / "candidate.c"
    harness_path = workdir / "harness.c"
    binary_name = "test_bin.exe" if sys.platform == "win32" else "test_bin"
    binary_path = workdir / binary_name

    candidate_path.write_text(prepared_candidate, encoding="utf-8")
    harness_path.write_text(task.test_harness, encoding="utf-8")

    no_color_flag = (
        "-fno-color-diagnostics" if _is_clang_compiler(compiler_path) else "-fdiagnostics-color=never"
    )
    cmd: list[str] = [
        compiler_path,
        f"-std={config.c_standard}",
        f"-{config.opt_level}",
        "-Wall",
        "-Wextra",
        "-Werror=implicit-function-declaration",
        no_color_flag,
        "-I",
        str(workdir),
        str(candidate_path),
        str(harness_path),
        "-o",
        str(binary_path),
    ]
    if sys.platform != "win32":
        cmd.append("-lm")
    if config.sanitizers == "asan":
        cmd.append("-fsanitize=address")
    elif config.sanitizers == "asan_ubsan":
        cmd.append("-fsanitize=address,undefined")

    popen_kwargs: dict[str, object] = {
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "stdin": subprocess.DEVNULL,
        "cwd": str(workdir),
    }
    if os.name == "posix":
        popen_kwargs["start_new_session"] = True
    else:
        popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP

    timed_out = False
    stderr_bytes = b""
    t0 = perf_counter()

    proc = subprocess.Popen(
        cmd,
        **popen_kwargs,  # type: ignore[arg-type]
    )
    try:
        _, stderr_bytes = proc.communicate(timeout=config.compile_timeout_s)
    except subprocess.TimeoutExpired:
        timed_out = True
        terminate_process_tree(proc)
        try:
            _, stderr_bytes = proc.communicate(timeout=2.0)
        except (subprocess.TimeoutExpired, ValueError, OSError):
            stderr_bytes = b""
    finally:
        if proc.poll() is None:
            terminate_process_tree(proc)

    elapsed_ms = (perf_counter() - t0) * 1000.0
    stderr_text = stderr_bytes[: config.max_output_bytes].decode("utf-8", errors="replace")
    success = (not timed_out) and (proc.returncode == 0) and binary_path.is_file()
    warnings = tuple(parse_candidate_warnings(stderr_text)) if success else ()

    return CompileResult(
        success=success,
        binary_path=binary_path if success else None,
        warnings=warnings,
        stderr=stderr_text,
        timed_out=timed_out,
        elapsed_ms=elapsed_ms,
    )
