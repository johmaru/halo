"""Subprocess test harness header, sandboxed binary execution, and output parsing."""

from __future__ import annotations

import math
import os
import secrets
import signal
import subprocess
import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

from .models import VerifierConfig

HALO_HARNESS_HEADER = """\
#ifndef HALO_HARNESS_H
#define HALO_HARNESS_H

#ifndef _CRT_SECURE_NO_WARNINGS
#define _CRT_SECURE_NO_WARNINGS
#endif

#include <stdio.h>
#include <stdlib.h>

static FILE *_halo_out = NULL;
static const char *_halo_nonce = NULL;
static int _halo_total = 0;
static int _halo_passed = 0;

#define HALO_TEST_INIT(argc, argv) do { \\
    if ((argc) < 3) { \\
        fprintf(stderr, "halo_harness: missing nonce/output args\\n"); \\
        return 2; \\
    } \\
    _halo_nonce = (argv)[1]; \\
    _halo_out = fopen((argv)[2], "w"); \\
    if (_halo_out == NULL) { \\
        fprintf(stderr, "halo_harness: failed to open result file\\n"); \\
        return 2; \\
    } \\
    setvbuf(_halo_out, NULL, _IONBF, 0); \\
} while (0)

#define HALO_CHECK(cond) do { \\
    int _halo_ok = (cond) ? 1 : 0; \\
    _halo_total++; \\
    _halo_passed += _halo_ok; \\
    if (_halo_out != NULL) { \\
        fprintf(_halo_out, "CASE %s %d %d\\n", _halo_nonce, _halo_total, _halo_ok); \\
        fflush(_halo_out); \\
    } \\
} while (0)

#define HALO_TEST_FINISH() do { \\
    if (_halo_out != NULL) { \\
        fprintf(_halo_out, "SUMMARY %s %d %d\\n", _halo_nonce, _halo_passed, _halo_total); \\
        fflush(_halo_out); \\
        fclose(_halo_out); \\
        _halo_out = NULL; \\
    } \\
    return 0; \\
} while (0)

#endif
"""


@dataclass(frozen=True)
class HarnessParseResult:
    """Parsed nonce-authenticated output from a test harness execution."""

    complete: bool
    malformed: bool
    passed_cases: int
    total_cases: int


@dataclass(frozen=True)
class RunResult:
    """Execution outcome of a compiled test binary."""

    passed_cases: int
    total_cases: int
    timed_out: bool
    crashed: bool
    harness_error: bool
    exit_code: int | None
    stdout: str
    stderr: str
    elapsed_ms: float


def build_restricted_env(config: VerifierConfig) -> dict[str, str]:
    """Construct a minimal child environment without leaking host secrets."""
    env: dict[str, str] = {}
    if sys.platform == "win32":
        for key in ("SYSTEMROOT", "WINDIR"):
            value = os.environ.get(key)
            if value:
                env[key] = value
        if config.sanitizers != "none":
            path_val = os.environ.get("PATH")
            if path_val:
                env["PATH"] = path_val

    if config.sanitizers in ("asan", "asan_ubsan"):
        env["ASAN_OPTIONS"] = "detect_leaks=0:abort_on_error=1"
    if config.sanitizers == "asan_ubsan":
        env["UBSAN_OPTIONS"] = "halt_on_error=1:print_stacktrace=0"
    return env


def terminate_process_tree(proc: subprocess.Popen[bytes]) -> None:
    """Forcefully terminate a subprocess and any child processes it spawned."""
    if proc.poll() is not None:
        return

    if os.name == "posix":
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    else:
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
                timeout=3.0,
            )
        except (OSError, subprocess.SubprocessError):
            pass
        if proc.poll() is None:
            try:
                proc.kill()
            except OSError:
                pass

    try:
        proc.wait(timeout=2.0)
    except subprocess.TimeoutExpired:
        pass


def parse_harness_output(
    content: str,
    nonce: str,
    expected_tests: int,
) -> HarnessParseResult:
    """Parse and authenticate nonce-tagged ``CASE`` and ``SUMMARY`` records."""
    passed_by_idx: dict[int, int] = {}
    summary_seen = False
    summary_passed = 0
    summary_total = 0
    malformed = False

    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        tag = parts[0]
        if tag == "CASE":
            if len(parts) != 4 or parts[1] != nonce:
                malformed = True
                break
            try:
                idx = int(parts[2])
                ok = int(parts[3])
            except ValueError:
                malformed = True
                break
            if idx < 1 or idx > expected_tests or ok not in (0, 1) or idx in passed_by_idx:
                malformed = True
                break
            passed_by_idx[idx] = ok
        elif tag == "SUMMARY":
            if len(parts) != 4 or parts[1] != nonce or summary_seen:
                malformed = True
                break
            try:
                summary_passed = int(parts[2])
                summary_total = int(parts[3])
            except ValueError:
                malformed = True
                break
            if (
                summary_total != expected_tests
                or summary_passed < 0
                or summary_passed > summary_total
            ):
                malformed = True
                break
            summary_seen = True
        else:
            malformed = True
            break

    if malformed:
        return HarnessParseResult(
            complete=False,
            malformed=True,
            passed_cases=0,
            total_cases=expected_tests,
        )

    if summary_seen:
        if passed_by_idx and (
            len(passed_by_idx) != expected_tests
            or sum(passed_by_idx.values()) != summary_passed
        ):
            return HarnessParseResult(
                complete=False,
                malformed=True,
                passed_cases=0,
                total_cases=expected_tests,
            )
        return HarnessParseResult(
            complete=True,
            malformed=False,
            passed_cases=summary_passed,
            total_cases=expected_tests,
        )

    return HarnessParseResult(
        complete=False,
        malformed=False,
        passed_cases=sum(passed_by_idx.values()),
        total_cases=expected_tests,
    )


def _make_posix_rlimit_preexec(config: VerifierConfig) -> Callable[[], None] | None:
    """Create a POSIX ``preexec_fn`` enforcing CPU, file-size, core, and AS limits."""
    if os.name != "posix":
        return None

    import resource  # POSIX-only module

    cpu_limit = max(1, math.ceil(config.run_timeout_s) + 1)
    fsize_limit = 64 * 1024 * 1024
    mem_limit = config.memory_limit_mb * 1024 * 1024
    apply_as = config.sanitizers == "none"

    def _apply_limits() -> None:
        def _set(res_id: int, limit: int) -> None:
            try:
                _, hard = resource.getrlimit(res_id)
                target = limit if hard == resource.RLIM_INFINITY else min(limit, hard)
                resource.setrlimit(res_id, (target, target))
            except (ValueError, OSError):
                pass

        _set(resource.RLIMIT_CPU, cpu_limit)
        _set(resource.RLIMIT_FSIZE, fsize_limit)
        _set(resource.RLIMIT_CORE, 0)
        if apply_as:
            _set(resource.RLIMIT_AS, mem_limit)

    return _apply_limits


_WER_LOCK = threading.Lock()
_WER_DISABLED = False
# SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX
_WIN32_NO_ERROR_DIALOG_FLAGS = 0x0001 | 0x0002 | 0x8000


def _disable_windows_wer_dialogs() -> None:
    """Suppress Windows Error Reporting dialogs so crashing child binaries exit promptly."""
    global _WER_DISABLED
    if sys.platform != "win32":
        return
    with _WER_LOCK:
        if _WER_DISABLED:
            return
        import ctypes

        try:
            kernel32 = ctypes.windll.kernel32
            prev = int(kernel32.GetErrorMode())
            kernel32.SetErrorMode(prev | _WIN32_NO_ERROR_DIALOG_FLAGS)
        except (OSError, AttributeError):
            pass
        _WER_DISABLED = True


def run_compiled_binary(
    binary_path: Path,
    expected_tests: int,
    config: VerifierConfig,
) -> RunResult:
    """Execute the compiled test binary in a restricted subprocess and parse results."""
    nonce = secrets.token_hex(16)
    result_file = binary_path.parent / f"result_{nonce[:8]}.txt"

    popen_kwargs: dict[str, object] = {
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "stdin": subprocess.DEVNULL,
        "cwd": str(binary_path.parent),
        "env": build_restricted_env(config),
    }
    if os.name == "posix":
        popen_kwargs["start_new_session"] = True
        preexec = _make_posix_rlimit_preexec(config)
        if preexec is not None:
            popen_kwargs["preexec_fn"] = preexec
    else:
        popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP

    _disable_windows_wer_dialogs()
    timed_out = False
    stdout_bytes = b""
    stderr_bytes = b""
    t0 = perf_counter()

    proc = subprocess.Popen(
        [str(binary_path), nonce, str(result_file)],
        **popen_kwargs,  # type: ignore[arg-type]
    )
    try:
        stdout_bytes, stderr_bytes = proc.communicate(timeout=config.run_timeout_s)
    except subprocess.TimeoutExpired:
        timed_out = True
        terminate_process_tree(proc)
        try:
            stdout_bytes, stderr_bytes = proc.communicate(timeout=2.0)
        except (subprocess.TimeoutExpired, ValueError, OSError):
            stdout_bytes, stderr_bytes = b"", b""
    finally:
        if proc.poll() is None:
            terminate_process_tree(proc)

    elapsed_ms = (perf_counter() - t0) * 1000.0
    exit_code = None if timed_out else proc.returncode
    crashed = (not timed_out) and (exit_code is not None and exit_code != 0)

    stdout_text = stdout_bytes[: config.max_output_bytes].decode("utf-8", errors="replace")
    stderr_text = stderr_bytes[: config.max_output_bytes].decode("utf-8", errors="replace")

    if result_file.exists():
        raw_result = result_file.read_text(encoding="utf-8", errors="replace")
        parsed = parse_harness_output(raw_result, nonce, expected_tests)
    else:
        parsed = HarnessParseResult(
            complete=False,
            malformed=False,
            passed_cases=0,
            total_cases=expected_tests,
        )

    harness_error = (not timed_out and not crashed) and (
        parsed.malformed or not parsed.complete
    )
    aborted = timed_out or crashed or parsed.malformed or not parsed.complete
    if aborted and config.zero_functional_score_on_abort:
        passed_cases = 0
    else:
        passed_cases = parsed.passed_cases

    return RunResult(
        passed_cases=passed_cases,
        total_cases=expected_tests,
        timed_out=timed_out,
        crashed=crashed,
        harness_error=harness_error,
        exit_code=exit_code,
        stdout=stdout_text,
        stderr=stderr_text,
        elapsed_ms=elapsed_ms,
    )
