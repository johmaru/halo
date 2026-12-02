"""Data models and configuration types for the C decompilation verifier."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

DEFAULT_ALLOWED_HEADERS: frozenset[str] = frozenset(
    {
        "stdint.h",
        "stddef.h",
        "stdlib.h",
        "stdbool.h",
        "limits.h",
        "float.h",
        "inttypes.h",
        "math.h",
        "string.h",
        "ctype.h",
        "iso646.h",
        "stdalign.h",
        "stdarg.h",
    }
)

OptLevel = Literal["O0", "O1", "O2", "O3"]
SanitizerMode = Literal["none", "asan", "asan_ubsan"]
VerificationStatus = Literal[
    "ok",
    "format_error",
    "safety_violation",
    "compile_failed",
    "compile_timeout",
    "runtime_timeout",
    "runtime_crash",
    "harness_error",
]

_VALID_OPT_LEVELS: frozenset[str] = frozenset({"O0", "O1", "O2", "O3"})
_VALID_SANITIZERS: frozenset[str] = frozenset({"none", "asan", "asan_ubsan"})


@dataclass(frozen=True)
class VerifierConfig:
    """Configuration controlling static checks, compilation, and sandboxed execution."""

    compiler: str | None = None
    opt_level: OptLevel = "O2"
    c_standard: str = "c11"
    sanitizers: SanitizerMode = "none"
    compile_timeout_s: float = 5.0
    run_timeout_s: float = 2.0
    memory_limit_mb: int = 256
    max_source_bytes: int = 65536
    max_output_bytes: int = 65536
    require_code_fence: bool = False
    auto_include_std_headers: bool = True
    zero_functional_score_on_abort: bool = False
    allowed_headers: frozenset[str] = field(default=DEFAULT_ALLOWED_HEADERS)
    extra_ghidra_patterns: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.opt_level not in _VALID_OPT_LEVELS:
            raise ValueError(
                f"opt_level must be one of {sorted(_VALID_OPT_LEVELS)}, got {self.opt_level!r}"
            )
        if self.sanitizers not in _VALID_SANITIZERS:
            raise ValueError(
                f"sanitizers must be one of {sorted(_VALID_SANITIZERS)}, got {self.sanitizers!r}"
            )
        if not self.c_standard or not self.c_standard.strip():
            raise ValueError("c_standard must be a non-empty string")
        if self.compile_timeout_s <= 0:
            raise ValueError(f"compile_timeout_s must be > 0, got {self.compile_timeout_s}")
        if self.run_timeout_s <= 0:
            raise ValueError(f"run_timeout_s must be > 0, got {self.run_timeout_s}")
        if self.memory_limit_mb < 1:
            raise ValueError(f"memory_limit_mb must be >= 1, got {self.memory_limit_mb}")
        if self.max_source_bytes < 1:
            raise ValueError(f"max_source_bytes must be >= 1, got {self.max_source_bytes}")
        if self.max_output_bytes < 1:
            raise ValueError(f"max_output_bytes must be >= 1, got {self.max_output_bytes}")


@dataclass(frozen=True)
class VerificationTask:
    """Single function verification specification including its test harness."""

    func_id: str
    test_harness: str
    expected_tests: int
    shared_header: str = ""
    opt_level: str = ""

    def __post_init__(self) -> None:
        if not self.func_id or not self.func_id.strip():
            raise ValueError("func_id must be a non-empty string")
        if not self.test_harness or not self.test_harness.strip():
            raise ValueError("test_harness must be a non-empty string")
        if isinstance(self.expected_tests, bool) or self.expected_tests < 1:
            raise ValueError(f"expected_tests must be an integer >= 1, got {self.expected_tests!r}")


@dataclass(frozen=True)
class RewardBreakdown:
    """Staged deterministic reward components summing to total in [0.0, 1.0]."""

    compile_score: float
    zero_warning_score: float
    ghidra_clean_score: float
    functional_score: float
    total: float

    def to_dict(self) -> dict[str, float]:
        """Serialize breakdown fields as a plain JSON-friendly dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class VerificationResult:
    """Complete outcome of verifying one candidate C decompilation submission."""

    func_id: str
    reward: float
    breakdown: RewardBreakdown
    status: VerificationStatus
    extracted_code: str | None
    error_detail: str = ""
    safety_violations: tuple[str, ...] = ()
    ghidra_artifacts: tuple[str, ...] = ()
    compiled: bool = False
    warning_count: int = 0
    warnings: tuple[str, ...] = ()
    compile_stderr: str = ""
    passed_cases: int = 0
    total_cases: int = 0
    timed_out: bool = False
    crashed: bool = False
    exit_code: int | None = None
    compile_ms: float = 0.0
    run_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize the verification result to a JSON-compatible dictionary."""
        return {
            "func_id": self.func_id,
            "reward": self.reward,
            "breakdown": self.breakdown.to_dict(),
            "status": self.status,
            "extracted_code": self.extracted_code,
            "error_detail": self.error_detail,
            "safety_violations": list(self.safety_violations),
            "ghidra_artifacts": list(self.ghidra_artifacts),
            "compiled": self.compiled,
            "warning_count": self.warning_count,
            "warnings": list(self.warnings),
            "compile_stderr": self.compile_stderr,
            "passed_cases": self.passed_cases,
            "total_cases": self.total_cases,
            "timed_out": self.timed_out,
            "crashed": self.crashed,
            "exit_code": self.exit_code,
            "compile_ms": self.compile_ms,
            "run_ms": self.run_ms,
        }
