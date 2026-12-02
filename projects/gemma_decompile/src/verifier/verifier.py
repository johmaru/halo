"""High-level verifier orchestration for single and batched candidate verification."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .artifacts import detect_ghidra_artifacts
from .compiler import compile_pair, resolve_clang
from .extractor import extract_c_code
from .models import (
    RewardBreakdown,
    VerificationResult,
    VerificationStatus,
    VerificationTask,
    VerifierConfig,
)
from .reward import compute_reward
from .runner import run_compiled_binary
from .safety import check_safety

_ZERO_REWARD = RewardBreakdown(
    compile_score=0.0,
    zero_warning_score=0.0,
    ghidra_clean_score=0.0,
    functional_score=0.0,
    total=0.0,
)


class CVerifier:
    """Fast clang-based verifier and deterministic reward scorer for C functions."""

    def __init__(self, config: VerifierConfig | None = None) -> None:
        self.config = config or VerifierConfig()
        self._compiler_path: str | None = None

    @property
    def compiler_path(self) -> str:
        """Lazily resolve and cache the clang compiler path."""
        if self._compiler_path is None:
            self._compiler_path = resolve_clang(self.config.compiler)
        return self._compiler_path

    def verify(self, response: str, task: VerificationTask) -> VerificationResult:
        """Verify one raw model response against a ``VerificationTask``."""
        extracted, extract_err = extract_c_code(
            response,
            require_code_fence=self.config.require_code_fence,
        )
        if extracted is None:
            return VerificationResult(
                func_id=task.func_id,
                reward=0.0,
                breakdown=_ZERO_REWARD,
                status="format_error",
                extracted_code=None,
                error_detail=extract_err or "format_error",
                total_cases=task.expected_tests,
            )

        has_shared = bool(task.shared_header.strip())
        violations = tuple(
            check_safety(extracted, self.config, has_shared_header=has_shared)
        )
        if violations:
            return VerificationResult(
                func_id=task.func_id,
                reward=0.0,
                breakdown=_ZERO_REWARD,
                status="safety_violation",
                extracted_code=extracted,
                error_detail="; ".join(violations),
                safety_violations=violations,
                total_cases=task.expected_tests,
            )

        ghidra_artifacts = tuple(
            detect_ghidra_artifacts(
                extracted,
                extra_patterns=self.config.extra_ghidra_patterns,
            )
        )

        compiler = self.compiler_path
        with tempfile.TemporaryDirectory(prefix="halo_verify_") as tmp:
            workdir = Path(tmp)
            compile_res = compile_pair(
                extracted,
                task,
                workdir,
                self.config,
                compiler,
            )
            if not compile_res.success or compile_res.binary_path is None:
                status: VerificationStatus = (
                    "compile_timeout" if compile_res.timed_out else "compile_failed"
                )
                err_msg = (
                    "Compilation timed out"
                    if compile_res.timed_out
                    else "Compilation failed"
                )
                return VerificationResult(
                    func_id=task.func_id,
                    reward=0.0,
                    breakdown=_ZERO_REWARD,
                    status=status,
                    extracted_code=extracted,
                    error_detail=err_msg,
                    ghidra_artifacts=ghidra_artifacts,
                    compiled=False,
                    compile_stderr=compile_res.stderr,
                    total_cases=task.expected_tests,
                    timed_out=compile_res.timed_out,
                    compile_ms=compile_res.elapsed_ms,
                )

            run_res = run_compiled_binary(
                compile_res.binary_path,
                task.expected_tests,
                self.config,
            )

        warning_count = len(compile_res.warnings)
        breakdown = compute_reward(
            compiled=True,
            warning_count=warning_count,
            ghidra_artifact_count=len(ghidra_artifacts),
            passed_cases=run_res.passed_cases,
            total_cases=run_res.total_cases,
        )

        if run_res.timed_out:
            final_status: VerificationStatus = "runtime_timeout"
            detail = "Execution timed out"
        elif run_res.crashed:
            final_status = "runtime_crash"
            detail = f"Process exited with code {run_res.exit_code}"
        elif run_res.harness_error:
            final_status = "harness_error"
            detail = "Test harness did not emit a valid complete summary"
        else:
            final_status = "ok"
            detail = ""

        return VerificationResult(
            func_id=task.func_id,
            reward=breakdown.total,
            breakdown=breakdown,
            status=final_status,
            extracted_code=extracted,
            error_detail=detail,
            ghidra_artifacts=ghidra_artifacts,
            compiled=True,
            warning_count=warning_count,
            warnings=compile_res.warnings,
            compile_stderr=compile_res.stderr,
            passed_cases=run_res.passed_cases,
            total_cases=run_res.total_cases,
            timed_out=run_res.timed_out,
            crashed=run_res.crashed,
            exit_code=run_res.exit_code,
            compile_ms=compile_res.elapsed_ms,
            run_ms=run_res.elapsed_ms,
        )

    def verify_batch(
        self,
        items: Sequence[tuple[str, VerificationTask]],
        *,
        max_workers: int | None = None,
    ) -> list[VerificationResult]:
        """Verify multiple ``(response, task)`` pairs in parallel, preserving order."""
        if not items:
            return []
        if len(items) == 1 or max_workers == 1:
            return [self.verify(resp, task) for resp, task in items]

        # Resolve compiler once on the main thread before fanning out workers.
        _ = self.compiler_path
        workers = max_workers or min(len(items), os.cpu_count() or 4)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(lambda pair: self.verify(pair[0], pair[1]), items))


def verify_submission(
    response: str,
    task: VerificationTask,
    config: VerifierConfig | None = None,
) -> VerificationResult:
    """Convenience single-call verification helper."""
    return CVerifier(config=config).verify(response, task)
