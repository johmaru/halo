"""Single-turn Halo EnvironmentBase wrapper around the fast CVerifier."""

from __future__ import annotations

import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from prompts.decompile import SYSTEM_PROMPT
from verifier.models import VerificationTask, VerifierConfig
from verifier.verifier import CVerifier

_HALO_IMPORT_ERROR: Exception | None = None
try:
    from halo.environments.environment_base import EnvironmentBase
    from halo.environments.episodes.episode_keys import (
        COMPLETED_KEY,
        CONTEXT_KEY,
        EPISODE_ERROR_KEY,
        SOLVE_RATE_KEY,
    )
    from halo.environments.episodes.episode_scoring import EpisodeGrade
    from halo.environments.episodes.messages import StepOutcome, Trajectory

    HAS_HALO_RUNTIME = True
except (ImportError, AttributeError) as exc:
    # Outside the Halo 1.3.0 Docker image, repo-root ``halo/`` may fail import on host
    # transformers/torch versions; keep ``HybridDecompileGrader`` usable for CPU tooling/tests
    # and raise the underlying error loudly if ``DecompileEnvironment`` is instantiated.
    _HALO_IMPORT_ERROR = exc
    HAS_HALO_RUNTIME = False
    EnvironmentBase = object  # type: ignore[assignment,misc]
    COMPLETED_KEY = "completed"
    CONTEXT_KEY = "context"
    EPISODE_ERROR_KEY = "error"
    SOLVE_RATE_KEY = "outcome/solve_rate"


@dataclass(frozen=True)
class GradeOutcome:
    """Deterministic grading outcome and outcome metrics from ``CVerifier``."""

    reward: float
    compiled: float
    zero_warnings: float
    ghidra_clean: float
    pass_at_1: float
    test_pass_rate: float
    safety_rejected: float
    status: str
    error_detail: str = ""

    def to_outcome_metrics(self) -> dict[str, float]:
        """Convert to Halo ``outcome/*`` rollout metric keys."""
        return {
            SOLVE_RATE_KEY: self.pass_at_1,
            "outcome/pass_at_1": self.pass_at_1,
            "outcome/compiled": self.compiled,
            "outcome/zero_warnings": self.zero_warnings,
            "outcome/ghidra_clean": self.ghidra_clean,
            "outcome/test_pass_rate": self.test_pass_rate,
            "outcome/safety_rejected": self.safety_rejected,
        }


class HybridDecompileGrader:
    """Stateless, JVM-free C11 decompilation grader powered by ``CVerifier``."""

    def __init__(
        self,
        *,
        compile_timeout_s: float = 15.0,
        run_timeout_s: float = 5.0,
        clang_bin: str | None = None,
    ) -> None:
        self.verifier_config = VerifierConfig(
            compiler=clang_bin,
            compile_timeout_s=compile_timeout_s,
            run_timeout_s=run_timeout_s,
        )
        self._verifier = CVerifier(self.verifier_config)

    def verify_toolchain(self) -> str:
        """Verify that the resolved C compiler (``clang``/``gcc``) is reachable."""
        compiler = self._verifier.compiler_path
        proc = subprocess.run(
            [compiler, "--version"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"C compiler check failed ({compiler}): exit={proc.returncode}, "
                f"stderr={proc.stderr.strip()}"
            )
        return compiler

    def grade(self, response_text: str, context: Mapping[str, Any]) -> GradeOutcome:
        """Compile and run ``response_text`` against the context's test harness."""
        func_id = context.get("func_id")
        test_harness = context.get("test_harness")
        expected_tests = context.get("expected_tests")
        if not isinstance(func_id, str) or not func_id.strip():
            raise ValueError("Decompile context missing non-empty 'func_id'")
        if not isinstance(test_harness, str) or not test_harness.strip():
            raise ValueError(f"Decompile context for '{func_id}' missing 'test_harness'")
        bad_tests = (
            isinstance(expected_tests, bool)
            or not isinstance(expected_tests, int)
            or expected_tests < 1
        )
        if bad_tests:
            raise ValueError(
                f"Decompile context for '{func_id}' has invalid expected_tests={expected_tests!r}"
            )

        task = VerificationTask(
            func_id=func_id,
            test_harness=test_harness,
            expected_tests=expected_tests,
            shared_header=str(context.get("shared_header") or ""),
            opt_level=str(context.get("opt_level") or ""),
        )
        res = self._verifier.verify(response_text, task)
        compiled = 1.0 if res.compiled else 0.0
        zero_warnings = 1.0 if (res.compiled and res.warning_count == 0) else 0.0
        ghidra_clean = 1.0 if (res.compiled and not res.ghidra_artifacts) else 0.0
        pass_at_1 = (
            1.0
            if (res.status == "ok" and res.total_cases > 0 and res.passed_cases == res.total_cases)
            else 0.0
        )
        test_pass_rate = (
            float(res.passed_cases) / float(res.total_cases) if res.total_cases > 0 else 0.0
        )
        safety_rejected = 1.0 if res.status == "safety_violation" else 0.0
        return GradeOutcome(
            reward=res.reward,
            compiled=compiled,
            zero_warnings=zero_warnings,
            ghidra_clean=ghidra_clean,
            pass_at_1=pass_at_1,
            test_pass_rate=test_pass_rate,
            safety_rejected=safety_rejected,
            status=res.status,
            error_detail=res.error_detail,
        )


if HAS_HALO_RUNTIME:

    class DecompileEnvironment(EnvironmentBase):  # type: ignore[misc]
        """Single-turn verified C decompilation environment for Halo Environmental GRPO."""

        DEFAULT_MAX_TURNS: int = 1
        system_prompt: str | None = SYSTEM_PROMPT

        LENGTH_CUTOFF_NUDGE = (
            "Your previous response was cut off by the token limit before finishing the "
            "C implementation. Provide a concise, complete C11 function inside a single "
            "```c fenced code block."
        )
        LENGTH_CUTOFF_NUDGE_NO_REASONING = LENGTH_CUTOFF_NUDGE
        EMPTY_TURN_NUDGE = (
            "No C code was returned. Output the complete C11 implementation inside a single "
            "```c fenced code block."
        )
        EMPTY_TURN_NUDGE_NO_REASONING = EMPTY_TURN_NUDGE

        def __init__(
            self,
            *,
            compile_timeout_s: float = 15.0,
            run_timeout_s: float = 5.0,
            clang_bin: str | None = None,
            **kwargs: Any,
        ) -> None:
            super().__init__(**kwargs)
            self._grader = HybridDecompileGrader(
                compile_timeout_s=compile_timeout_s,
                run_timeout_s=run_timeout_s,
                clang_bin=clang_bin,
            )

        def verify_backend(self) -> None:
            """Verify both Halo external terms (if any) and the local clang toolchain."""
            super().verify_backend()
            self._grader.verify_toolchain()

        def _reset_single(
            self,
            prompt: str | list[dict[str, str]],
            context: dict[str, Any] | None = None,
        ) -> Trajectory:
            has_system = isinstance(prompt, list) and any(m.get("role") == "system" for m in prompt)
            return self._init_trajectory(
                prompt,
                context=context,
                system_prompt=None if has_system else self.system_prompt,
            )

        def _step_single(
            self,
            trajectory: Trajectory,
            action: str,
            context: dict[str, Any] | None = None,
        ) -> StepOutcome:
            del context
            last_msg = trajectory.last_assistant_message()
            last_turn = trajectory.num_turns >= self.max_turns
            if last_msg.truncated:
                return self._recover_length_cutoff(trajectory, last_turn=last_turn)
            if not action or not action.strip():
                return self._recover_empty_turn(trajectory, last_turn=last_turn)
            trajectory.info[COMPLETED_KEY] = True
            return StepOutcome(
                trajectory=trajectory,
                reward=0.0,
                done=True,
                truncated=False,
                info={},
            )

        def _grade_episode(
            self,
            trajectory: Trajectory,
            context: dict[str, Any] | None = None,
        ) -> EpisodeGrade:
            if EPISODE_ERROR_KEY in trajectory.info:
                return self._invalid_grade(trajectory, "episode ended with runtime error")
            assistant_msgs = [m for m in trajectory.messages if m.role == "assistant"]
            if not assistant_msgs:
                return EpisodeGrade(0.0)
            ctx = dict(context or trajectory.info.get(CONTEXT_KEY) or {})
            if not ctx:
                return self._invalid_grade(trajectory, "missing decompile verification context")
            outcome = self._grader.grade(assistant_msgs[-1].content, ctx)
            trajectory.info["decompile_metrics"] = outcome.to_outcome_metrics()
            return EpisodeGrade(objective=outcome.reward)

        def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
            """Include verifier breakdown outcome metrics alongside Halo episode metrics."""
            metrics = super().rollout_metrics(trajectory)
            stored = trajectory.info.get("decompile_metrics")
            if isinstance(stored, Mapping):
                for key, value in stored.items():
                    metrics[key] = float(value)
            return metrics

else:

    class DecompileEnvironment:  # type: ignore[no-redef]
        """Placeholder raising an explicit error if Halo is unavailable in this environment."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise ImportError(
                "DecompileEnvironment requires the 'halo' runtime package (run inside the Halo 1.3.0 "
                "image or with the Halo repository root on PYTHONPATH). Use HybridDecompileGrader "
                "directly for local CPU grading."
            ) from _HALO_IMPORT_ERROR
