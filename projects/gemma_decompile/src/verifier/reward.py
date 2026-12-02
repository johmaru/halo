"""Deterministic staged reward calculation for Hybrid Verified Decompilation."""

from __future__ import annotations

from .models import RewardBreakdown

WEIGHT_COMPILE = 0.20
WEIGHT_ZERO_WARNINGS = 0.05
WEIGHT_GHIDRA_CLEAN = 0.15
WEIGHT_FUNCTIONAL = 0.60


def compute_reward(
    *,
    compiled: bool,
    warning_count: int,
    ghidra_artifact_count: int,
    passed_cases: int,
    total_cases: int,
) -> RewardBreakdown:
    """Compute the staged reward score in [0.0, 1.0].

    Scoring rules (AGENTS.md Phase 2):
    - Compile failure / safety / format error: 0.00
    - Compilation succeeded: +0.20 (+0.05 if 0 candidate warnings)
    - Zero unresolved Ghidra pseudo-C artifacts: +0.15
    - Functional equivalence: +0.60 * (passed_cases / total_cases)
    """
    if not compiled:
        return RewardBreakdown(
            compile_score=0.0,
            zero_warning_score=0.0,
            ghidra_clean_score=0.0,
            functional_score=0.0,
            total=0.0,
        )

    compile_score = WEIGHT_COMPILE
    zero_warning_score = WEIGHT_ZERO_WARNINGS if warning_count == 0 else 0.0
    ghidra_clean_score = WEIGHT_GHIDRA_CLEAN if ghidra_artifact_count == 0 else 0.0

    if total_cases > 0:
        pass_rate = min(1.0, max(0.0, passed_cases / total_cases))
    else:
        pass_rate = 0.0
    functional_score = round(WEIGHT_FUNCTIONAL * pass_rate, 6)

    total = round(
        min(
            1.0,
            max(
                0.0,
                compile_score
                + zero_warning_score
                + ghidra_clean_score
                + functional_score,
            ),
        ),
        6,
    )
    return RewardBreakdown(
        compile_score=compile_score,
        zero_warning_score=zero_warning_score,
        ghidra_clean_score=ghidra_clean_score,
        functional_score=functional_score,
        total=total,
    )
