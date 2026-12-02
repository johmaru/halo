"""Unit tests for deterministic staged reward computation."""

from __future__ import annotations

import pytest

from verifier.reward import compute_reward


@pytest.mark.parametrize(
    ("compiled", "warnings", "artifacts", "passed", "total", "expected"),
    [
        (False, 0, 0, 10, 10, 0.00),
        (False, 3, 2, 0, 10, 0.00),
        (True, 1, 1, 0, 10, 0.20),
        (True, 0, 1, 0, 10, 0.25),
        (True, 2, 0, 0, 10, 0.35),
        (True, 0, 0, 0, 10, 0.40),
        (True, 0, 0, 5, 10, 0.70),
        (True, 0, 1, 10, 10, 0.85),
        (True, 1, 0, 10, 10, 0.95),
        (True, 0, 0, 10, 10, 1.00),
    ],
)
def test_compute_reward_boundaries(
    compiled: bool,
    warnings: int,
    artifacts: int,
    passed: int,
    total: int,
    expected: float,
) -> None:
    breakdown = compute_reward(
        compiled=compiled,
        warning_count=warnings,
        ghidra_artifact_count=artifacts,
        passed_cases=passed,
        total_cases=total,
    )
    assert breakdown.total == pytest.approx(expected, abs=1e-9)
    assert 0.0 <= breakdown.total <= 1.0
