"""Unit tests for reproducible one-command submission evaluator metrics and repeat aggregation."""

from __future__ import annotations

from pathlib import Path

import pytest
from scripts.eval_baseline.eval_submission import (
    aggregate_repeats,
    compute_combined_metrics,
    compute_suite_metrics,
    parse_seeds_arg,
    render_summary_markdown,
    resolve_backend,
)


def _pred(
    *,
    passed: int = 4,
    total: int = 4,
    compiled: bool = True,
    warnings: int = 0,
    reward: float = 1.0,
    finish_reason: str = "stop",
    ghidra_artifacts: list[str] | None = None,
    status: str = "ok",
) -> dict:
    return {
        "status": status,
        "compiled": compiled,
        "warning_count": warnings,
        "ghidra_artifacts": ghidra_artifacts or [],
        "safety_violations": [],
        "passed_cases": passed,
        "total_cases": total,
        "reward": reward,
        "finish_reason": finish_reason,
        "api_error": "",
    }


def test_parse_seeds_and_resolve_backend() -> None:
    assert parse_seeds_arg(None, None) == [42]
    assert parse_seeds_arg(7, None) == [7]
    assert parse_seeds_arg(7, "42, 43, 44") == [42, 43, 44]
    with pytest.raises(ValueError, match="at least one"):
        parse_seeds_arg(None, " , ")
    assert resolve_backend("vllm") == "vllm"
    assert resolve_backend("hf") == "hf"
    assert resolve_backend("auto") in {"vllm", "hf"}


def test_compute_combined_metrics_macro_micro_and_perfect_clean() -> None:
    # Standard: 4 rows -> 2 full pass (1 perfect clean, 1 with warning), 1 compile-fail, 1 partial
    std_preds = [
        _pred(passed=4, total=4, warnings=0, reward=1.0),
        _pred(passed=4, total=4, warnings=2, reward=0.95),
        _pred(passed=2, total=4, warnings=0, reward=0.60),
        _pred(passed=0, total=4, compiled=False, warnings=0, reward=0.0, status="compile_failed"),
    ]
    # Hard: 2 rows -> 1 perfect clean, 1 truncated fail
    hrd_preds = [
        _pred(passed=4, total=4, warnings=0, reward=1.0),
        _pred(passed=0, total=4, compiled=True, warnings=1, reward=0.10, finish_reason="length"),
    ]

    std_m = compute_suite_metrics(std_preds)
    assert std_m["pass_rate"] == pytest.approx(0.5)
    assert std_m["perfect_clean_rate"] == pytest.approx(0.25)
    assert std_m["zero_warning_rate"] == pytest.approx(0.5)
    assert std_m["compile_rate"] == pytest.approx(0.75)

    combined = compute_combined_metrics(std_preds, hrd_preds)
    # Macro (0.5/0.5): pass = 0.5*(0.5 + 0.5) = 0.5; perfect_clean = 0.5*(0.25 + 0.5) = 0.375
    assert combined["macro_suite"]["pass_rate"] == pytest.approx(0.5)
    assert combined["macro_suite"]["perfect_clean_rate"] == pytest.approx(0.375)
    # Micro (N=6): pass = 3/6 = 0.5; perfect_clean = 2/6 = 0.333333
    assert combined["combined_micro"]["pass_rate"] == pytest.approx(0.5)
    assert combined["combined_micro"]["perfect_clean_rate"] == pytest.approx(2 / 6, abs=1e-5)
    assert combined["hard"]["truncation_count"] == 1


def test_aggregate_repeats_mean_std_and_markdown_render(tmp_path: Path) -> None:
    rep1 = compute_combined_metrics(
        [_pred(reward=1.0), _pred(passed=0, reward=0.0, compiled=False, status="compile_failed")],
        [_pred(reward=1.0)],
    )
    rep2 = compute_combined_metrics(
        [_pred(reward=1.0), _pred(reward=1.0)],
        [_pred(reward=1.0)],
    )
    agg = aggregate_repeats(
        [
            {"seed": 42, "metrics": rep1},
            {"seed": 43, "metrics": rep2},
        ]
    )
    assert agg["standard"]["pass_rate"]["values"] == [0.5, 1.0]
    assert agg["standard"]["pass_rate"]["mean"] == pytest.approx(0.75)
    assert agg["standard"]["pass_rate"]["std"] == pytest.approx(0.353553, abs=1e-5)
    assert agg["hard"]["pass_rate"]["mean"] == pytest.approx(1.0)
    assert agg["hard"]["pass_rate"]["std"] == pytest.approx(0.0)

    md = render_summary_markdown(
        {
            "eval_dataset": "johmaru/gemma-decompile-eval",
            "backend": "vllm",
            "seeds": [42, 43],
            "temperature": 0.0,
            "models": {"final": {"model_id": "m", "aggregate": agg}},
        }
    )
    assert "Macro (0.5/0.5)" in md
    assert "Perfect Clean" in md
    assert "75.00%" in md
