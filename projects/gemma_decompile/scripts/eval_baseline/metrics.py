"""Aggregation metrics and Markdown report rendering for baseline evaluation."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from typing import Any

from verifier.models import VerificationResult


def _percentile(sorted_vals: list[int], q: float) -> float:
    """Compute linear-interpolated percentile over a non-empty sorted integer list."""
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = q * (len(sorted_vals) - 1)
    lo = int(pos)
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - lo
    return round(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac, 1)


def _summarize_lengths(values: Sequence[int]) -> dict[str, float | int]:
    """Summarize min, p50, p95, max, and mean of an integer sequence."""
    if not values:
        return {"min": 0, "p50": 0.0, "p95": 0.0, "max": 0, "mean": 0.0}
    ordered = sorted(values)
    return {
        "min": ordered[0],
        "p50": _percentile(ordered, 0.50),
        "p95": _percentile(ordered, 0.95),
        "max": ordered[-1],
        "mean": round(sum(ordered) / len(ordered), 1),
    }


def _compute_slice_metrics(
    results: Sequence[VerificationResult],
) -> dict[str, Any]:
    """Compute standard decompilation metrics over a slice of verification results."""
    n = len(results)
    if n == 0:
        return {
            "total": 0,
            "compile_rate": 0.0,
            "zero_warning_rate": 0.0,
            "ghidra_clean_rate": 0.0,
            "compiled_and_clean_rate": 0.0,
            "pass_rate": 0.0,
            "mean_reward": 0.0,
        }

    compiled = sum(1 for r in results if r.compiled)
    zero_warn = sum(1 for r in results if r.compiled and r.warning_count == 0)
    ghidra_clean = sum(
        1 for r in results if r.extracted_code is not None and len(r.ghidra_artifacts) == 0
    )
    compiled_clean = sum(
        1 for r in results if r.compiled and len(r.ghidra_artifacts) == 0
    )
    full_pass = sum(
        1
        for r in results
        if r.status == "ok" and r.total_cases > 0 and r.passed_cases == r.total_cases
    )
    mean_reward = sum(r.reward for r in results) / n

    return {
        "total": n,
        "compile_rate": round(compiled / n, 6),
        "zero_warning_rate": round(zero_warn / n, 6),
        "ghidra_clean_rate": round(ghidra_clean / n, 6),
        "compiled_and_clean_rate": round(compiled_clean / n, 6),
        "pass_rate": round(full_pass / n, 6),
        "mean_reward": round(mean_reward, 6),
    }


def compute_eval_report(
    rows: Sequence[dict[str, Any]],
    results: Sequence[VerificationResult],
    *,
    mode: str,
    model_name: str,
    prompt_chars: Sequence[int],
    completion_chars: Sequence[int],
    prompt_tokens: Sequence[int] | None = None,
    completion_tokens: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Build a structured evaluation report grouped overall, by opt_level, and by category."""
    if len(rows) != len(results):
        raise ValueError("rows and results length mismatch")

    by_opt_buckets: dict[str, list[VerificationResult]] = defaultdict(list)
    by_cat_buckets: dict[str, list[VerificationResult]] = defaultdict(list)
    status_counter: Counter[str] = Counter()

    for row, res in zip(rows, results, strict=True):
        by_opt_buckets[str(row.get("opt_level", "unknown"))].append(res)
        by_cat_buckets[str(row.get("category", "unknown"))].append(res)
        status_counter[res.status] += 1

    est_prompt_tokens = [(c + 3) // 4 for c in prompt_chars]
    est_completion_tokens = [(c + 3) // 4 for c in completion_chars]

    length_stats: dict[str, Any] = {
        "prompt_chars": _summarize_lengths(prompt_chars),
        "completion_chars": _summarize_lengths(completion_chars),
        "estimated_prompt_tokens": _summarize_lengths(est_prompt_tokens),
        "estimated_completion_tokens": _summarize_lengths(est_completion_tokens),
    }
    if prompt_tokens:
        length_stats["api_prompt_tokens"] = _summarize_lengths(prompt_tokens)
    if completion_tokens:
        length_stats["api_completion_tokens"] = _summarize_lengths(completion_tokens)

    return {
        "mode": mode,
        "model": model_name,
        "overall": _compute_slice_metrics(results),
        "by_opt_level": {
            k: _compute_slice_metrics(by_opt_buckets[k])
            for k in sorted(by_opt_buckets)
        },
        "by_category": {
            k: _compute_slice_metrics(by_cat_buckets[k])
            for k in sorted(by_cat_buckets)
        },
        "status_counts": dict(sorted(status_counter.items())),
        "length_stats": length_stats,
    }


def _fmt_pct(rate: float) -> str:
    return f"{rate * 100.0:.1f}%"


def _render_metrics_table(
    label_header: str,
    slices: dict[str, dict[str, Any]],
) -> list[str]:
    lines = [
        (
            f"| {label_header} | N | Compile Rate | 0-Warn Rate | "
            "Ghidra-Clean | Re-exec (Pass@1) | Mean Reward |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, m in slices.items():
        lines.append(
            f"| {name} | {m['total']} | {_fmt_pct(m['compile_rate'])} | "
            f"{_fmt_pct(m['zero_warning_rate'])} | {_fmt_pct(m['ghidra_clean_rate'])} | "
            f"{_fmt_pct(m['pass_rate'])} | {m['mean_reward']:.4f} |"
        )
    return lines


def render_markdown_report(report: dict[str, Any]) -> str:
    """Format an evaluation report dictionary as GitHub-flavored Markdown."""
    lines: list[str] = [
        "# Baseline Evaluation Report",
        "",
        f"- **Mode:** `{report['mode']}`",
        f"- **Model:** `{report['model']}`",
        f"- **Samples:** `{report['overall']['total']}`",
        "",
        "## Overall",
        "",
        *_render_metrics_table("Scope", {"overall": report["overall"]}),
        "",
        "## By Optimization Level",
        "",
        *_render_metrics_table("Opt Level", report["by_opt_level"]),
        "",
        "## By Category",
        "",
        *_render_metrics_table("Category", report["by_category"]),
        "",
        "## Status Counts",
        "",
        "| Status | Count |",
        "|---|---:|",
    ]
    for status, cnt in report["status_counts"].items():
        lines.append(f"| `{status}` | {cnt} |")

    lines.extend(
        [
            "",
            "## Length Distribution",
            "",
            "| Metric | Min | P50 | P95 | Max | Mean |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for key, stats in report["length_stats"].items():
        lines.append(
            f"| `{key}` | {stats['min']} | {stats['p50']} | {stats['p95']} | "
            f"{stats['max']} | {stats['mean']} |"
        )
    return "\n".join(lines) + "\n"
