"""Sequential OpenAI-compatible evaluation runner over Standard and Hard holdout sets."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

from verifier.models import VerifierConfig

from .evaluate import evaluate_rows, load_jsonl_dataset
from .metrics import render_markdown_report
from .openai_client import OpenAIChatConfig

DEFAULT_STANDARD_DATASET = Path("data/eval_holdout/eval_holdout.jsonl")
DEFAULT_HARD_DATASET = Path("data/eval_holdout_hard/eval_holdout_hard.jsonl")
DEFAULT_STANDARD_OUT_DIR = Path("data/eval_holdout")
DEFAULT_HARD_OUT_DIR = Path("data/eval_holdout_hard")


def _sanitize_slug(raw: str) -> str:
    """Normalize a model name or tag into a filesystem-safe lowercase identifier."""
    cleaned = re.sub(r"[^a-z0-9]+", "_", raw.strip().lower()).strip("_")
    return cleaned or "model"


def _fmt_pct(rate: float) -> str:
    return f"{rate * 100.0:.1f}%"


def render_suite_summary_markdown(
    *,
    model: str,
    tag: str,
    opt_levels: list[str],
    entries: list[tuple[str, dict[str, Any]]],
) -> str:
    """Render a side-by-side Markdown summary across evaluated holdout suites."""
    opt_label = ",".join(opt_levels)
    lines = [
        "# Holdout Suite Baseline Summary",
        "",
        f"- **Model:** `{model}`",
        f"- **Tag:** `{tag}`",
        f"- **Opt Levels:** `{opt_label}`",
        "",
        "| Suite | N | Compile | 0-Warn | Ghidra-Clean | Re-exec (Pass@1) | "
        "Mean Reward | API Errors | Prompt Tok (P50/Max) | Comp Tok (P50/Max) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for suite_name, report in entries:
        ov = report["overall"]
        ls = report.get("length_stats", {})
        pt = ls.get("api_prompt_tokens") or ls.get("estimated_prompt_tokens", {})
        ct = ls.get("api_completion_tokens") or ls.get("estimated_completion_tokens", {})
        pt_str = f"{pt.get('p50', 0)}/{pt.get('max', 0)}"
        ct_str = f"{ct.get('p50', 0)}/{ct.get('max', 0)}"
        lines.append(
            f"| {suite_name} | {ov['total']} | {_fmt_pct(ov['compile_rate'])} | "
            f"{_fmt_pct(ov['zero_warning_rate'])} | {_fmt_pct(ov['ghidra_clean_rate'])} | "
            f"{_fmt_pct(ov['pass_rate'])} | {ov['mean_reward']:.4f} | "
            f"{report.get('api_errors', 0)} | {pt_str} | {ct_str} |"
        )
    return "\n".join(lines) + "\n"


def _filter_rows(
    path: Path,
    *,
    opt_levels: list[str],
    limit: int | None,
) -> list[dict[str, Any]]:
    rows = load_jsonl_dataset(path)
    if opt_levels:
        allowed = set(opt_levels)
        rows = [row for row in rows if str(row.get("opt_level", "")) in allowed]
    if limit is not None:
        rows = rows[:limit]
    return rows


def build_parser() -> argparse.ArgumentParser:
    """Create CLI parser for running Standard and Hard holdout baseline evaluations."""
    parser = argparse.ArgumentParser(
        prog="eval_baseline.run_suite",
        description=(
            "Run OpenAI-compatible baseline evaluation sequentially across Standard "
            "and Hard holdout datasets."
        ),
    )
    parser.add_argument("--base-url", required=True, type=str, help="OpenAI-compatible base URL.")
    parser.add_argument("--model", required=True, type=str, help="Served model identifier.")
    parser.add_argument(
        "--tag",
        required=True,
        type=str,
        help="Run tag included in output filenames (e.g. thinking_on, thinking_off).",
    )
    parser.add_argument(
        "--model-slug",
        type=str,
        default=None,
        help="Optional filename slug override (defaults to sanitized --model).",
    )
    parser.add_argument(
        "--opt-level",
        action="append",
        choices=("O0", "O1", "O2", "O3"),
        default=None,
        help="Optimization level(s) to evaluate (default: O3).",
    )
    parser.add_argument(
        "--standard-dataset",
        type=Path,
        default=DEFAULT_STANDARD_DATASET,
        help="Standard holdout JSONL path.",
    )
    parser.add_argument(
        "--hard-dataset",
        type=Path,
        default=DEFAULT_HARD_DATASET,
        help="Hard holdout JSONL path.",
    )
    parser.add_argument(
        "--standard-out-dir",
        type=Path,
        default=DEFAULT_STANDARD_OUT_DIR,
        help="Output directory for Standard holdout reports and predictions.",
    )
    parser.add_argument(
        "--hard-out-dir",
        type=Path,
        default=DEFAULT_HARD_OUT_DIR,
        help="Output directory for Hard holdout reports and predictions.",
    )
    parser.add_argument(
        "--summary-md",
        type=Path,
        default=None,
        help="Optional path to write combined Markdown comparison table.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Cap each suite to N rows.")
    parser.add_argument(
        "--api-key-env",
        type=str,
        default="OPENAI_API_KEY",
        help="Environment variable holding API key (falls back to EMPTY for local servers).",
    )
    parser.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature.")
    parser.add_argument("--top-p", type=float, default=0.95, help="Nucleus sampling top_p.")
    parser.add_argument("--top-k", type=int, default=64, help="Top-k sampling parameter.")
    parser.add_argument("--max-tokens", type=int, default=16384, help="Max generation tokens.")
    parser.add_argument("--concurrency", type=int, default=1, help="Concurrent API requests.")
    parser.add_argument("--timeout", type=float, default=600.0, help="API timeout in seconds.")
    parser.add_argument("--workers", type=int, default=None, help="Parallel verifier threads.")
    parser.add_argument("--compiler", type=str, default=None, help="Explicit clang path.")
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Disable reusing cached non-error predictions from output JSONL.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-sample progress lines on stderr.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint running Standard and Hard holdout suites sequentially."""
    args = build_parser().parse_args(argv)
    opt_levels = args.opt_level or ["O3"]
    slug = _sanitize_slug(args.model_slug or args.model)
    tag_slug = _sanitize_slug(args.tag)
    opt_slug = "_".join(opt.lower() for opt in opt_levels)
    suffix = f"{slug}_{tag_slug}_{opt_slug}"

    api_key = os.environ.get(args.api_key_env, "").strip() or "EMPTY"
    openai_cfg = OpenAIChatConfig(
        base_url=args.base_url,
        model=args.model,
        api_key=api_key,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        timeout_s=args.timeout,
        extra_body={"top_p": args.top_p, "top_k": args.top_k},
    )
    verifier_cfg = VerifierConfig(compiler=args.compiler)
    progress_stream = None if args.quiet else sys.stderr
    resume = not args.no_resume

    suites = [
        ("Standard", args.standard_dataset, args.standard_out_dir),
        ("Hard", args.hard_dataset, args.hard_out_dir),
    ]
    summary_entries: list[tuple[str, dict[str, Any]]] = []

    for suite_name, ds_path, out_dir in suites:
        rows = _filter_rows(ds_path, opt_levels=opt_levels, limit=args.limit)
        if progress_stream is not None:
            progress_stream.write(
                f"=== Running {suite_name} holdout ({len(rows)} rows, "
                f"model={args.model}, tag={args.tag}) ===\n"
            )
            progress_stream.flush()

        out_dir.mkdir(parents=True, exist_ok=True)
        preds_path = out_dir / f"preds_{suffix}.jsonl"
        json_path = out_dir / f"report_{suffix}.json"
        md_path = out_dir / f"report_{suffix}.md"

        report, _results, _responses = evaluate_rows(
            rows,
            mode="openai_api",
            verifier_config=verifier_cfg,
            openai_config=openai_cfg,
            verifier_workers=args.workers,
            api_concurrency=args.concurrency,
            predictions_path=preds_path,
            resume=resume,
            progress_stream=progress_stream,
        )
        json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        md_path.write_text(render_markdown_report(report), encoding="utf-8")
        summary_entries.append((f"{suite_name} ({','.join(opt_levels)})", report))

    summary_md = render_suite_summary_markdown(
        model=args.model,
        tag=args.tag,
        opt_levels=opt_levels,
        entries=summary_entries,
    )
    if args.summary_md is not None:
        args.summary_md.parent.mkdir(parents=True, exist_ok=True)
        args.summary_md.write_text(summary_md, encoding="utf-8")
    sys.stdout.write(summary_md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
