"""Baseline evaluator supporting raw Ghidra, reference C, and OpenAI-compatible APIs."""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, TextIO
from urllib.parse import urlparse

from prompts.decompile import build_decompile_messages
from verifier.models import VerificationResult, VerificationTask, VerifierConfig
from verifier.verifier import CVerifier

from .metrics import compute_eval_report, render_markdown_report
from .openai_client import OpenAIChatConfig, call_chat_completion

_LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1", "0.0.0.0"})


def is_loopback_url(base_url: str) -> bool:
    """Return True when ``base_url`` points to a local/loopback host."""
    parsed = urlparse(base_url.strip())
    host = (parsed.hostname or "").lower()
    return host in _LOOPBACK_HOSTS


def resolve_eval_api_key(base_url: str, api_key_env: str | None) -> str:
    """Resolve API key from ``api_key_env``, failing fast on non-loopback endpoints if unset."""
    env_name = (api_key_env or "").strip()
    if env_name:
        val = os.environ.get(env_name, "").strip()
        if val:
            return val
        if not is_loopback_url(base_url):
            raise ValueError(
                f"Environment variable '{env_name}' is unset or empty, which is required for "
                f"non-loopback endpoint {base_url!r}. Export '{env_name}' or pass "
                "--api-key-env <VAR>."
            )
    if is_loopback_url(base_url):
        return "EMPTY"
    raise ValueError(
        f"Non-loopback endpoint {base_url!r} requires --api-key-env pointing to a non-empty "
        "environment variable."
    )


def load_jsonl_dataset(path: Path, *, limit: int | None = None) -> list[dict[str, Any]]:
    """Load non-empty JSONL rows from ``path``, optionally capped at ``limit``."""
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            rows.append(json.loads(stripped))
            if limit is not None and len(rows) >= limit:
                break
    return rows


def parse_hub_dataset_spec(
    source: str,
    *,
    config: str | None = None,
    split: str | None = None,
) -> tuple[str, str | None, str]:
    """Parse ``org/repo[:config][@split]`` with explicit CLI overrides taking precedence."""
    spec = source.strip()
    parsed_split: str | None = None
    if "@" in spec:
        spec, parsed_split = spec.rsplit("@", 1)
    parsed_config: str | None = None
    if ":" in spec:
        spec, parsed_config = spec.rsplit(":", 1)
    resolved_config = (config or "").strip() or (parsed_config or "").strip() or None
    resolved_split = (split or "").strip() or (parsed_split or "").strip() or "test"
    return spec, resolved_config, resolved_split


def load_eval_dataset(
    source: str | Path,
    *,
    config: str | None = None,
    split: str | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Load evaluation rows from either a local JSONL file or a Hugging Face Hub dataset."""
    source_path = Path(source)
    if source_path.is_file():
        return load_jsonl_dataset(source_path, limit=limit)
    if isinstance(source, Path) or source_path.suffix.lower() == ".jsonl":
        raise FileNotFoundError(f"Evaluation JSONL dataset not found: {source}")

    repo_id, resolved_config, resolved_split = parse_hub_dataset_spec(
        str(source),
        config=config,
        split=split,
    )
    try:
        from datasets import load_dataset  # noqa: PLC0415
    except ImportError as exc:
        raise RuntimeError(
            "Loading a Hugging Face Hub evaluation dataset requires the 'datasets' package "
            "(install with 'pip install datasets')."
        ) from exc

    try:
        ds = load_dataset(repo_id, resolved_config, split=resolved_split)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load Hugging Face Hub dataset {repo_id!r} "
            f"(config={resolved_config!r}, split={resolved_split!r}): {exc}. "
            "If this is a private repository, set HF_TOKEN or run 'hf auth login'."
        ) from exc
    if limit is not None:
        ds = ds.select(range(min(limit, len(ds))))
    return [dict(row) for row in ds]


def _infer_symbol_name(row: dict[str, Any]) -> str:
    """Resolve target symbol name from dataset row metadata."""
    sym = row.get("symbol_name") or row.get("func_id") or ""
    if not isinstance(sym, str) or not sym.strip():
        raise ValueError(f"Dataset row missing symbol_name/func_id: {row.keys()}")
    return sym.strip()


def _row_key(row: dict[str, Any]) -> tuple[str, str]:
    """Build deterministic deduplication key ``(func_id, opt_level)``."""
    return (str(row["func_id"]), str(row.get("opt_level", "")))


def _load_cached_predictions(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    """Load successful prior prediction records from JSONL, ignoring corrupt tail lines."""
    cached: dict[tuple[str, str], dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rec = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if not isinstance(rec, dict):
                continue
            if rec.get("api_error"):
                continue
            if not isinstance(rec.get("response"), str):
                continue
            func_id = str(rec.get("func_id", ""))
            if not func_id:
                continue
            key = (func_id, str(rec.get("opt_level", "")))
            cached[key] = rec
    return cached


def _build_prediction_record(
    row: dict[str, Any],
    res: VerificationResult,
    resp: str,
    *,
    prompt_tokens: int | None = None,
    completion_tokens: int | None = None,
    finish_reason: str | None = None,
    elapsed_s: float = 0.0,
    api_error: str = "",
) -> dict[str, Any]:
    """Format one evaluated row and verifier result as a JSONL prediction record."""
    return {
        "func_id": row["func_id"],
        "opt_level": row.get("opt_level", ""),
        "category": row.get("category", ""),
        "reward": res.reward,
        "status": res.status,
        "compiled": res.compiled,
        "warning_count": res.warning_count,
        "ghidra_artifacts": list(res.ghidra_artifacts),
        "safety_violations": list(res.safety_violations),
        "error_detail": res.error_detail,
        "passed_cases": res.passed_cases,
        "total_cases": res.total_cases,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "finish_reason": finish_reason,
        "elapsed_s": round(elapsed_s, 3),
        "api_error": api_error,
        "response": resp,
        "extracted_code": res.extracted_code,
    }


def _atomic_write_predictions(path: Path, records: Sequence[dict[str, Any]]) -> None:
    """Atomically write ordered prediction records via a sibling temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record) + "\n")
        fh.flush()
    os.replace(tmp_path, path)


def _needs_trailing_newline(path: Path) -> bool:
    """Return True when ``path`` is non-empty and does not end with LF."""
    if not path.is_file() or path.stat().st_size == 0:
        return False
    with path.open("rb") as fh:
        fh.seek(-1, os.SEEK_END)
        return fh.read(1) != b"\n"


def evaluate_rows(
    rows: Sequence[dict[str, Any]],
    *,
    mode: str,
    verifier_config: VerifierConfig | None = None,
    openai_config: OpenAIChatConfig | None = None,
    verifier_workers: int | None = None,
    api_concurrency: int = 4,
    predictions_path: Path | None = None,
    resume: bool = False,
    progress_stream: TextIO | None = None,
) -> tuple[dict[str, Any], list[VerificationResult], list[str]]:
    """Run evaluation on dataset rows and return ``(report, results, raw_responses)``."""
    messages_list = [
        build_decompile_messages(
            symbol_name=_infer_symbol_name(row),
            asm=str(row["asm"]),
            ghidra_pseudo_c=str(row["ghidra_pseudo_c"]),
        )
        for row in rows
    ]
    prompt_chars = [sum(len(m["content"]) for m in msgs) for msgs in messages_list]

    tasks = [
        VerificationTask(
            func_id=str(row["func_id"]),
            test_harness=str(row["test_harness"]),
            expected_tests=int(row["expected_tests"]),
            shared_header=str(row.get("shared_header", "")),
            opt_level=str(row.get("opt_level", "")),
        )
        for row in rows
    ]
    verifier = CVerifier(config=verifier_config)

    api_prompt_tokens: list[int] = []
    api_completion_tokens: list[int] = []
    finish_reasons_by_idx: list[str | None] | None = None
    api_error_count = 0

    if mode in ("raw_ghidra", "reference"):
        if mode == "raw_ghidra":
            responses = [str(row["ghidra_pseudo_c"]) for row in rows]
            model_name = "ghidra_headless"
        else:
            responses = [str(row["reference_c"]) for row in rows]
            model_name = "reference_c"

        results = verifier.verify_batch(
            list(zip(responses, tasks, strict=True)),
            max_workers=verifier_workers,
        )
        if predictions_path is not None:
            records = [
                _build_prediction_record(row, res, resp)
                for row, res, resp in zip(rows, results, responses, strict=True)
            ]
            _atomic_write_predictions(predictions_path, records)
    elif mode == "openai_api":
        if openai_config is None:
            raise ValueError("openai_config is required when mode='openai_api'")
        model_name = openai_config.model

        total = len(rows)
        has_existing_preds = (
            resume and predictions_path is not None and predictions_path.is_file()
        )
        cached_records = (
            _load_cached_predictions(predictions_path)
            if has_existing_preds and predictions_path is not None
            else {}
        )
        pending_api_count = sum(
            1 for row in rows if _row_key(row) not in cached_records
        )

        ordered_results: list[VerificationResult | None] = [None] * total
        ordered_responses: list[str] = [""] * total
        ordered_records: list[dict[str, Any] | None] = [None] * total
        prompt_tokens_by_idx: list[int | None] = [None] * total
        completion_tokens_by_idx: list[int | None] = [None] * total
        finish_reasons_by_idx = [None] * total

        lock = threading.Lock()
        done_count = 0
        running_reward_sum = 0.0
        running_pass_count = 0
        fetched_count = 0
        fetched_elapsed_sum = 0.0

        live_fh: TextIO | None = None
        if predictions_path is not None:
            predictions_path.parent.mkdir(parents=True, exist_ok=True)
            if has_existing_preds:
                add_nl = _needs_trailing_newline(predictions_path)
                live_fh = predictions_path.open("a", encoding="utf-8")
                if add_nl:
                    live_fh.write("\n")
                    live_fh.flush()
            else:
                live_fh = predictions_path.open("w", encoding="utf-8")

        def _process_row(idx: int) -> None:
            nonlocal done_count, api_error_count, running_reward_sum
            nonlocal running_pass_count, fetched_count, fetched_elapsed_sum

            row = rows[idx]
            msgs = messages_list[idx]
            task = tasks[idx]
            cached = cached_records.get(_row_key(row)) if has_existing_preds else None

            if cached is not None:
                resp = str(cached["response"])
                p_tok_raw = cached.get("prompt_tokens")
                c_tok_raw = cached.get("completion_tokens")
                p_tok = int(p_tok_raw) if isinstance(p_tok_raw, int) else None
                c_tok = int(c_tok_raw) if isinstance(c_tok_raw, int) else None
                fr_raw = cached.get("finish_reason")
                finish_reason = (
                    fr_raw.strip() if isinstance(fr_raw, str) and fr_raw.strip() else None
                )
                elapsed_raw = cached.get("elapsed_s")
                elapsed_s = float(elapsed_raw) if isinstance(elapsed_raw, (int, float)) else 0.0
                api_error = ""
                is_cached = True
            else:
                is_cached = False
                t0 = time.monotonic()
                try:
                    out = call_chat_completion(msgs, openai_config)
                    resp = out.raw_response_text
                    p_tok = out.prompt_tokens
                    c_tok = out.completion_tokens
                    finish_reason = out.finish_reason
                    api_error = ""
                except Exception as exc:
                    resp = ""
                    p_tok = None
                    c_tok = None
                    finish_reason = None
                    api_error = str(exc)
                elapsed_s = time.monotonic() - t0

            res = verifier.verify(resp, task)
            record = _build_prediction_record(
                row,
                res,
                resp,
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                finish_reason=finish_reason,
                elapsed_s=elapsed_s,
                api_error=api_error,
            )

            with lock:
                ordered_results[idx] = res
                ordered_responses[idx] = resp
                ordered_records[idx] = record
                prompt_tokens_by_idx[idx] = p_tok
                completion_tokens_by_idx[idx] = c_tok
                assert finish_reasons_by_idx is not None
                finish_reasons_by_idx[idx] = finish_reason

                done_count += 1
                if api_error:
                    api_error_count += 1
                running_reward_sum += res.reward
                if (
                    res.status == "ok"
                    and res.total_cases > 0
                    and res.passed_cases == res.total_cases
                ):
                    running_pass_count += 1
                if not is_cached:
                    fetched_count += 1
                    fetched_elapsed_sum += elapsed_s

                if live_fh is not None and not is_cached:
                    live_fh.write(json.dumps(record) + "\n")
                    live_fh.flush()

                if progress_stream is not None:
                    p_tok_str = str(p_tok) if p_tok is not None else "?"
                    c_tok_str = str(c_tok) if c_tok is not None else "?"
                    cached_tag = " [cached]" if is_cached else ""
                    if api_error:
                        cached_tag += " [api_error]"
                    running_mean = running_reward_sum / done_count
                    remaining_api = max(0, pending_api_count - fetched_count)
                    if fetched_count > 0 and remaining_api > 0:
                        eta_min = (fetched_elapsed_sum / fetched_count) * remaining_api / 60.0
                    else:
                        eta_min = 0.0
                    opt = row.get("opt_level", "")
                    cat = row.get("category", "")
                    progress_stream.write(
                        f"[{done_count}/{total}] {row['func_id']} ({opt}, {cat}) "
                        f"status={res.status} reward={res.reward:.2f} "
                        f"passed={res.passed_cases}/{res.total_cases} "
                        f"tok={p_tok_str}+{c_tok_str} {elapsed_s:.1f}s{cached_tag} | "
                        f"mean={running_mean:.3f} pass={running_pass_count}/{done_count} "
                        f"ETA={eta_min:.1f}m\n"
                    )
                    progress_stream.flush()

        try:
            if total <= 1 or api_concurrency <= 1:
                for idx in range(total):
                    _process_row(idx)
            else:
                with ThreadPoolExecutor(max_workers=api_concurrency) as pool:
                    futures = [pool.submit(_process_row, idx) for idx in range(total)]
                    for fut in as_completed(futures):
                        fut.result()
        finally:
            if live_fh is not None:
                live_fh.close()

        results = [res for res in ordered_results if res is not None]
        responses = ordered_responses
        if predictions_path is not None and len(results) == total:
            final_records = [rec for rec in ordered_records if rec is not None]
            _atomic_write_predictions(predictions_path, final_records)

        api_prompt_tokens = [tok for tok in prompt_tokens_by_idx if tok is not None]
        api_completion_tokens = [tok for tok in completion_tokens_by_idx if tok is not None]
    else:
        raise ValueError(f"Unsupported mode: {mode!r}")

    completion_chars = [len(resp) for resp in responses]
    report = compute_eval_report(
        rows,
        results,
        mode=mode,
        model_name=model_name,
        prompt_chars=prompt_chars,
        completion_chars=completion_chars,
        prompt_tokens=api_prompt_tokens or None,
        completion_tokens=api_completion_tokens or None,
        finish_reasons=finish_reasons_by_idx,
    )
    if mode == "openai_api":
        report["api_errors"] = api_error_count
    return report, results, responses


def build_parser() -> argparse.ArgumentParser:
    """Create CLI parser for baseline decompilation evaluation."""
    parser = argparse.ArgumentParser(
        prog="eval_baseline.evaluate",
        description=(
            "Evaluate Raw Ghidra, Reference C, or an OpenAI-compatible LLM on "
            "the decompilation holdout dataset."
        ),
    )
    parser.add_argument(
        "--dataset",
        required=True,
        type=str,
        help=(
            "Input local JSONL path or Hugging Face Hub dataset spec "
            "(e.g. 'johmaru/gemma-decompile-eval:standard' or 'johmaru/gemma-decompile-eval:hard')."
        ),
    )
    parser.add_argument(
        "--dataset-config",
        type=str,
        default=None,
        help="Optional HF Hub dataset config name (e.g. 'standard' or 'hard'), overriding ':config'.",
    )
    parser.add_argument(
        "--dataset-split",
        type=str,
        default=None,
        help=(
            "Optional HF Hub dataset split overriding '@split' when --dataset is a Hub repo "
            "(defaults to 'test' when neither is given)."
        ),
    )
    parser.add_argument(
        "--mode",
        required=True,
        choices=("raw_ghidra", "reference", "openai_api"),
        help="Evaluation mode.",
    )
    parser.add_argument("--output-json", type=Path, default=None, help="Output JSON report path.")
    parser.add_argument("--output-md", type=Path, default=None, help="Output Markdown report path.")
    parser.add_argument(
        "--output-predictions",
        type=Path,
        default=None,
        help="Optional per-sample prediction + verifier output JSONL path.",
    )
    parser.add_argument(
        "--opt-level",
        action="append",
        choices=("O0", "O1", "O2", "O3"),
        default=None,
        help="Filter rows to matching optimization level(s) before applying --limit.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Evaluate only the first N rows.")
    parser.add_argument("--workers", type=int, default=None, help="Parallel verifier threads.")
    parser.add_argument(
        "--require-fence",
        action="store_true",
        help="Require Markdown code fences during C extraction.",
    )
    parser.add_argument("--compiler", type=str, default=None, help="Explicit clang path.")
    parser.add_argument("--base-url", type=str, default=None, help="OpenAI-compatible base URL.")
    parser.add_argument("--model", type=str, default=None, help="Served model identifier.")
    parser.add_argument(
        "--api-key-env",
        type=str,
        default="OPENAI_API_KEY",
        help="Environment variable holding API key (falls back to EMPTY for local servers).",
    )
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature.")
    parser.add_argument("--seed", type=int, default=None, help="Optional sampling seed forwarded to the API.")
    parser.add_argument("--top-p", type=float, default=None, help="Optional nucleus top_p.")
    parser.add_argument("--top-k", type=int, default=None, help="Optional top_k sampling.")
    parser.add_argument("--max-tokens", type=int, default=2048, help="Max generation tokens.")
    parser.add_argument("--concurrency", type=int, default=4, help="Concurrent API requests.")
    parser.add_argument("--timeout", type=float, default=120.0, help="API timeout in seconds.")
    parser.add_argument(
        "--extra-body-json",
        type=str,
        default=None,
        help="Optional JSON object merged into every Chat Completions request body.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse non-error predictions from --output-predictions keyed by (func_id, opt_level).",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-sample progress output on stderr.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for baseline evaluation."""
    args = build_parser().parse_args(argv)
    openai_cfg: OpenAIChatConfig | None = None
    if args.mode == "openai_api":
        if not args.base_url or not args.model:
            raise ValueError("--base-url and --model are required when --mode=openai_api")
        extra_body: dict[str, Any] = {}
        if args.extra_body_json:
            parsed_extra = json.loads(args.extra_body_json)
            if not isinstance(parsed_extra, dict):
                raise ValueError("--extra-body-json must decode to a JSON object")
            extra_body.update(parsed_extra)
        if args.top_p is not None:
            extra_body["top_p"] = args.top_p
        if args.top_k is not None:
            extra_body["top_k"] = args.top_k
        if args.seed is not None:
            extra_body["seed"] = args.seed
        api_key = resolve_eval_api_key(args.base_url, args.api_key_env)
        openai_cfg = OpenAIChatConfig(
            base_url=args.base_url,
            model=args.model,
            api_key=api_key,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            timeout_s=args.timeout,
            extra_body=extra_body or None,
        )

    rows = load_eval_dataset(
        args.dataset,
        config=args.dataset_config,
        split=args.dataset_split,
        limit=None if args.opt_level else args.limit,
    )
    if args.opt_level:
        allowed_opts = set(args.opt_level)
        rows = [row for row in rows if str(row.get("opt_level", "")) in allowed_opts]
        if args.limit is not None:
            rows = rows[: args.limit]

    verifier_cfg = VerifierConfig(
        compiler=args.compiler,
        require_code_fence=args.require_fence,
    )
    progress_stream = None if args.quiet else sys.stderr
    report, _results, _responses = evaluate_rows(
        rows,
        mode=args.mode,
        verifier_config=verifier_cfg,
        openai_config=openai_cfg,
        verifier_workers=args.workers,
        api_concurrency=args.concurrency,
        predictions_path=args.output_predictions,
        resume=args.resume,
        progress_stream=progress_stream,
    )
    md_text = render_markdown_report(report)

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.output_md is not None:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(md_text, encoding="utf-8")

    sys.stdout.write(md_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
