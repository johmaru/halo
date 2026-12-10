"""Collect verified Teacher & Student rollouts via local llama-server or OpenRouter."""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from prompts.decompile import SYSTEM_PROMPT, build_decompile_messages
from verifier.extractor import strip_thinking_blocks
from verifier.models import VerificationTask, VerifierConfig
from verifier.verifier import CVerifier

from scripts.eval_baseline.evaluate import load_jsonl_dataset
from scripts.eval_baseline.openai_client import (
    OpenAIChatConfig,
    call_chat_completion,
    call_chat_completion_n,
)

from .endpoint import (
    EndpointSpec,
    add_endpoint_cli_args,
    endpoint_spec_from_args,
    validate_open_weight_model,
)
from .leak_gate import validate_c11_prompt_compliance

_THOUGHT_MARKERS: tuple[str, ...] = (
    "<|channel>thought",
    "<channel|>",
    "<|thought>",
    "<think>",
    "</think>",
    "<thought>",
    "</thought>",
)


def has_thought_markers(text: str) -> bool:
    """Return True if any reasoning block delimiter remains in ``text``."""
    return any(marker in text for marker in _THOUGHT_MARKERS)


def format_clean_fenced_c(extracted_code: str | None) -> str:
    """Format extracted C source inside a canonical single ```` ```c ```` block."""
    if not extracted_code or not extracted_code.strip():
        return ""
    return f"```c\n{extracted_code.strip()}\n```"


def extract_visible_fallback_text(raw_response: str) -> str:
    """Return non-thinking visible response text when C extraction failed."""
    visible, _ = strip_thinking_blocks(raw_response)
    cleaned = visible
    for marker in _THOUGHT_MARKERS:
        cleaned = cleaned.replace(marker, "")
    return cleaned.strip()


def _task_from_row(row: dict[str, Any]) -> VerificationTask:
    return VerificationTask(
        func_id=str(row["func_id"]),
        test_harness=str(row["test_harness"]),
        expected_tests=int(row["expected_tests"]),
        shared_header=str(row.get("shared_header") or ""),
        opt_level=str(row.get("opt_level") or ""),
    )


def _score_rollout_output(
    *,
    row: dict[str, Any],
    role: str,
    model_name: str,
    sample_index: int,
    raw_response: str,
    prompt_tokens: int | None,
    completion_tokens: int | None,
    finish_reason: str | None = None,
    elapsed_s: float,
    api_error: str,
    verifier: CVerifier,
) -> dict[str, Any]:
    task = _task_from_row(row)
    res = verifier.verify(raw_response if not api_error else "", task)
    clean_fenced_c = format_clean_fenced_c(res.extracted_code)
    compliance_issues = (
        validate_c11_prompt_compliance(res.extracted_code) if res.extracted_code else []
    )
    thought_leaked = has_thought_markers(clean_fenced_c)
    norm_finish_reason = (
        finish_reason.strip()
        if isinstance(finish_reason, str) and finish_reason.strip()
        else None
    )
    is_truncated = norm_finish_reason is not None and norm_finish_reason.lower() == "length"
    # Truncated generations (finish_reason == "length") must never receive positive reward
    # even if an earlier closed ```c ... ``` fence was extracted before hitting max_tokens.
    reward = 0.0 if is_truncated else float(res.reward)
    is_perfect = (
        not api_error
        and not is_truncated
        and reward == 1.0
        and res.compiled
        and res.warning_count == 0
        and not res.ghidra_artifacts
        and res.passed_cases == res.total_cases > 0
        and not compliance_issues
        and not thought_leaked
    )
    return {
        "func_id": str(row["func_id"]),
        "symbol_name": str(row.get("symbol_name", "")),
        "opt_level": str(row.get("opt_level", "")),
        "category": str(row.get("category", "")),
        "role": role,
        "model": model_name,
        "sample_index": sample_index,
        "reward": reward,
        "perfect_clean": bool(is_perfect),
        "finish_reason": norm_finish_reason,
        "truncated": bool(is_truncated),
        "status": res.status,
        "compiled": bool(res.compiled),
        "warning_count": int(res.warning_count),
        "ghidra_artifacts": list(res.ghidra_artifacts),
        "safety_violations": list(res.safety_violations),
        "compliance_violations": compliance_issues,
        "passed_cases": int(res.passed_cases),
        "total_cases": int(res.total_cases),
        "raw_response": raw_response,
        "extracted_code": res.extracted_code or "",
        "clean_fenced_c": clean_fenced_c,
        "visible_fallback_text": extract_visible_fallback_text(raw_response),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "elapsed_s": round(elapsed_s, 3),
        "api_error": api_error,
    }


def _atomic_write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec) + "\n")
    os.replace(tmp, path)


def build_rollout_messages(row: dict[str, Any]) -> list[dict[str, str]]:
    """Build chat messages for rollout sampling, prepending ``SYSTEM_PROMPT`` when absent."""
    raw_prompt = row.get("prompt")
    if isinstance(raw_prompt, list) and raw_prompt:
        messages = [dict(m) for m in raw_prompt]
        has_system = any(str(m.get("role", "")).strip().lower() == "system" for m in messages)
        if not has_system:
            messages.insert(0, {"role": "system", "content": SYSTEM_PROMPT})
        return messages
    return build_decompile_messages(
        symbol_name=str(row["symbol_name"]),
        asm=str(row["asm"]),
        ghidra_pseudo_c=str(row["ghidra_pseudo_c"]),
    )


def _sample_single_rollout(
    row: dict[str, Any],
    *,
    role: str,
    sample_index: int,
    chat_config: OpenAIChatConfig,
    verifier: CVerifier,
) -> dict[str, Any]:
    messages = build_rollout_messages(row)
    t0 = time.perf_counter()
    raw_response = ""
    prompt_toks: int | None = None
    comp_toks: int | None = None
    finish_reason: str | None = None
    api_error = ""
    try:
        out = call_chat_completion(messages, chat_config)
        raw_response = out.raw_response_text
        prompt_toks = out.prompt_tokens
        comp_toks = out.completion_tokens
        finish_reason = out.finish_reason
    except Exception as exc:
        api_error = str(exc)
    elapsed_s = time.perf_counter() - t0
    return _score_rollout_output(
        row=row,
        role=role,
        model_name=chat_config.model,
        sample_index=sample_index,
        raw_response=raw_response,
        prompt_tokens=prompt_toks,
        completion_tokens=comp_toks,
        finish_reason=finish_reason,
        elapsed_s=elapsed_s,
        api_error=api_error,
        verifier=verifier,
    )


def collect_teacher_rollouts(
    tasks: list[dict[str, Any]],
    *,
    endpoint_spec: EndpointSpec,
    output_path: Path,
    n_samples: int = 3,
    stop_on_perfect: bool = True,
    concurrency: int = 1,
    verifier: CVerifier,
    resume: bool = False,
) -> list[dict[str, Any]]:
    """Collect verified Teacher rollouts, stopping early per task once a clean 1.0 hits."""
    validate_open_weight_model(endpoint_spec.model)
    chat_config = endpoint_spec.to_openai_config()

    existing: list[dict[str, Any]] = []
    if resume and output_path.is_file():
        existing = [r for r in load_jsonl_dataset(output_path) if not r.get("api_error")]

    by_task: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for rec in existing:
        by_task.setdefault((str(rec["func_id"]), str(rec.get("opt_level", ""))), []).append(rec)

    pending_tasks: list[dict[str, Any]] = []
    for task_row in tasks:
        key = (str(task_row["func_id"]), str(task_row.get("opt_level", "")))
        prior = by_task.get(key, [])
        has_perfect = any(bool(r.get("perfect_clean")) for r in prior)
        if stop_on_perfect and has_perfect:
            continue
        if len(prior) >= n_samples:
            continue
        pending_tasks.append(task_row)

    all_records = list(existing)
    lock = threading.Lock()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if (resume and output_path.is_file()) else "w"
    start_time = time.perf_counter()

    def _run_task(task_row: dict[str, Any]) -> list[dict[str, Any]]:
        key = (str(task_row["func_id"]), str(task_row.get("opt_level", "")))
        prior_idxs = {int(r.get("sample_index", -1)) for r in by_task.get(key, [])}
        produced: list[dict[str, Any]] = []
        for idx in range(n_samples):
            if idx in prior_idxs:
                continue
            rec = _sample_single_rollout(
                task_row,
                role="teacher",
                sample_index=idx,
                chat_config=chat_config,
                verifier=verifier,
            )
            produced.append(rec)
            if stop_on_perfect and rec["perfect_clean"]:
                break
        return produced

    with (
        output_path.open(mode, encoding="utf-8") as fh,
        ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool,
    ):
        futs = {pool.submit(_run_task, row): row for row in pending_tasks}
        for done_cnt, fut in enumerate(as_completed(futs), start=1):
            batch = fut.result()
            with lock:
                for rec in batch:
                    all_records.append(rec)
                    fh.write(json.dumps(rec) + "\n")
                fh.flush()
            elapsed = time.perf_counter() - start_time
            eta = (elapsed / done_cnt) * max(0, len(pending_tasks) - done_cnt)
            print(  # noqa: T201
                f"[teacher {done_cnt}/{len(pending_tasks)}] "
                f"records={len(all_records)} eta={eta:.0f}s",
                file=sys.stderr,
                flush=True,
            )

    def _sort_key(r: dict[str, Any]) -> tuple[str, str, int]:
        return (
            str(r["func_id"]),
            str(r.get("opt_level", "")),
            int(r.get("sample_index", 0)),
        )

    all_records.sort(key=_sort_key)
    _atomic_write_jsonl(output_path, all_records)
    return all_records


def _sample_batched_rollouts(
    row: dict[str, Any],
    *,
    role: str,
    sample_indices: list[int],
    chat_config: OpenAIChatConfig,
    verifier: CVerifier,
    verify_pool: ThreadPoolExecutor | None = None,
) -> list[dict[str, Any]]:
    """Sample ``len(sample_indices)`` completions in ONE shared-prefill API call and score them."""
    messages = build_rollout_messages(row)
    t0 = time.perf_counter()
    outputs: list[Any] = []
    api_error = ""
    try:
        outputs = call_chat_completion_n(messages, chat_config, n=len(sample_indices))
    except Exception as exc:
        api_error = str(exc)
    elapsed_s = time.perf_counter() - t0
    per_sample_elapsed = elapsed_s / max(1, len(sample_indices))

    if api_error:
        return [
            _score_rollout_output(
                row=row,
                role=role,
                model_name=chat_config.model,
                sample_index=idx,
                raw_response="",
                prompt_tokens=None,
                completion_tokens=None,
                finish_reason=None,
                elapsed_s=per_sample_elapsed,
                api_error=api_error,
                verifier=verifier,
            )
            for idx in sample_indices
        ]

    def _score_one(idx: int, out: Any) -> dict[str, Any]:
        return _score_rollout_output(
            row=row,
            role=role,
            model_name=chat_config.model,
            sample_index=idx,
            raw_response=out.raw_response_text,
            prompt_tokens=out.prompt_tokens,
            completion_tokens=out.completion_tokens,
            finish_reason=out.finish_reason,
            elapsed_s=per_sample_elapsed,
            api_error="",
            verifier=verifier,
        )

    if verify_pool is not None and len(sample_indices) > 1:
        futs = [
            verify_pool.submit(_score_one, idx, out)
            for idx, out in zip(sample_indices, outputs, strict=True)
        ]
        return [f.result() for f in futs]
    return [_score_one(idx, out) for idx, out in zip(sample_indices, outputs, strict=True)]


def collect_student_rollouts(
    tasks: list[dict[str, Any]],
    *,
    endpoint_spec: EndpointSpec,
    output_path: Path,
    n_samples: int = 6,
    concurrency: int = 1,
    verifier: CVerifier,
    resume: bool = False,
    batch_n: bool = False,
    verify_workers: int | None = None,
) -> list[dict[str, Any]]:
    """Sample K Student rollouts per task and score every completion with ``CVerifier``."""
    validate_open_weight_model(endpoint_spec.model)
    chat_config = endpoint_spec.to_openai_config()

    existing: list[dict[str, Any]] = []
    if resume and output_path.is_file():
        existing = [r for r in load_jsonl_dataset(output_path) if not r.get("api_error")]

    existing_keys = {
        (str(r["func_id"]), str(r.get("opt_level", "")), int(r.get("sample_index", -1)))
        for r in existing
    }

    all_records = list(existing)
    lock = threading.Lock()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if (resume and output_path.is_file()) else "w"
    start_time = time.perf_counter()

    if batch_n:
        pending_groups: list[tuple[dict[str, Any], list[int]]] = []
        for row in tasks:
            fid = str(row["func_id"])
            opt = str(row.get("opt_level", ""))
            missing = [idx for idx in range(n_samples) if (fid, opt, idx) not in existing_keys]
            if missing:
                pending_groups.append((row, missing))

        total_samples = sum(len(m) for _, m in pending_groups)
        resolved_verify_workers = (
            max(1, verify_workers)
            if verify_workers is not None
            else min(32, max(8, os.cpu_count() or 8))
        )
        done_samples = 0
        with (
            output_path.open(mode, encoding="utf-8") as fh,
            ThreadPoolExecutor(max_workers=resolved_verify_workers) as verify_pool,
            ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool,
        ):
            futs = {
                pool.submit(
                    _sample_batched_rollouts,
                    row,
                    role="student",
                    sample_indices=missing,
                    chat_config=chat_config,
                    verifier=verifier,
                    verify_pool=verify_pool,
                ): (row["func_id"], row.get("opt_level", ""), len(missing))
                for row, missing in pending_groups
            }
            for done_tasks, fut in enumerate(as_completed(futs), start=1):
                batch_recs = fut.result()
                with lock:
                    for rec in batch_recs:
                        all_records.append(rec)
                        fh.write(json.dumps(rec) + "\n")
                    fh.flush()
                    done_samples += len(batch_recs)
                if done_tasks % 5 == 0 or done_tasks == len(pending_groups):
                    elapsed = time.perf_counter() - start_time
                    eta = (elapsed / done_tasks) * max(0, len(pending_groups) - done_tasks)
                    n_pass = sum(
                        1
                        for r in batch_recs
                        if not r.get("truncated")
                        and r.get("compiled")
                        and r.get("status") == "ok"
                        and int(r.get("total_cases") or 0) > 0
                        and int(r.get("passed_cases") or 0) == int(r.get("total_cases") or 0)
                    )
                    print(  # noqa: T201
                        f"[student-batch {done_tasks}/{len(pending_groups)} tasks, "
                        f"{done_samples}/{total_samples} samples] "
                        f"last_pass={n_pass}/{len(batch_recs)} eta={eta:.0f}s",
                        file=sys.stderr,
                        flush=True,
                    )
    else:
        work: list[tuple[dict[str, Any], int]] = []
        for row in tasks:
            fid = str(row["func_id"])
            opt = str(row.get("opt_level", ""))
            for idx in range(n_samples):
                if (fid, opt, idx) not in existing_keys:
                    work.append((row, idx))

        with (
            output_path.open(mode, encoding="utf-8") as fh,
            ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool,
        ):
            futs = {
                pool.submit(
                    _sample_single_rollout,
                    row,
                    role="student",
                    sample_index=idx,
                    chat_config=chat_config,
                    verifier=verifier,
                ): (row["func_id"], row.get("opt_level", ""), idx)
                for row, idx in work
            }
            for done_cnt, fut in enumerate(as_completed(futs), start=1):
                rec = fut.result()
                with lock:
                    all_records.append(rec)
                    fh.write(json.dumps(rec) + "\n")
                    fh.flush()
                if done_cnt % 5 == 0 or done_cnt == len(work):
                    elapsed = time.perf_counter() - start_time
                    eta = (elapsed / done_cnt) * max(0, len(work) - done_cnt)
                    print(  # noqa: T201
                        f"[student {done_cnt}/{len(work)}] reward={rec['reward']:.2f} "
                        f"eta={eta:.0f}s",
                        file=sys.stderr,
                        flush=True,
                    )

    def _sort_key(r: dict[str, Any]) -> tuple[str, str, int]:
        return (
            str(r["func_id"]),
            str(r.get("opt_level", "")),
            int(r.get("sample_index", 0)),
        )

    all_records.sort(key=_sort_key)
    _atomic_write_jsonl(output_path, all_records)
    return all_records


def build_parser() -> argparse.ArgumentParser:
    """Create CLI parser for Teacher and Student rollout generation."""
    parser = argparse.ArgumentParser(
        prog="train_prep.generate_rollouts",
        description=(
            "Collect verified Teacher (SFT / GRPO anchor) and Student (Offline GRPO) "
            "rollouts via local llama-server or remote OpenRouter/vLLM endpoints."
        ),
    )
    parser.add_argument(
        "--mode",
        choices=("teacher", "student", "both"),
        required=True,
        help="Which rollout collection pipeline(s) to run.",
    )
    parser.add_argument(
        "--tasks",
        type=Path,
        default=Path("data/train/decompile_tasks.jsonl"),
        help="Input decompilation tasks JSONL (default: data/train/decompile_tasks.jsonl).",
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="Optional cap on tasks to process."
    )
    parser.add_argument(
        "--teacher-output",
        type=Path,
        default=Path("data/train/rollouts_teacher.jsonl"),
        help="Output Teacher rollouts JSONL (default: data/train/rollouts_teacher.jsonl).",
    )
    parser.add_argument(
        "--student-output",
        type=Path,
        default=Path("data/train/rollouts_student.jsonl"),
        help="Output Student rollouts JSONL (default: data/train/rollouts_student.jsonl).",
    )
    parser.add_argument(
        "--concurrency", type=int, default=1, help="Concurrent API requests (default: 1)."
    )
    parser.add_argument(
        "--resume", action="store_true", help="Resume from existing rollout JSONLs."
    )
    parser.add_argument(
        "--compile-timeout", type=float, default=15.0, help="Clang compile timeout seconds."
    )
    parser.add_argument(
        "--run-timeout", type=float, default=5.0, help="Test binary run timeout seconds."
    )
    parser.add_argument("--compiler", default=None, help="Optional explicit clang binary path.")

    add_endpoint_cli_args(
        parser,
        "teacher",
        default_base_url="http://127.0.0.1:8083/v1",
        default_model="google/gemma-4-31b-it",
        default_api_key_env="OPENROUTER_API_KEY",
        default_temperature=0.7,
        default_max_tokens=12288,
        default_timeout=600.0,
    )
    parser.add_argument(
        "--teacher-n-samples",
        type=int,
        default=3,
        help="Max Teacher samples/task (default: 3).",
    )
    parser.add_argument(
        "--stop-on-perfect",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Stop sampling a task as soon as Teacher hits reward == 1.0 (default: True).",
    )

    add_endpoint_cli_args(
        parser,
        "student",
        default_base_url="http://127.0.0.1:8083/v1",
        default_model="google/gemma-4-E4B-it",
        default_api_key_env="OPENROUTER_API_KEY",
        default_temperature=1.0,
        default_max_tokens=6144,
        default_timeout=300.0,
    )
    parser.add_argument(
        "--student-n-samples",
        type=int,
        default=6,
        help="Student samples/task (default: 6).",
    )
    parser.add_argument(
        "--student-batch-n",
        action="store_true",
        help=(
            "Send 1 shared-prefill request per task with OpenAI n=K instead of K separate calls."
        ),
    )
    parser.add_argument(
        "--verify-workers",
        type=int,
        default=None,
        help="Worker threads for parallel CVerifier compilation/execution under --student-batch-n.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for Teacher & Student rollout generation."""
    args = build_parser().parse_args(argv)
    tasks = load_jsonl_dataset(args.tasks, limit=args.limit)
    verifier = CVerifier(
        VerifierConfig(
            compiler=args.compiler,
            compile_timeout_s=args.compile_timeout,
            run_timeout_s=args.run_timeout,
        )
    )

    if args.mode in ("teacher", "both"):
        t_spec = endpoint_spec_from_args(args, "teacher")
        t_recs = collect_teacher_rollouts(
            tasks,
            endpoint_spec=t_spec,
            output_path=args.teacher_output,
            n_samples=args.teacher_n_samples,
            stop_on_perfect=args.stop_on_perfect,
            concurrency=args.concurrency,
            verifier=verifier,
            resume=args.resume,
        )
        print(f"Teacher rollouts saved: {len(t_recs)} -> {args.teacher_output}")  # noqa: T201

    if args.mode in ("student", "both"):
        s_spec = endpoint_spec_from_args(args, "student")
        s_recs = collect_student_rollouts(
            tasks,
            endpoint_spec=s_spec,
            output_path=args.student_output,
            n_samples=args.student_n_samples,
            concurrency=args.concurrency,
            verifier=verifier,
            resume=args.resume,
            batch_n=bool(args.student_batch_n),
            verify_workers=args.verify_workers,
        )
        print(f"Student rollouts saved: {len(s_recs)} -> {args.student_output}")  # noqa: T201

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
