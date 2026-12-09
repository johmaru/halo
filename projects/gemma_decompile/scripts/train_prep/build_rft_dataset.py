"""Build purified on-policy Rejection Sampling Fine-Tuning (RFT) dataset for Gemma-4 26B-A4B.

Selects loop-free, zero-warning, clean-stopping on-policy trajectories from Student K=6 rollouts:
- Prioritizes single-fence (``c_blocks == 1``) clean solutions; falls back to loop-free
  ``c_blocks == 2`` (<= ``max_b2_chars``) only when a task has zero clean ``c_blocks == 1`` passes.
- Rejects ``c_blocks >= 3`` multi-draft trajectories and any trajectory containing repeated
  inline ``//`` or ``*`` comment loops.
- Selects median-length clean completion per task (shorter of 2 on ties) to prevent both
  ultra-short no-comment collapse and verbose rambling.
- Retains all qualifying ``1 <= pass <= K-1`` tasks plus a stratified O1/O2/O3 replay subset
  (~25%) of ``K/K all_pass`` tasks at median length.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from scripts.eval_baseline.evaluate import load_jsonl_dataset

from .build_halo_datasets import (
    DEFAULT_MAX_PROMPT_CHARS,
    _normalize_chat_messages,
    _save_hf_dataset_dict,
    load_split_manifest,
    validate_offline_grpo_name,
)
from .endpoint import validate_open_weight_model
from .generate_rollouts import build_rollout_messages, has_thought_markers
from .leak_gate import DEFAULT_HOLDOUT_MANIFESTS, assert_no_holdout_leaks

_FENCE_BLOCK_RE = re.compile(r"```[a-zA-Z0-9_+-]*[ \t]*\r?\n(.*?)```", re.DOTALL)
DEFAULT_RFT_NAME = "rft_26b"
DEFAULT_ALL_PASS_REPLAY_RATIO = 0.25
DEFAULT_MAX_B2_CHARS = 12000


def _atomic_write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    os.replace(tmp, path)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def count_code_blocks(text: str) -> int:
    """Count fenced code blocks in a completion."""
    return len(_FENCE_BLOCK_RE.findall(text))


def has_comment_repetition_loop(text: str) -> bool:
    """Return True if inline ``//`` or block-comment lines exhibit repetition loops."""
    comment_lines: list[str] = []
    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if (stripped.startswith("//") or stripped.startswith("*")) and len(stripped) >= 8:
            comment_lines.append(stripped)
    if not comment_lines:
        return False
    if Counter(comment_lines).most_common(1)[0][1] >= 3:
        return True
    return any(a == b for a, b in zip(comment_lines, comment_lines[1:], strict=False))


def is_clean_stop_pass(rec: Mapping[str, Any]) -> bool:
    """Return True iff rollout passed all tests cleanly (0-warn, Ghidra-clean, normal stop)."""
    if rec.get("api_error"):
        return False
    finish_reason = str(rec.get("finish_reason") or "").strip().lower()
    if finish_reason != "stop" or bool(rec.get("truncated")):
        return False
    if not bool(rec.get("compiled")):
        return False
    if str(rec.get("status") or "").strip().lower() != "ok":
        return False
    total_cases = int(rec.get("total_cases") or 0)
    passed_cases = int(rec.get("passed_cases") or 0)
    if total_cases <= 0 or passed_cases != total_cases:
        return False
    if int(rec.get("warning_count") or 0) != 0:
        return False
    if (
        bool(rec.get("ghidra_artifacts"))
        or bool(rec.get("safety_violations"))
        or bool(rec.get("compliance_violations"))
    ):
        return False
    if float(rec.get("reward") or 0.0) < 1.0 - 1e-6:
        return False
    raw = str(rec.get("raw_response") or "").strip()
    return bool(raw) and not has_thought_markers(raw)


def _is_any_pass(rec: Mapping[str, Any]) -> bool:
    if rec.get("api_error"):
        return False
    if str(rec.get("finish_reason") or "").strip().lower() == "length" or bool(rec.get("truncated")):
        return False
    tot = int(rec.get("total_cases") or 0)
    passed = int(rec.get("passed_cases") or 0)
    return str(rec.get("status") or "").strip().lower() == "ok" and tot > 0 and passed == tot


def select_purified_rft_candidate(
    group: Sequence[Mapping[str, Any]],
    *,
    max_b2_chars: int = DEFAULT_MAX_B2_CHARS,
) -> tuple[dict[str, Any], int] | None:
    """Select median-length purified clean trajectory from one task's rollouts.

    Returns ``(record, c_blocks)`` or ``None`` if no clean loop-free candidate exists.
    """
    b1: list[dict[str, Any]] = []
    b2: list[dict[str, Any]] = []
    for rec in group:
        if not is_clean_stop_pass(rec):
            continue
        raw = str(rec.get("raw_response") or "").strip()
        if has_comment_repetition_loop(raw):
            continue
        n_blocks = count_code_blocks(raw)
        if n_blocks == 1:
            b1.append(dict(rec))
        elif n_blocks == 2 and len(raw) <= max_b2_chars:
            b2.append(dict(rec))

    pool = b1 if b1 else b2
    chosen_blocks = 1 if b1 else 2
    if not pool:
        return None
    pool.sort(
        key=lambda r: (
            len(str(r.get("raw_response") or "").strip()),
            int(r.get("sample_index", 0)),
        )
    )
    # Exact median; for even N (including N=2), selects lower median (index (N-1)//2).
    median_idx = (len(pool) - 1) // 2
    return pool[median_idx], chosen_blocks


def _stratified_sample_by_opt_level(
    rows: Sequence[dict[str, Any]],
    *,
    ratio: float,
    seed: int,
) -> list[dict[str, Any]]:
    """Deterministically sample ``ratio`` of rows stratified evenly by ``opt_level``."""
    if ratio <= 0.0 or not rows:
        return []
    if ratio >= 1.0:
        return list(rows)

    by_opt: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_opt[str(row.get("opt_level") or "unknown")].append(row)

    target_total = max(1, round(len(rows) * ratio))
    opts = sorted(by_opt.keys())
    rng = random.Random(seed)
    for opt in opts:
        by_opt[opt].sort(key=lambda r: (str(r["func_id"]), str(r.get("opt_level", ""))))
        rng.shuffle(by_opt[opt])

    selected: list[dict[str, Any]] = []
    base_quota, rem = divmod(target_total, len(opts))
    quotas = {opt: base_quota + (1 if idx < rem else 0) for idx, opt in enumerate(opts)}
    leftovers: list[dict[str, Any]] = []
    for opt in opts:
        take = min(quotas[opt], len(by_opt[opt]))
        selected.extend(by_opt[opt][:take])
        leftovers.extend(by_opt[opt][take:])
    if len(selected) < target_total and leftovers:
        rng.shuffle(leftovers)
        selected.extend(leftovers[: target_total - len(selected)])
    selected.sort(key=lambda r: (str(r["func_id"]), str(r.get("opt_level", ""))))
    return selected


def build_rft_dataset(
    *,
    tasks_path: Path,
    student_rollouts_path: Path,
    split_manifest_path: Path,
    output_dir: Path,
    name: str = DEFAULT_RFT_NAME,
    all_pass_replay_ratio: float = DEFAULT_ALL_PASS_REPLAY_RATIO,
    max_b2_chars: int = DEFAULT_MAX_B2_CHARS,
    max_prompt_chars: int = DEFAULT_MAX_PROMPT_CHARS,
    seed: int = 42,
    manifest_paths: Sequence[Path] = DEFAULT_HOLDOUT_MANIFESTS,
    export_hf_datasets: bool = True,
    require_hf_datasets: bool = False,
) -> dict[str, Any]:
    """Build func_id-disjoint purified on-policy RFT SFT dataset from student rollouts."""
    resolved_name = validate_offline_grpo_name(name)
    if not (0.0 <= all_pass_replay_ratio <= 1.0):
        raise ValueError(f"all_pass_replay_ratio must be in [0, 1], got {all_pass_replay_ratio}")
    if max_b2_chars < 1:
        raise ValueError(f"max_b2_chars must be >= 1, got {max_b2_chars}")

    tasks = load_jsonl_dataset(tasks_path)
    if not tasks:
        raise ValueError(f"No tasks loaded from {tasks_path}")
    rollouts = load_jsonl_dataset(student_rollouts_path)
    if not rollouts:
        raise ValueError(f"No student rollouts loaded from {student_rollouts_path}")

    gate = assert_no_holdout_leaks(tasks, manifest_paths=manifest_paths, check_internal_dups=False)
    train_ids, val_ids = load_split_manifest(split_manifest_path)
    task_fids = {str(row["func_id"]) for row in tasks}
    unknown_fids = task_fids - (train_ids | val_ids)
    if unknown_fids:
        raise ValueError(
            f"Tasks contain {len(unknown_fids)} func_id(s) absent from split manifest "
            f"{split_manifest_path}: {sorted(unknown_fids)[:5]}"
        )

    student_models = {str(r["model"]).strip() for r in rollouts if str(r.get("model") or "").strip()}
    for model_name in sorted(student_models):
        validate_open_weight_model(model_name)
    primary_student_model = sorted(student_models)[0] if student_models else ""

    by_key: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for rec in rollouts:
        by_key[(str(rec["func_id"]), str(rec.get("opt_level", "")))].append(rec)

    mixed_train: list[dict[str, Any]] = []
    mixed_val: list[dict[str, Any]] = []
    all_pass_train_pool: list[dict[str, Any]] = []
    all_pass_val_pool: list[dict[str, Any]] = []

    dropped_prompt_len = 0
    dropped_zero_pass = 0
    dropped_purification = 0
    trunc_prone_recovered = 0
    c_block_counts: Counter[int] = Counter()

    for task in sorted(tasks, key=lambda r: (str(r["func_id"]), str(r.get("opt_level", "")))):
        fid = str(task["func_id"])
        opt = str(task.get("opt_level", ""))
        cat = str(task.get("category", ""))
        key = (fid, opt)
        is_val = fid in val_ids

        prompt_msgs = _normalize_chat_messages(build_rollout_messages(task))
        prompt_chars = sum(len(m["content"]) for m in prompt_msgs)
        if max_prompt_chars > 0 and prompt_chars > max_prompt_chars:
            dropped_prompt_len += 1
            continue

        grp = by_key.get(key, [])
        if not grp:
            dropped_zero_pass += 1
            continue
        num_pass = sum(1 for r in grp if _is_any_pass(r))
        if num_pass == 0:
            dropped_zero_pass += 1
            continue

        is_all_pass = num_pass >= len(grp)
        selected = select_purified_rft_candidate(grp, max_b2_chars=max_b2_chars)
        if selected is None:
            dropped_purification += 1
            continue
        rec, n_blocks = selected
        # For all_pass replay anchors, strictly require single-block clean solutions.
        if is_all_pass and n_blocks != 1:
            dropped_purification += 1
            continue

        assistant_text = str(rec["raw_response"]).strip()
        row = {
            "messages": [*prompt_msgs, {"role": "assistant", "content": assistant_text}],
            "func_id": fid,
            "opt_level": opt,
            "category": cat,
            "source": "on_policy_rft_all_pass_replay" if is_all_pass else "on_policy_rft_mixed",
            "student_model": str(rec.get("model") or primary_student_model),
            "c_blocks": n_blocks,
            "completion_chars": len(assistant_text),
        }

        if is_all_pass:
            (all_pass_val_pool if is_val else all_pass_train_pool).append(row)
        else:
            (mixed_val if is_val else mixed_train).append(row)
            if any(str(r.get("finish_reason") or "").strip().lower() == "length" for r in grp):
                trunc_prone_recovered += 1

    replay_train = _stratified_sample_by_opt_level(
        all_pass_train_pool, ratio=all_pass_replay_ratio, seed=seed
    )
    replay_val = _stratified_sample_by_opt_level(
        all_pass_val_pool, ratio=all_pass_replay_ratio, seed=seed + 1
    )

    train_rows = sorted(
        [*mixed_train, *replay_train],
        key=lambda r: (str(r["func_id"]), str(r.get("opt_level", ""))),
    )
    val_rows = sorted(
        [*mixed_val, *replay_val],
        key=lambda r: (str(r["func_id"]), str(r.get("opt_level", ""))),
    )

    assert {r["func_id"] for r in train_rows}.isdisjoint({r["func_id"] for r in val_rows})
    for row in train_rows + val_rows:
        c_block_counts[int(row["c_blocks"])] += 1

    output_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write_jsonl(output_dir / f"{resolved_name}_train.jsonl", train_rows)
    _atomic_write_jsonl(output_dir / f"{resolved_name}_val.jsonl", val_rows)

    hf_saved: dict[str, bool] = {}
    if export_hf_datasets:
        ds_key = f"{resolved_name}_dataset"
        hf_saved[ds_key] = _save_hf_dataset_dict(
            train_rows,
            val_rows,
            output_dir / ds_key,
            required=require_hf_datasets,
        )

    train_lens = sorted(int(r["completion_chars"]) for r in train_rows)
    replay_opt_counts = dict(sorted(Counter(str(r["opt_level"]) for r in replay_train).items()))
    summary: dict[str, Any] = {
        "rft_name": resolved_name,
        "student_model": primary_student_model,
        "holdout_functions_checked": gate.total_holdout_functions,
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "total_rows": len(train_rows) + len(val_rows),
        "mixed_train_rows": len(mixed_train),
        "mixed_val_rows": len(mixed_val),
        "all_pass_train_pool": len(all_pass_train_pool),
        "all_pass_val_pool": len(all_pass_val_pool),
        "all_pass_replay_train_rows": len(replay_train),
        "all_pass_replay_val_rows": len(replay_val),
        "all_pass_replay_train_by_opt": replay_opt_counts,
        "all_pass_replay_ratio": all_pass_replay_ratio,
        "trunc_prone_tasks_recovered": trunc_prone_recovered,
        "c_block_counts": {str(k): v for k, v in sorted(c_block_counts.items())},
        "dropped_max_prompt_chars": dropped_prompt_len,
        "dropped_zero_pass": dropped_zero_pass,
        "dropped_purification": dropped_purification,
        "train_completion_chars_p50": train_lens[len(train_lens) // 2] if train_lens else 0,
        "train_completion_chars_mean": (
            round(sum(train_lens) / len(train_lens), 1) if train_lens else 0.0
        ),
        "train_completion_chars_max": train_lens[-1] if train_lens else 0,
        "hf_datasets_exported": hf_saved,
    }
    _atomic_write_json(output_dir / f"{resolved_name}_summary.json", summary)
    return summary


def build_parser() -> argparse.ArgumentParser:
    """Create CLI parser for purified on-policy RFT dataset construction."""
    parser = argparse.ArgumentParser(
        prog="train_prep.build_rft_dataset",
        description="Build purified on-policy RFT SFT dataset from verified student rollouts.",
    )
    parser.add_argument("--tasks", type=Path, required=True, help="Input decompile tasks JSONL.")
    parser.add_argument(
        "--student-rollouts", type=Path, required=True, help="Input student K=6 rollouts JSONL."
    )
    parser.add_argument(
        "--split-manifest", type=Path, required=True, help="Pinned train/val func_id split JSON."
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("data/train"), help="Destination directory."
    )
    parser.add_argument(
        "--name", default=DEFAULT_RFT_NAME, help=f"Output dataset prefix (default: {DEFAULT_RFT_NAME})."
    )
    parser.add_argument(
        "--all-pass-replay-ratio",
        type=float,
        default=DEFAULT_ALL_PASS_REPLAY_RATIO,
        help=f"Stratified fraction of all_pass tasks kept as replay anchors (default: {DEFAULT_ALL_PASS_REPLAY_RATIO}).",
    )
    parser.add_argument(
        "--max-b2-chars",
        type=int,
        default=DEFAULT_MAX_B2_CHARS,
        help=f"Max completion chars for fallback c_blocks==2 trajectories (default: {DEFAULT_MAX_B2_CHARS}).",
    )
    parser.add_argument(
        "--max-prompt-chars",
        type=int,
        default=DEFAULT_MAX_PROMPT_CHARS,
        help=f"Drop tasks whose prompt exceeds this char limit (default: {DEFAULT_MAX_PROMPT_CHARS}).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic sampling seed.")
    parser.add_argument(
        "--export-hf-datasets",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Export DatasetDict directory via datasets.save_to_disk.",
    )
    parser.add_argument(
        "--require-hf-datasets",
        action="store_true",
        help="Fail if 'datasets' is unavailable.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    args = build_parser().parse_args(argv)
    summary = build_rft_dataset(
        tasks_path=args.tasks,
        student_rollouts_path=args.student_rollouts,
        split_manifest_path=args.split_manifest,
        output_dir=args.output_dir,
        name=args.name,
        all_pass_replay_ratio=args.all_pass_replay_ratio,
        max_b2_chars=args.max_b2_chars,
        max_prompt_chars=args.max_prompt_chars,
        seed=args.seed,
        export_hf_datasets=args.export_hf_datasets,
        require_hf_datasets=args.require_hf_datasets,
    )
    print(  # noqa: T201
        f"Built RFT dataset ({summary['rft_name']}) in {args.output_dir}: "
        f"train={summary['train_rows']} (mixed={summary['mixed_train_rows']} + "
        f"replay={summary['all_pass_replay_train_rows']}) val={summary['val_rows']} "
        f"c_blocks={summary['c_block_counts']} trunc_recovered={summary['trunc_prone_tasks_recovered']} "
        f"median_chars={summary['train_completion_chars_p50']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
