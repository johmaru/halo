"""Build func_id-split Halo datasets for SFT, Offline GRPO, and Environmental GRPO."""

from __future__ import annotations

import argparse
import json
import os
import random
import re
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from prompts.decompile import build_decompile_messages, build_user_prompt
from verifier.models import VerificationTask, VerifierConfig
from verifier.verifier import CVerifier

from scripts.eval_baseline.evaluate import load_jsonl_dataset

from .endpoint import validate_open_weight_model
from .generate_rollouts import format_clean_fenced_c, has_thought_markers
from .leak_gate import (
    DEFAULT_HOLDOUT_MANIFESTS,
    assert_no_holdout_leaks,
    validate_c11_prompt_compliance,
)

_C_FENCE_BLOCK_RE = re.compile(r"```c[ \t]*\r?\n(.*?)```", re.DOTALL)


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


def split_func_ids_by_category(
    tasks: Sequence[dict[str, Any]],
    *,
    val_ratio: float = 0.10,
    seed: int = 42,
) -> tuple[set[str], set[str]]:
    """Deterministically split unique ``func_id``s into disjoint train/val sets."""
    if not (0.0 < val_ratio < 1.0):
        raise ValueError(f"val_ratio must be in (0, 1), got {val_ratio}")

    cat_to_ids: dict[str, list[str]] = defaultdict(list)
    seen_ids: set[str] = set()
    for row in sorted(tasks, key=lambda r: (str(r.get("category", "")), str(r["func_id"]))):
        fid = str(row["func_id"])
        if fid in seen_ids:
            continue
        seen_ids.add(fid)
        cat_to_ids[str(row.get("category", "uncategorized"))].append(fid)

    if len(seen_ids) < 2:
        raise ValueError(
            f"Need >= 2 unique func_id values for train/val split, got {len(seen_ids)}"
        )

    rng = random.Random(seed)
    train_ids: set[str] = set()
    val_ids: set[str] = set()

    for cat in sorted(cat_to_ids):
        fids = list(cat_to_ids[cat])
        rng.shuffle(fids)
        if len(fids) == 1:
            train_ids.update(fids)
            continue
        n_val = round(len(fids) * val_ratio)
        if n_val == 0 and val_ratio > 0 and len(fids) >= 4:
            n_val = 1
        n_val = min(n_val, len(fids) - 1)
        val_ids.update(fids[:n_val])
        train_ids.update(fids[n_val:])

    if not val_ids:
        moved = sorted(train_ids)[0]
        train_ids.remove(moved)
        val_ids.add(moved)

    assert train_ids.isdisjoint(val_ids), "Train/val func_id overlap detected"
    return train_ids, val_ids


def _validate_teacher_clean_rollout(rec: dict[str, Any]) -> tuple[str, str] | None:
    """Return ``(clean_fenced_c, model_name)`` if a teacher rollout is clean reward == 1.0."""
    if rec.get("api_error"):
        return None
    if float(rec.get("reward", 0.0)) != 1.0:
        return None
    if not rec.get("compiled") or int(rec.get("warning_count", 1)) != 0:
        return None
    if rec.get("ghidra_artifacts") or rec.get("safety_violations"):
        return None
    fenced = str(rec.get("clean_fenced_c") or "").strip()
    if not fenced or has_thought_markers(fenced):
        return None
    blocks = _C_FENCE_BLOCK_RE.findall(fenced)
    if len(blocks) != 1 or not blocks[0].strip():
        return None
    if validate_c11_prompt_compliance(blocks[0]):
        return None
    return fenced, str(rec.get("model") or "")


def validate_reference_fallback(
    task: dict[str, Any],
    verifier: CVerifier,
) -> tuple[str | None, str]:
    """Verify raw ``reference_c`` meets strict single-fence C11 compliance & 1.0 score."""
    raw_ref = str(task.get("reference_c") or "").strip()
    if not raw_ref:
        return None, "empty reference_c"
    if "```" in raw_ref:
        return None, "reference_c unexpectedly contains markdown fence markers"

    fenced = format_clean_fenced_c(raw_ref)
    if len(_C_FENCE_BLOCK_RE.findall(fenced)) != 1:
        return None, "failed single-fence formatting"

    compliance_errors = validate_c11_prompt_compliance(raw_ref)
    if compliance_errors:
        return None, "; ".join(compliance_errors)

    vtask = VerificationTask(
        func_id=str(task["func_id"]),
        test_harness=str(task["test_harness"]),
        expected_tests=int(task["expected_tests"]),
        shared_header=str(task.get("shared_header") or ""),
        opt_level=str(task.get("opt_level") or ""),
    )
    res = verifier.verify(fenced, vtask)
    if (
        res.reward != 1.0
        or not res.compiled
        or res.warning_count != 0
        or bool(res.ghidra_artifacts)
        or res.total_cases < 1
        or res.passed_cases != res.total_cases
    ):
        return (
            None,
            f"verifier rejected reference_c: status={res.status} reward={res.reward:.2f} "
            f"warnings={res.warning_count} artifacts={res.ghidra_artifacts}",
        )
    return fenced, ""


def _save_hf_dataset_dict(
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    dest_dir: Path,
    *,
    required: bool,
) -> bool:
    """Save pre-split DatasetDict via ``datasets.save_to_disk`` if ``datasets`` is installed."""
    if not train_rows or not val_rows:
        return False
    try:
        from datasets import Dataset, DatasetDict  # noqa: PLC0415
    except ImportError:
        if required:
            raise ImportError(
                "HuggingFace 'datasets' package is required for DatasetDict export. "
                "Install with: uv sync --group train-prep"
            ) from None
        return False

    ds = DatasetDict(
        {
            "train": Dataset.from_list(train_rows),
            "test": Dataset.from_list(val_rows),
        }
    )
    dest_dir.parent.mkdir(parents=True, exist_ok=True)
    ds.save_to_disk(str(dest_dir))
    return True


def _render_summary_markdown(summary: dict[str, Any]) -> str:
    sft = summary["sft"]
    off = summary["offline_grpo"]
    env = summary["env_grpo"]
    teachers = summary.get("teacher_models") or []
    seed_counts = summary.get("seed_teacher_counts") or {}
    rollout_breakdown = summary.get("teacher_rollout_breakdown") or {}
    by_category = sft.get("by_category") or {}

    seed_prov_str = (
        ", ".join(f"`{m}`: {cnt}" for m, cnt in sorted(seed_counts.items())) or "N/A"
    )
    lines = [
        "# Halo Training Dataset Build Summary",
        "",
        f"- Open-Weight Provenance Policy: `{summary['open_weight_policy']}`",
        f"- Teacher Model (Primary): `{summary['teacher_model'] or 'N/A'}`",
        f"- Teacher Models: {', '.join(f'`{m}`' for m in teachers) or '`N/A`'}",
        f"- Seed Synthesis Provenance (unique funcs): {seed_prov_str}",
        f"- Student Model: `{summary['student_model'] or 'N/A'}`",
        f"- Leak Gate vs Holdout Functions: `{summary['holdout_functions_checked']}` (`0` leaks)",
        (
            f"- Unique Seed Functions: `{summary['total_functions']}` "
            f"(train=`{summary['train_functions']}`, val=`{summary['val_functions']}`, "
            f"disjoint=`{summary['train_val_disjoint']}`)"
        ),
        f"- Extracted Tasks: `{summary['total_tasks']}`",
        (
            f"- Max Prompt Chars / Est Tokens: `{summary['max_prompt_chars']}` / "
            f"`{summary['est_max_prompt_tokens']}`"
        ),
        "",
        "## Teacher Provenance Breakdown",
        "",
    ]
    if rollout_breakdown:
        lines.extend(
            [
                "| Model | Unique Tasks | Perfect (1.0) | Pass Rate | SFT Selected | "
                "Attempts | API Errors | Prompt/Comp Tokens |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for model_name, info in sorted(rollout_breakdown.items()):
            lines.append(
                f"| `{model_name}` | {info['unique_tasks']} | {info['perfect_clean_tasks']} | "
                f"{info['pass_rate'] * 100:.1f}% | {info['sft_selected_rows']} | "
                f"{info['attempts']} | {info['api_errors']} | "
                f"{info['prompt_tokens']:,} / {info['completion_tokens']:,} |"
            )
    else:
        lines.append("- No teacher rollout records present.")

    lines.extend(
        [
            "",
            "## SFT Dataset",
            "",
            (
                f"- Rows: train=`{sft['train_rows']}`, val=`{sft['val_rows']}`, "
                f"total=`{sft['total_rows']}`"
            ),
            f"- Teacher Verified (1.0): `{sft['teacher_count']}`",
            (
                f"- Reference Fallback: `{sft['fallback_count']}` "
                f"(ratio=`{sft['fallback_ratio']:.4f}`, "
                f"rejected=`{sft['fallback_rejected_count']}`, "
                f"enabled=`{sft['allow_reference_fallback']}`)"
            ),
            f"- Skipped Tasks (no valid 1.0): `{sft['skipped_count']}`",
        ]
    )
    if by_category:
        lines.extend(
            [
                "",
                "## Category Breakdown",
                "",
                "| Category | Total Tasks | SFT Rows | Pass Rate |",
                "|---|---:|---:|---:|",
            ]
        )
        for cat_name, cinfo in sorted(by_category.items()):
            lines.append(
                f"| `{cat_name}` | {cinfo['total_tasks']} | {cinfo['sft_rows']} | "
                f"{cinfo['pass_rate'] * 100:.1f}% |"
            )

    lines.extend(
        [
            "",
            "## Offline GRPO Dataset",
            "",
            f"- Group Size `K`: `{off['group_size']}`",
            (
                f"- Rows (Groups): train=`{off['train_rows']}`, "
                f"val=`{off['val_rows']}`, total=`{off['total_rows']}`"
            ),
            f"- Teacher-Anchored Groups (`max(student) < 1.0`): `{off['anchored_groups']}`",
            f"- Dropped (insufficient samples < K): `{off['dropped_insufficient_samples']}`",
            (
                "- Dropped (`max < 1.0` & no Teacher 1.0 anchor): "
                f"`{off['dropped_no_perfect_anchor']}`"
            ),
            f"- Dropped (zero reward variance): `{off['dropped_zero_variance']}`",
            f"- Mean Group Reward Spread: `{off['mean_reward_spread']:.4f}`",
            "",
            "## Environmental GRPO Dataset",
            "",
            f"- Rows: train=`{env['train_rows']}`, val=`{env['val_rows']}`",
            "",
        ]
    )
    return "\n".join(lines)


def build_halo_datasets(
    *,
    tasks_path: Path,
    output_dir: Path,
    teacher_rollouts_path: Path | None = None,
    student_rollouts_path: Path | None = None,
    manifest_paths: Sequence[Path] = DEFAULT_HOLDOUT_MANIFESTS,
    val_ratio: float = 0.10,
    seed: int = 42,
    allow_reference_fallback: bool = False,
    group_size: int = 6,
    anchor_teacher: bool = True,
    export_hf_datasets: bool = True,
    require_hf_datasets: bool = False,
    compiler: str | None = None,
    compile_timeout_s: float = 15.0,
    run_timeout_s: float = 5.0,
) -> dict[str, Any]:
    """Build strictly func_id-split SFT, Offline GRPO, and Env GRPO datasets."""
    tasks = load_jsonl_dataset(tasks_path)
    if not tasks:
        raise ValueError(f"No tasks loaded from {tasks_path}")
    if group_size < 2:
        raise ValueError(f"group_size must be >= 2, got {group_size}")

    gate = assert_no_holdout_leaks(tasks, manifest_paths=manifest_paths, check_internal_dups=False)
    train_ids, val_ids = split_func_ids_by_category(tasks, val_ratio=val_ratio, seed=seed)

    teacher_rollouts = (
        load_jsonl_dataset(teacher_rollouts_path)
        if teacher_rollouts_path is not None and teacher_rollouts_path.is_file()
        else []
    )
    student_rollouts = (
        load_jsonl_dataset(student_rollouts_path)
        if student_rollouts_path is not None and student_rollouts_path.is_file()
        else []
    )

    seed_teacher_counts: dict[str, int] = defaultdict(int)
    seen_seed_fids: set[str] = set()
    for row in tasks:
        fid = str(row["func_id"])
        if fid in seen_seed_fids:
            continue
        seen_seed_fids.add(fid)
        t_seed_model = str(row.get("teacher_model") or "").strip() or "unknown"
        seed_teacher_counts[t_seed_model] += 1

    teacher_models: set[str] = {
        str(r["teacher_model"]).strip() for r in tasks if str(r.get("teacher_model") or "").strip()
    }
    teacher_models.update(
        str(r["model"]).strip() for r in teacher_rollouts if str(r.get("model") or "").strip()
    )
    student_models: set[str] = {
        str(r["model"]).strip() for r in student_rollouts if str(r.get("model") or "").strip()
    }
    for m_name in sorted(teacher_models | student_models):
        validate_open_weight_model(m_name)

    best_teacher_by_key: dict[tuple[str, str], tuple[str, str]] = {}
    teacher_by_key_sorted: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    rollout_stats_raw: dict[str, dict[str, Any]] = {}
    for rec in teacher_rollouts:
        key = (str(rec["func_id"]), str(rec.get("opt_level", "")))
        teacher_by_key_sorted[key].append(rec)
        m_name = str(rec.get("model") or "").strip() or "unknown"
        entry = rollout_stats_raw.setdefault(
            m_name,
            {
                "attempts": 0,
                "task_clean": {},
                "sft_selected_rows": 0,
                "api_errors": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
            },
        )
        entry["attempts"] += 1
        if rec.get("api_error"):
            entry["api_errors"] += 1
        entry["prompt_tokens"] += int(rec.get("prompt_tokens") or 0)
        entry["completion_tokens"] += int(rec.get("completion_tokens") or 0)
        is_clean = _validate_teacher_clean_rollout(rec) is not None
        prev_clean = entry["task_clean"].get(key, False)
        entry["task_clean"][key] = bool(prev_clean or is_clean)

    best_selected_counts: dict[str, int] = defaultdict(int)
    for key, recs in teacher_by_key_sorted.items():
        recs.sort(key=lambda r: int(r.get("sample_index", 0)))
        for rec in recs:
            validated = _validate_teacher_clean_rollout(rec)
            if validated is not None:
                best_teacher_by_key[key] = validated
                if validated[1]:
                    best_selected_counts[validated[1]] += 1
                break

    if teacher_models:
        primary_teacher_model = min(
            teacher_models,
            key=lambda m: (
                -best_selected_counts.get(m, 0),
                -len(rollout_stats_raw.get(m, {}).get("task_clean", {})),
                -seed_teacher_counts.get(m, 0),
                m,
            ),
        )
    else:
        primary_teacher_model = ""
    primary_student_model = sorted(student_models)[0] if student_models else ""

    student_by_key: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for rec in student_rollouts:
        if rec.get("api_error"):
            continue
        student_by_key[(str(rec["func_id"]), str(rec.get("opt_level", "")))].append(rec)
    for recs in student_by_key.values():
        recs.sort(key=lambda r: int(r.get("sample_index", 0)))

    verifier = CVerifier(
        VerifierConfig(
            compiler=compiler,
            compile_timeout_s=compile_timeout_s,
            run_timeout_s=run_timeout_s,
        )
    )

    sft_train: list[dict[str, Any]] = []
    sft_val: list[dict[str, Any]] = []
    sft_teacher_cnt = 0
    sft_fallback_cnt = 0
    sft_fallback_rejected_cnt = 0
    sft_skipped_cnt = 0
    sft_by_teacher_model: dict[str, int] = defaultdict(int)
    sft_by_category_cnt: dict[str, int] = defaultdict(int)

    offline_train: list[dict[str, Any]] = []
    offline_val: list[dict[str, Any]] = []
    off_anchored_cnt = 0
    off_drop_insuff = 0
    off_drop_no_anchor = 0
    off_drop_zero_var = 0
    off_spreads: list[float] = []

    env_train: list[dict[str, Any]] = []
    env_val: list[dict[str, Any]] = []

    max_prompt_chars = 0
    category_counts: dict[str, int] = defaultdict(int)

    for task in sorted(tasks, key=lambda r: (str(r["func_id"]), str(r.get("opt_level", "")))):
        fid = str(task["func_id"])
        opt = str(task.get("opt_level", ""))
        cat = str(task.get("category", ""))
        sym = str(task["symbol_name"])
        key = (fid, opt)
        is_val = fid in val_ids
        category_counts[cat] += 1

        prompt_msgs = build_decompile_messages(
            symbol_name=sym,
            asm=str(task["asm"]),
            ghidra_pseudo_c=str(task["ghidra_pseudo_c"]),
        )
        user_content = build_user_prompt(
            symbol_name=sym,
            asm=str(task["asm"]),
            ghidra_pseudo_c=str(task["ghidra_pseudo_c"]),
        )
        max_prompt_chars = max(max_prompt_chars, len(prompt_msgs[0]["content"]) + len(user_content))

        # 1. Environmental GRPO row (self-contained context for DecompileEnvironment)
        env_row = {
            "prompt": [{"role": "user", "content": user_content}],
            "func_id": fid,
            "symbol_name": sym,
            "shared_header": str(task.get("shared_header") or ""),
            "test_harness": str(task["test_harness"]),
            "expected_tests": int(task["expected_tests"]),
            "opt_level": opt,
            "category": cat,
            "teacher_model": str(task.get("teacher_model") or primary_teacher_model),
        }
        (env_val if is_val else env_train).append(env_row)

        # 2. SFT row
        teacher_best = best_teacher_by_key.get(key)
        if teacher_best is not None:
            fenced_c, t_model = teacher_best
            chosen_t_model = t_model or primary_teacher_model
            sft_row = {
                "messages": [*prompt_msgs, {"role": "assistant", "content": fenced_c}],
                "func_id": fid,
                "opt_level": opt,
                "category": cat,
                "source": "teacher",
                "teacher_model": chosen_t_model,
            }
            (sft_val if is_val else sft_train).append(sft_row)
            sft_teacher_cnt += 1
            sft_by_teacher_model[chosen_t_model or "unknown"] += 1
            sft_by_category_cnt[cat] += 1
            if t_model and t_model in rollout_stats_raw:
                rollout_stats_raw[t_model]["sft_selected_rows"] += 1
        elif allow_reference_fallback:
            fb_c, _fb_err = validate_reference_fallback(task, verifier)
            if fb_c is not None:
                fb_t_model = str(task.get("teacher_model") or primary_teacher_model)
                sft_row = {
                    "messages": [*prompt_msgs, {"role": "assistant", "content": fb_c}],
                    "func_id": fid,
                    "opt_level": opt,
                    "category": cat,
                    "source": "reference_fallback",
                    "teacher_model": fb_t_model,
                }
                (sft_val if is_val else sft_train).append(sft_row)
                sft_fallback_cnt += 1
                sft_by_teacher_model[fb_t_model or "unknown"] += 1
                sft_by_category_cnt[cat] += 1
            else:
                sft_fallback_rejected_cnt += 1
                sft_skipped_cnt += 1
        else:
            sft_skipped_cnt += 1

        # 3. Offline GRPO row
        s_group = student_by_key.get(key, [])
        if student_rollouts:
            if len(s_group) < group_size:
                off_drop_insuff += 1
                continue
            chosen = s_group[:group_size]
            completions: list[list[dict[str, str]]] = []
            rewards: list[float] = []
            s_models_in_group: list[str] = []

            for rec in chosen:
                comp_text = (
                    str(rec.get("clean_fenced_c") or "").strip()
                    or str(rec.get("visible_fallback_text") or "").strip()
                    or " "
                )
                if has_thought_markers(comp_text):
                    comp_text = " "
                completions.append([{"role": "assistant", "content": comp_text}])
                rewards.append(float(rec["reward"]))
                if rec.get("model"):
                    s_models_in_group.append(str(rec["model"]))

            anchor_injected = False
            replaced_idx: int | None = None
            if max(rewards) < 1.0:
                if anchor_teacher and teacher_best is not None:
                    fenced_c, t_model = teacher_best
                    replace_idx = min(range(group_size), key=lambda i: (rewards[i], i))
                    completions[replace_idx] = [{"role": "assistant", "content": fenced_c}]
                    rewards[replace_idx] = 1.0
                    anchor_injected = True
                    replaced_idx = replace_idx
                    off_anchored_cnt += 1
                else:
                    off_drop_no_anchor += 1
                    continue
            else:
                t_model = primary_teacher_model

            spread = max(rewards) - min(rewards)
            if spread <= 1e-6:
                off_drop_zero_var += 1
                continue

            off_spreads.append(spread)
            fallback_t_model = str(task.get("teacher_model") or primary_teacher_model)
            resolved_t_model = t_model if anchor_injected else fallback_t_model
            resolved_s_model = s_models_in_group[0] if s_models_in_group else primary_student_model
            off_row = {
                "prompt": prompt_msgs,
                "completions": completions,
                "rewards": rewards,
                "func_id": fid,
                "opt_level": opt,
                "category": cat,
                "teacher_model": resolved_t_model,
                "student_model": resolved_s_model,
                "anchor_injected": anchor_injected,
                "replaced_index": replaced_idx,
            }
            (offline_val if is_val else offline_train).append(off_row)

    # Assert strict func_id disjointness across all exported splits.
    assert {r["func_id"] for r in env_train}.isdisjoint({r["func_id"] for r in env_val})
    assert {r["func_id"] for r in sft_train}.isdisjoint({r["func_id"] for r in sft_val})
    assert {r["func_id"] for r in offline_train}.isdisjoint({r["func_id"] for r in offline_val})

    output_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write_json(
        output_dir / "split_manifest.json",
        {
            "seed": seed,
            "val_ratio": val_ratio,
            "train_func_ids": sorted(train_ids),
            "val_func_ids": sorted(val_ids),
        },
    )

    _atomic_write_jsonl(output_dir / "env_grpo_train.jsonl", env_train)
    _atomic_write_jsonl(output_dir / "env_grpo_val.jsonl", env_val)
    _atomic_write_jsonl(output_dir / "sft_train.jsonl", sft_train)
    _atomic_write_jsonl(output_dir / "sft_val.jsonl", sft_val)
    _atomic_write_jsonl(output_dir / "offline_grpo_train.jsonl", offline_train)
    _atomic_write_jsonl(output_dir / "offline_grpo_val.jsonl", offline_val)

    hf_saved: dict[str, bool] = {}
    if export_hf_datasets:
        hf_saved["env_grpo_dataset"] = _save_hf_dataset_dict(
            env_train, env_val, output_dir / "env_grpo_dataset", required=require_hf_datasets
        )
        hf_saved["sft_dataset"] = _save_hf_dataset_dict(
            sft_train, sft_val, output_dir / "sft_dataset", required=require_hf_datasets
        )
        hf_saved["offline_grpo_dataset"] = _save_hf_dataset_dict(
            offline_train,
            offline_val,
            output_dir / "offline_grpo_dataset",
            required=require_hf_datasets,
        )

    sft_total = len(sft_train) + len(sft_val)
    off_total = len(offline_train) + len(offline_val)
    teacher_rollout_breakdown: dict[str, dict[str, Any]] = {}
    for model_name, raw_info in sorted(rollout_stats_raw.items()):
        task_clean_map = raw_info["task_clean"]
        u_tasks = len(task_clean_map)
        p_tasks = sum(1 for ok in task_clean_map.values() if ok)
        teacher_rollout_breakdown[model_name] = {
            "attempts": raw_info["attempts"],
            "unique_tasks": u_tasks,
            "perfect_clean_tasks": p_tasks,
            "pass_rate": (p_tasks / u_tasks) if u_tasks > 0 else 0.0,
            "sft_selected_rows": raw_info["sft_selected_rows"],
            "api_errors": raw_info["api_errors"],
            "prompt_tokens": raw_info["prompt_tokens"],
            "completion_tokens": raw_info["completion_tokens"],
        }
    sft_by_category: dict[str, dict[str, Any]] = {
        cat_name: {
            "total_tasks": total_cnt,
            "sft_rows": sft_by_category_cnt.get(cat_name, 0),
            "pass_rate": (sft_by_category_cnt.get(cat_name, 0) / total_cnt) if total_cnt else 0.0,
        }
        for cat_name, total_cnt in sorted(category_counts.items())
    }
    summary: dict[str, Any] = {
        "open_weight_policy": "permissive_open_weight_only",
        "teacher_model": primary_teacher_model,
        "teacher_models": sorted(teacher_models),
        "seed_teacher_counts": dict(sorted(seed_teacher_counts.items())),
        "teacher_rollout_breakdown": teacher_rollout_breakdown,
        "student_model": primary_student_model,
        "holdout_functions_checked": gate.total_holdout_functions,
        "total_functions": len(train_ids) + len(val_ids),
        "train_functions": len(train_ids),
        "val_functions": len(val_ids),
        "train_val_disjoint": train_ids.isdisjoint(val_ids),
        "total_tasks": len(tasks),
        "category_task_counts": dict(sorted(category_counts.items())),
        "max_prompt_chars": max_prompt_chars,
        "est_max_prompt_tokens": (max_prompt_chars // 3) + 64,
        "sft": {
            "train_rows": len(sft_train),
            "val_rows": len(sft_val),
            "total_rows": sft_total,
            "teacher_count": sft_teacher_cnt,
            "by_teacher_model": dict(sorted(sft_by_teacher_model.items())),
            "by_category": sft_by_category,
            "fallback_count": sft_fallback_cnt,
            "fallback_rejected_count": sft_fallback_rejected_cnt,
            "fallback_ratio": (sft_fallback_cnt / sft_total) if sft_total > 0 else 0.0,
            "skipped_count": sft_skipped_cnt,
            "allow_reference_fallback": allow_reference_fallback,
        },
        "offline_grpo": {
            "group_size": group_size,
            "anchor_teacher": anchor_teacher,
            "train_rows": len(offline_train),
            "val_rows": len(offline_val),
            "total_rows": off_total,
            "anchored_groups": off_anchored_cnt,
            "dropped_insufficient_samples": off_drop_insuff,
            "dropped_no_perfect_anchor": off_drop_no_anchor,
            "dropped_zero_variance": off_drop_zero_var,
            "mean_reward_spread": (sum(off_spreads) / len(off_spreads)) if off_spreads else 0.0,
        },
        "env_grpo": {
            "train_rows": len(env_train),
            "val_rows": len(env_val),
        },
        "hf_datasets_exported": hf_saved,
    }
    _atomic_write_json(output_dir / "dataset_summary.json", summary)
    summary_md = _render_summary_markdown(summary)
    (output_dir / "dataset_summary.md").write_text(summary_md, encoding="utf-8")
    return summary


def build_parser() -> argparse.ArgumentParser:
    """Create CLI parser for Halo dataset formatting."""
    parser = argparse.ArgumentParser(
        prog="train_prep.build_halo_datasets",
        description=(
            "Build strictly func_id-split SFT, Offline GRPO, and Env GRPO Halo datasets "
            "with 96-function leak checks and verified reward filtering."
        ),
    )
    parser.add_argument(
        "--tasks",
        type=Path,
        default=Path("data/train/decompile_tasks.jsonl"),
        help="Input decompile tasks JSONL (default: data/train/decompile_tasks.jsonl).",
    )
    parser.add_argument(
        "--teacher-rollouts",
        type=Path,
        default=Path("data/train/rollouts_teacher.jsonl"),
        help="Input Teacher rollouts JSONL.",
    )
    parser.add_argument(
        "--student-rollouts",
        type=Path,
        default=Path("data/train/rollouts_student.jsonl"),
        help="Input Student rollouts JSONL.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/train"),
        help="Destination directory for JSONL & DatasetDict outputs (default: data/train).",
    )
    parser.add_argument(
        "--manifests",
        type=Path,
        nargs="+",
        default=list(DEFAULT_HOLDOUT_MANIFESTS),
        help="Holdout manifests enforced by the leak gate.",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.10,
        help="Validation func_id ratio (default: 0.10).",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Split RNG seed (default: 42)."
    )
    parser.add_argument(
        "--allow-reference-fallback",
        action="store_true",
        help="Fallback to strictly verified single-fence reference_c when Teacher misses 1.0.",
    )
    parser.add_argument(
        "--group-size",
        type=int,
        default=6,
        help="Offline GRPO group size K (default: 6).",
    )
    parser.add_argument(
        "--anchor-teacher",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="When Student max(reward) < 1.0, replace lowest sample with Teacher 1.0.",
    )
    parser.add_argument(
        "--export-hf-datasets",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Export DatasetDict directories via datasets.save_to_disk when available.",
    )
    parser.add_argument(
        "--require-hf-datasets",
        action="store_true",
        help="Fail if 'datasets' is not installed when exporting DatasetDict directories.",
    )
    parser.add_argument("--compiler", default=None, help="Optional explicit clang binary path.")
    parser.add_argument(
        "--compile-timeout", type=float, default=15.0, help="Compile timeout seconds."
    )
    parser.add_argument("--run-timeout", type=float, default=5.0, help="Run timeout seconds.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for Halo dataset construction."""
    args = build_parser().parse_args(argv)
    summary = build_halo_datasets(
        tasks_path=args.tasks,
        output_dir=args.output_dir,
        teacher_rollouts_path=args.teacher_rollouts,
        student_rollouts_path=args.student_rollouts,
        manifest_paths=args.manifests,
        val_ratio=args.val_ratio,
        seed=args.seed,
        allow_reference_fallback=args.allow_reference_fallback,
        group_size=args.group_size,
        anchor_teacher=args.anchor_teacher,
        export_hf_datasets=args.export_hf_datasets,
        require_hf_datasets=args.require_hf_datasets,
        compiler=args.compiler,
        compile_timeout_s=args.compile_timeout,
        run_timeout_s=args.run_timeout,
    )
    print(  # noqa: T201
        f"Built Halo datasets in {args.output_dir}: "
        f"SFT={summary['sft']['total_rows']} "
        f"(fallback_ratio={summary['sft']['fallback_ratio']:.4f}), "
        f"OfflineGRPO={summary['offline_grpo']['total_rows']} "
        f"(anchored={summary['offline_grpo']['anchored_groups']}), "
        f"EnvGRPO={summary['env_grpo']['train_rows']}+{summary['env_grpo']['val_rows']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
