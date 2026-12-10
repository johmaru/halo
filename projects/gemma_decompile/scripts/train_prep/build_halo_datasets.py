"""Build func_id-split Halo datasets for SFT, Offline GRPO, and Environmental GRPO."""

from __future__ import annotations

import argparse
import json
import os
import random
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from verifier.models import VerificationTask, VerifierConfig
from verifier.verifier import CVerifier

from scripts.eval_baseline.evaluate import load_jsonl_dataset

from .endpoint import validate_open_weight_model
from .generate_rollouts import (
    build_rollout_messages,
    extract_visible_fallback_text,
    format_clean_fenced_c,
    has_thought_markers,
)
from .leak_gate import (
    DEFAULT_HOLDOUT_MANIFESTS,
    assert_no_holdout_leaks,
    validate_c11_prompt_compliance,
)

_C_FENCE_BLOCK_RE = re.compile(r"```c[ \t]*\r?\n(.*?)```", re.DOTALL)
DEFAULT_MAX_PROMPT_CHARS = 24000
DEFAULT_OFFLINE_GRPO_NAME = "offline_grpo"
VALID_REWARD_PROFILES: tuple[str, ...] = ("default", "strict_pass_gated")
STRICT_PASS_REWARD_THRESHOLD = 0.95
STRICT_FAIL_REWARD_CEILING = 0.05
VALID_KL_ANCHOR_LENGTH_POLICIES: tuple[str, ...] = ("shortest", "median")
_SIGN_PURITY_EPS = 1e-9
_SAFE_OFFLINE_GRPO_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")


def validate_offline_grpo_name(name: str) -> str:
    """Validate an Offline GRPO output prefix (e.g. ``offline_grpo`` or ``offline_grpo_v2``)."""
    if not _SAFE_OFFLINE_GRPO_NAME_RE.fullmatch(name):
        raise ValueError(
            f"Invalid offline_grpo_name {name!r}; use only alphanumerics, '_' or '-' "
            "(starting with an alphanumeric)"
        )
    return name


def compute_strict_pass_gated_reward(
    rec: Mapping[str, Any],
    *,
    compile_ok_reward: float = STRICT_FAIL_REWARD_CEILING,
    require_closed_thinking: bool = False,
) -> float:
    """Compute strict pass-gated Offline GRPO reward in ``{1.00, 0.95, compile_ok_reward, 0.00}``.

    Tiers:
    - ``1.00``: not truncated, compiled, ``status == "ok"``, ``total_cases > 0``,
      ``passed_cases == total_cases``, ``warning_count == 0``, and zero
      ``ghidra_artifacts`` / ``safety_violations`` / ``compliance_violations``.
    - ``0.95``: passed all tests cleanly (``status == "ok"``, ``compiled``, not truncated,
      no ``safety_violations``) but with warnings or cleanliness issues.
    - ``compile_ok_reward`` (default ``0.05``, e.g. ``0.15`` for v3/v4): not truncated, compiled,
      ``status == "ok"``, no ``safety_violations``, ``total_cases > 0``, and
      ``passed_cases < total_cases``.
    - ``0.00``: all other failures (compile error, crash, timeout, safety violation,
      harness error, format error, unclosed thinking block when ``require_closed_thinking``,
      truncation / ``finish_reason == "length"``, API error).
    """
    if rec.get("api_error"):
        return 0.0
    finish_reason = str(rec.get("finish_reason") or "").strip().lower()
    if bool(rec.get("truncated")) or finish_reason == "length":
        return 0.0
    if require_closed_thinking:
        raw_text = str(rec.get("raw_response") or "")
        if "<|channel>thought" in raw_text and "<channel|>" not in raw_text:
            return 0.0
    if bool(rec.get("safety_violations")):
        return 0.0
    if not bool(rec.get("compiled")):
        return 0.0
    status = str(rec.get("status") or "").strip().lower()
    if status != "ok":
        return 0.0
    total_cases = int(rec.get("total_cases") or 0)
    passed_cases = int(rec.get("passed_cases") or 0)
    if total_cases <= 0:
        return 0.0
    if passed_cases == total_cases:
        warning_count = int(rec.get("warning_count") or 0)
        is_clean = (
            warning_count == 0
            and not bool(rec.get("ghidra_artifacts"))
            and not bool(rec.get("compliance_violations"))
        )
        return 1.0 if is_clean else 0.95
    if 0 <= passed_cases < total_cases:
        return float(compile_ok_reward)
    return 0.0


def assert_strict_pass_gated_sign_purity(
    rewards: Sequence[float],
    *,
    func_id: str = "",
    opt_level: str = "",
    fail_reward_ceiling: float = STRICT_FAIL_REWARD_CEILING,
) -> None:
    """Mechanically assert sign purity: every pass ``> mean`` and every fail ``< mean``."""
    label = f"({func_id}, {opt_level})" if func_id or opt_level else "group"
    if len(rewards) < 2:
        raise AssertionError(f"Sign-purity failure for {label}: group size {len(rewards)} < 2")
    pass_rewards = [float(r) for r in rewards if float(r) >= STRICT_PASS_REWARD_THRESHOLD]
    fail_rewards = [float(r) for r in rewards if float(r) <= fail_reward_ceiling + _SIGN_PURITY_EPS]
    if len(pass_rewards) + len(fail_rewards) != len(rewards):
        raise AssertionError(
            f"Sign-purity failure for {label}: rewards outside gated bands "
            f"{{<={fail_reward_ceiling:.2f}, >=0.95}}: {list(rewards)}"
        )
    if not pass_rewards or not fail_rewards:
        raise AssertionError(
            f"Sign-purity failure for {label}: expected 1 <= num_pass <= K-1, got {list(rewards)}"
        )
    mean = sum(float(r) for r in rewards) / len(rewards)
    if not all(r > mean + _SIGN_PURITY_EPS for r in pass_rewards):
        raise AssertionError(
            f"Sign-purity failure for {label}: passing reward <= group mean ({mean:.6f}) "
            f"in {list(rewards)}"
        )
    if not all(r < mean - _SIGN_PURITY_EPS for r in fail_rewards):
        raise AssertionError(
            f"Sign-purity failure for {label}: failing reward >= group mean ({mean:.6f}) "
            f"in {list(rewards)}"
        )


def assert_kl_anchor_zero_advantage(
    rewards: Sequence[float],
    *,
    func_id: str = "",
    opt_level: str = "",
) -> None:
    """Assert a ``K=1`` all-pass KL anchor yields exact ``z_norm`` advantage ``0.0``."""
    label = f"({func_id}, {opt_level})" if func_id or opt_level else "anchor"
    if len(rewards) != 1:
        raise AssertionError(f"KL-anchor failure for {label}: expected K=1, got {len(rewards)}")
    r = float(rewards[0])
    if r < STRICT_PASS_REWARD_THRESHOLD:
        raise AssertionError(
            f"KL-anchor failure for {label}: reward {r:.4f} < {STRICT_PASS_REWARD_THRESHOLD}"
        )
    # Matches halo.trainers.grpo.objective.advantages._z_norm (len == 1 -> std = 1.0, STD_EPS = 1e-4).
    z_adv = (r - r) / (1.0 + 1e-4)
    if z_adv != 0.0:
        raise AssertionError(f"KL-anchor failure for {label}: expected advantage 0.0, got {z_adv}")


def select_all_pass_kl_anchor(
    chosen: Sequence[Mapping[str, Any]],
    completions: Sequence[list[dict[str, str]]],
    rewards: Sequence[float],
    *,
    length_policy: str = "shortest",
) -> tuple[list[dict[str, str]], float, bool]:
    """Select one ``K=1`` KL-anchor trajectory from an ``all_pass`` group.

    Priority:
    1. Clean trajectory (``reward >= 1.0 - 1e-9`` and ``warning_count == 0``),
       chosen by ``length_policy`` (``"shortest"`` or lower-``"median"`` length).
    2. Fallback when no 0-warning clean trajectory exists: minimum ``warning_count``,
       highest gated reward, then shortest completion text (guaranteeing 0 dropped tasks).

    Returns ``(completion, reward, used_warn_fallback)``.
    """
    if length_policy not in VALID_KL_ANCHOR_LENGTH_POLICIES:
        raise ValueError(
            f"Unsupported length_policy {length_policy!r}; expected one of "
            f"{VALID_KL_ANCHOR_LENGTH_POLICIES}"
        )
    if not (len(chosen) == len(completions) == len(rewards) and len(chosen) >= 1):
        raise ValueError("select_all_pass_kl_anchor requires non-empty aligned sequences")

    clean_indices = [
        i
        for i, (rec, rw) in enumerate(zip(chosen, rewards, strict=True))
        if float(rw) >= 1.0 - _SIGN_PURITY_EPS and int(rec.get("warning_count") or 0) == 0
    ]
    if clean_indices:
        sorted_clean = sorted(
            clean_indices,
            key=lambda i: (len(completions[i][0]["content"]), i),
        )
        best_idx = (
            sorted_clean[(len(sorted_clean) - 1) // 2]
            if length_policy == "median"
            else sorted_clean[0]
        )
        return completions[best_idx], float(rewards[best_idx]), False

    best_idx = min(
        range(len(chosen)),
        key=lambda i: (
            int(chosen[i].get("warning_count") or 0),
            -float(rewards[i]),
            len(completions[i][0]["content"]),
            i,
        ),
    )
    return completions[best_idx], float(rewards[best_idx]), True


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


def _normalize_chat_messages(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, str]]:
    """Return strictly ``{"role": str, "content": str}`` dicts for PyArrow struct parity."""
    return [
        {
            "role": str(msg["role"]),
            "content": str(msg["content"]),
        }
        for msg in messages
    ]


def load_split_manifest(path: Path) -> tuple[set[str], set[str]]:
    """Load and validate pinned disjoint ``train_func_ids`` and ``val_func_ids`` sets."""
    if not path.is_file():
        raise FileNotFoundError(f"Split manifest not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Split manifest must be a JSON object: {path}")
    raw_train = raw.get("train_func_ids")
    raw_val = raw.get("val_func_ids")
    if not isinstance(raw_train, list) or not isinstance(raw_val, list):
        raise ValueError(
            f"Split manifest must contain list fields 'train_func_ids' and 'val_func_ids': {path}"
        )
    train_ids = {str(fid).strip() for fid in raw_train if str(fid).strip()}
    val_ids = {str(fid).strip() for fid in raw_val if str(fid).strip()}
    if not train_ids or not val_ids:
        raise ValueError(f"Split manifest has empty train or val func_id set: {path}")
    overlap = train_ids & val_ids
    if overlap:
        raise ValueError(
            f"Split manifest train/val overlap detected ({len(overlap)} funcs): "
            f"{sorted(overlap)[:5]}"
        )
    return train_ids, val_ids


def _select_student_completion_text(
    rec: Mapping[str, Any],
    *,
    preserve_raw_response: bool,
    preserve_thinking: bool = False,
) -> str:
    """Select completion text for one Offline GRPO rollout sample.

    When ``preserve_thinking`` is True, keep ``raw_response.strip()`` verbatim
    including ``<|channel>thought...<channel|>`` (stripping only defensive
    trailing ``<turn|>`` / ``<eos>`` so the chat template never duplicates EOS).
    When ``preserve_raw_response`` is True (Thinking-OFF), keep ``raw_response.strip()``
    unless thought markers leaked.
    """
    if preserve_thinking:
        raw = str(rec.get("raw_response") or "").strip()
        for tok in ("<eos>", "<turn|>"):
            if raw.endswith(tok):
                raw = raw[: -len(tok)].rstrip()
        return raw if raw else " "
    if preserve_raw_response:
        raw = str(rec.get("raw_response") or "").strip()
        if raw and not has_thought_markers(raw):
            return raw
        fallback = str(rec.get("visible_fallback_text") or "").strip()
        if not fallback and raw:
            fallback = extract_visible_fallback_text(raw)
        if fallback and not has_thought_markers(fallback):
            return fallback
        return " "
    comp_text = (
        str(rec.get("clean_fenced_c") or "").strip()
        or str(rec.get("visible_fallback_text") or "").strip()
        or " "
    )
    if has_thought_markers(comp_text):
        return " "
    return comp_text


def _validate_teacher_clean_rollout(rec: dict[str, Any]) -> tuple[str, str] | None:
    """Return ``(clean_fenced_c, model_name)`` if a teacher rollout is clean reward == 1.0."""
    if rec.get("api_error"):
        return None
    if rec.get("truncated") or str(rec.get("finish_reason") or "").strip().lower() == "length":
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
            f"- Output Name / Reward Profile: `{off.get('offline_grpo_name', DEFAULT_OFFLINE_GRPO_NAME)}` / `{off.get('reward_profile', 'default')}`",
            f"- Group Size `K`: `{off['group_size']}`",
            (
                f"- Rows (Groups): train=`{off['train_rows']}`, "
                f"val=`{off['val_rows']}`, total=`{off['total_rows']}`"
            ),
            f"- Teacher-Anchored Groups (`max(student) < 1.0`): `{off['anchored_groups']}`",
            f"- Partial-Credit Groups (`max(reward) < 1.0`): `{off.get('partial_credit_groups', 0)}`",
            f"- Preserve Raw Response: `{off.get('preserve_raw_response', False)}`",
            f"- Require Perfect in Group: `{off.get('require_perfect', True)}`",
            f"- Dropped (prompt > max_prompt_chars): `{off.get('dropped_max_prompt_chars', 0)}`",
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
    split_manifest_path: Path | None = None,
    val_ratio: float = 0.10,
    seed: int = 42,
    allow_reference_fallback: bool = False,
    group_size: int = 6,
    anchor_teacher: bool = True,
    require_perfect: bool | None = None,
    preserve_raw_response: bool = False,
    preserve_thinking: bool = False,
    only_offline_grpo: bool = False,
    reward_profile: str = "default",
    compile_ok_reward: float = STRICT_FAIL_REWARD_CEILING,
    include_all_pass_kl_anchor: bool = False,
    kl_anchor_length_policy: str = "shortest",
    offline_grpo_name: str = DEFAULT_OFFLINE_GRPO_NAME,
    max_prompt_chars: int = DEFAULT_MAX_PROMPT_CHARS,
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
    if max_prompt_chars < 0:
        raise ValueError(f"max_prompt_chars must be >= 0, got {max_prompt_chars}")
    if reward_profile not in VALID_REWARD_PROFILES:
        raise ValueError(
            f"Unsupported reward_profile {reward_profile!r}; expected one of {VALID_REWARD_PROFILES}"
        )
    if not (0.0 <= compile_ok_reward < STRICT_PASS_REWARD_THRESHOLD):
        raise ValueError(
            f"compile_ok_reward must be in [0.0, {STRICT_PASS_REWARD_THRESHOLD}), "
            f"got {compile_ok_reward}"
        )
    if kl_anchor_length_policy not in VALID_KL_ANCHOR_LENGTH_POLICIES:
        raise ValueError(
            f"Unsupported kl_anchor_length_policy {kl_anchor_length_policy!r}; expected one of "
            f"{VALID_KL_ANCHOR_LENGTH_POLICIES}"
        )
    if include_all_pass_kl_anchor and reward_profile != "strict_pass_gated":
        raise ValueError(
            "--include-all-pass-kl-anchor requires --reward-profile strict_pass_gated"
        )
    resolved_offline_name = validate_offline_grpo_name(offline_grpo_name)

    effective_require_perfect = anchor_teacher if require_perfect is None else bool(require_perfect)

    gate = assert_no_holdout_leaks(tasks, manifest_paths=manifest_paths, check_internal_dups=False)
    task_fids = {str(row["func_id"]) for row in tasks}
    if split_manifest_path is not None:
        manifest_train_ids, manifest_val_ids = load_split_manifest(split_manifest_path)
        unknown_fids = task_fids - (manifest_train_ids | manifest_val_ids)
        if unknown_fids:
            raise ValueError(
                f"Tasks contain {len(unknown_fids)} func_id(s) absent from split manifest "
                f"{split_manifest_path}: {sorted(unknown_fids)[:5]}"
            )
        train_ids = manifest_train_ids
        val_ids = manifest_val_ids
    else:
        train_ids, val_ids = split_func_ids_by_category(tasks, val_ratio=val_ratio, seed=seed)

    load_teacher = (not only_offline_grpo) or anchor_teacher
    teacher_rollouts = (
        load_jsonl_dataset(teacher_rollouts_path)
        if load_teacher and teacher_rollouts_path is not None and teacher_rollouts_path.is_file()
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

    verifier = (
        CVerifier(
            VerifierConfig(
                compiler=compiler,
                compile_timeout_s=compile_timeout_s,
                run_timeout_s=run_timeout_s,
            )
        )
        if allow_reference_fallback and not only_offline_grpo
        else None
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
    off_partial_credit_cnt = 0
    off_drop_max_prompt_chars = 0
    off_drop_insuff = 0
    off_drop_no_anchor = 0
    off_drop_zero_var = 0
    off_drop_all_pass = 0
    off_drop_all_fail = 0
    off_kl_anchor_cnt = 0
    off_kl_anchor_train_cnt = 0
    off_kl_anchor_val_cnt = 0
    off_kl_anchor_warn_fallback_cnt = 0
    off_reward_tier_counts: dict[str, int] = defaultdict(int)
    off_pass_count_histogram: dict[str, int] = defaultdict(int)
    off_spreads: list[float] = []
    off_max_prompt_chars_kept = 0

    env_train: list[dict[str, Any]] = []
    env_val: list[dict[str, Any]] = []

    observed_max_prompt_chars = 0
    category_counts: dict[str, int] = defaultdict(int)

    for task in sorted(tasks, key=lambda r: (str(r["func_id"]), str(r.get("opt_level", "")))):
        fid = str(task["func_id"])
        opt = str(task.get("opt_level", ""))
        cat = str(task.get("category", ""))
        sym = str(task.get("symbol_name", ""))
        key = (fid, opt)
        is_val = fid in val_ids
        category_counts[cat] += 1

        prompt_msgs = _normalize_chat_messages(build_rollout_messages(task))
        prompt_chars = sum(len(m["content"]) for m in prompt_msgs)
        observed_max_prompt_chars = max(observed_max_prompt_chars, prompt_chars)

        teacher_best = best_teacher_by_key.get(key)

        if not only_offline_grpo:
            user_content = next(
                (m["content"] for m in prompt_msgs if m["role"] == "user"),
                "",
            )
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
            elif allow_reference_fallback and verifier is not None:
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
        if student_rollouts:
            if max_prompt_chars > 0 and prompt_chars > max_prompt_chars:
                off_drop_max_prompt_chars += 1
                continue
            s_group = student_by_key.get(key, [])
            if len(s_group) < group_size:
                off_drop_insuff += 1
                continue
            chosen = s_group[:group_size]
            completions: list[list[dict[str, str]]] = []
            rewards: list[float] = []
            s_models_in_group: list[str] = []

            for rec in chosen:
                comp_text = _select_student_completion_text(
                    rec,
                    preserve_raw_response=preserve_raw_response,
                    preserve_thinking=preserve_thinking,
                )
                completions.append([{"role": "assistant", "content": comp_text}])
                sample_reward = (
                    compute_strict_pass_gated_reward(
                        rec,
                        compile_ok_reward=compile_ok_reward,
                        require_closed_thinking=preserve_thinking,
                    )
                    if reward_profile == "strict_pass_gated"
                    else float(rec["reward"])
                )
                rewards.append(sample_reward)
                if rec.get("model"):
                    s_models_in_group.append(str(rec["model"]))

            anchor_injected = False
            replaced_idx = -1
            t_model = primary_teacher_model
            if reward_profile == "strict_pass_gated":
                num_pass = sum(1 for r in rewards if r >= STRICT_PASS_REWARD_THRESHOLD)
                if num_pass == 0 and anchor_teacher and teacher_best is not None:
                    fenced_c, t_model = teacher_best
                    replace_idx = min(range(group_size), key=lambda i: (rewards[i], i))
                    completions[replace_idx] = [{"role": "assistant", "content": fenced_c}]
                    rewards[replace_idx] = 1.0
                    anchor_injected = True
                    replaced_idx = replace_idx
                    off_anchored_cnt += 1
                    num_pass = sum(1 for r in rewards if r >= STRICT_PASS_REWARD_THRESHOLD)

                if num_pass == 0:
                    off_drop_all_fail += 1
                    continue
                if num_pass >= len(rewards):
                    if not include_all_pass_kl_anchor:
                        off_drop_all_pass += 1
                        continue
                    anchor_comp, anchor_rew, used_warn_fb = select_all_pass_kl_anchor(
                        chosen,
                        completions,
                        rewards,
                        length_policy=kl_anchor_length_policy,
                    )
                    completions = [anchor_comp]
                    rewards = [anchor_rew]
                    assert_kl_anchor_zero_advantage(rewards, func_id=fid, opt_level=opt)
                    off_kl_anchor_cnt += 1
                    if is_val:
                        off_kl_anchor_val_cnt += 1
                    else:
                        off_kl_anchor_train_cnt += 1
                    if used_warn_fb:
                        off_kl_anchor_warn_fallback_cnt += 1
                    spread = 0.0
                    off_pass_count_histogram[str(num_pass)] += 1
                    off_reward_tier_counts[f"{anchor_rew:.2f}"] += 1
                else:
                    assert_strict_pass_gated_sign_purity(
                        rewards,
                        func_id=fid,
                        opt_level=opt,
                        fail_reward_ceiling=compile_ok_reward,
                    )
                    spread = max(rewards) - min(rewards)
                    off_pass_count_histogram[str(num_pass)] += 1
                    for r in rewards:
                        off_reward_tier_counts[f"{r:.2f}"] += 1
            else:
                if max(rewards) < 1.0:
                    if anchor_teacher and teacher_best is not None:
                        fenced_c, t_model = teacher_best
                        replace_idx = min(range(group_size), key=lambda i: (rewards[i], i))
                        completions[replace_idx] = [{"role": "assistant", "content": fenced_c}]
                        rewards[replace_idx] = 1.0
                        anchor_injected = True
                        replaced_idx = replace_idx
                        off_anchored_cnt += 1
                    elif effective_require_perfect:
                        off_drop_no_anchor += 1
                        continue

                spread = max(rewards) - min(rewards)
                if len(completions) < 2 or spread <= 1e-6:
                    off_drop_zero_var += 1
                    continue

                if max(rewards) < 1.0:
                    off_partial_credit_cnt += 1
            off_spreads.append(spread)
            off_max_prompt_chars_kept = max(off_max_prompt_chars_kept, prompt_chars)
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
    assert train_ids.isdisjoint(val_ids), "Train/val func_id overlap detected"
    assert {r["func_id"] for r in offline_train}.isdisjoint({r["func_id"] for r in offline_val})
    if not only_offline_grpo:
        assert {r["func_id"] for r in env_train}.isdisjoint({r["func_id"] for r in env_val})
        assert {r["func_id"] for r in sft_train}.isdisjoint({r["func_id"] for r in sft_val})

    output_dir.mkdir(parents=True, exist_ok=True)

    _atomic_write_jsonl(output_dir / f"{resolved_offline_name}_train.jsonl", offline_train)
    _atomic_write_jsonl(output_dir / f"{resolved_offline_name}_val.jsonl", offline_val)

    hf_saved: dict[str, bool] = {}
    if not only_offline_grpo:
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

        if export_hf_datasets:
            hf_saved["env_grpo_dataset"] = _save_hf_dataset_dict(
                env_train, env_val, output_dir / "env_grpo_dataset", required=require_hf_datasets
            )
            hf_saved["sft_dataset"] = _save_hf_dataset_dict(
                sft_train, sft_val, output_dir / "sft_dataset", required=require_hf_datasets
            )

    if export_hf_datasets:
        offline_ds_key = f"{resolved_offline_name}_dataset"
        hf_saved[offline_ds_key] = _save_hf_dataset_dict(
            offline_train,
            offline_val,
            output_dir / offline_ds_key,
            required=require_hf_datasets,
        )

    off_total = len(offline_train) + len(offline_val)
    active_train_funcs = len(train_ids & task_fids)
    active_val_funcs = len(val_ids & task_fids)
    offline_grpo_stats: dict[str, Any] = {
        "offline_grpo_name": resolved_offline_name,
        "reward_profile": reward_profile,
        "sign_purity_verified": reward_profile == "strict_pass_gated",
        "group_size": group_size,
        "anchor_teacher": anchor_teacher,
        "require_perfect": effective_require_perfect,
        "preserve_raw_response": preserve_raw_response,
        "max_prompt_chars_limit": max_prompt_chars,
        "max_prompt_chars_kept": off_max_prompt_chars_kept,
        "train_rows": len(offline_train),
        "val_rows": len(offline_val),
        "total_rows": off_total,
        "anchored_groups": off_anchored_cnt,
        "partial_credit_groups": off_partial_credit_cnt,
        "dropped_max_prompt_chars": off_drop_max_prompt_chars,
        "dropped_insufficient_samples": off_drop_insuff,
        "dropped_no_perfect_anchor": off_drop_no_anchor,
        "dropped_zero_variance": off_drop_zero_var,
        "dropped_all_pass": off_drop_all_pass,
        "dropped_all_fail": off_drop_all_fail,
        "include_all_pass_kl_anchor": include_all_pass_kl_anchor,
        "kl_anchor_groups": off_kl_anchor_cnt,
        "kl_anchor_train_groups": off_kl_anchor_train_cnt,
        "kl_anchor_val_groups": off_kl_anchor_val_cnt,
        "kl_anchor_warn_fallback_groups": off_kl_anchor_warn_fallback_cnt,
        "reward_tier_counts": dict(sorted(off_reward_tier_counts.items())),
        "pass_count_histogram": dict(
            sorted(off_pass_count_histogram.items(), key=lambda kv: int(kv[0]))
        ),
        "mean_reward_spread": (sum(off_spreads) / len(off_spreads)) if off_spreads else 0.0,
    }

    if only_offline_grpo:
        offline_summary: dict[str, Any] = {
            "open_weight_policy": "permissive_open_weight_only",
            "only_offline_grpo": True,
            "offline_grpo_name": resolved_offline_name,
            "reward_profile": reward_profile,
            "teacher_model": primary_teacher_model,
            "student_model": primary_student_model,
            "holdout_functions_checked": gate.total_holdout_functions,
            "split_manifest": str(split_manifest_path) if split_manifest_path is not None else None,
            "total_functions": active_train_funcs + active_val_funcs,
            "train_functions": active_train_funcs,
            "val_functions": active_val_funcs,
            "train_val_disjoint": train_ids.isdisjoint(val_ids),
            "total_tasks": len(tasks),
            "max_prompt_chars": observed_max_prompt_chars,
            "est_max_prompt_tokens": (observed_max_prompt_chars // 3) + 64,
            "offline_grpo": offline_grpo_stats,
            "hf_datasets_exported": hf_saved,
        }
        _atomic_write_json(output_dir / f"{resolved_offline_name}_summary.json", offline_summary)
        return offline_summary

    sft_total = len(sft_train) + len(sft_val)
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
        "total_functions": active_train_funcs + active_val_funcs,
        "train_functions": active_train_funcs,
        "val_functions": active_val_funcs,
        "train_val_disjoint": train_ids.isdisjoint(val_ids),
        "total_tasks": len(tasks),
        "category_task_counts": dict(sorted(category_counts.items())),
        "max_prompt_chars": observed_max_prompt_chars,
        "est_max_prompt_tokens": (observed_max_prompt_chars // 3) + 64,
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
        "offline_grpo": offline_grpo_stats,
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
        "--split-manifest",
        type=Path,
        default=None,
        help="Optional split_manifest.json to pin exact train/val func_id splits.",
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
        "--require-perfect",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Require max(reward) >= 1.0 in each Offline GRPO group after optional teacher "
            "anchoring (default: True when --anchor-teacher, False when --no-anchor-teacher)."
        ),
    )
    parser.add_argument(
        "--preserve-raw-response",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Preserve full student raw_response.strip() (including pre-fence analysis) "
            "for Offline GRPO completions instead of clean_fenced_c."
        ),
    )
    parser.add_argument(
        "--preserve-thinking",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Preserve raw <|channel>thought...<channel|> reasoning traces in Offline GRPO "
            "completions (for Thinking-ON training with gemma4-text-thinking-on.jinja)."
        ),
    )
    parser.add_argument(
        "--only-offline-grpo",
        action="store_true",
        help=(
            "Build ONLY <offline-grpo-name>_{train,val}.jsonl, <offline-grpo-name>_dataset/, and "
            "<offline-grpo-name>_summary.json without overwriting SFT, Env GRPO, or split_manifest."
        ),
    )
    parser.add_argument(
        "--reward-profile",
        choices=VALID_REWARD_PROFILES,
        default="default",
        help=(
            "Offline GRPO reward computation profile: 'default' uses stored rollout rewards; "
            "'strict_pass_gated' computes gated {1.00, 0.95, 0.05, 0.00} rewards, keeps only "
            "1 <= num_pass <= K-1 groups, and enforces sign purity."
        ),
    )
    parser.add_argument(
        "--compile-ok-reward",
        type=float,
        default=STRICT_FAIL_REWARD_CEILING,
        help=(
            "Reward assigned to compiling-but-failing completions under "
            f"--reward-profile strict_pass_gated (default: {STRICT_FAIL_REWARD_CEILING}; "
            "use 0.15 for v3 to sharpen compile-fail penalty while preserving sign purity)."
        ),
    )
    parser.add_argument(
        "--include-all-pass-kl-anchor",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Under --reward-profile strict_pass_gated, retain all-pass (K/K) tasks as K=1 "
            "zero-advantage KL-anchor rows (0-warning clean trajectory, with min-warning "
            "shortest fallback). Requires drop_degenerate_groups: false in Halo config."
        ),
    )
    parser.add_argument(
        "--kl-anchor-length-policy",
        choices=VALID_KL_ANCHOR_LENGTH_POLICIES,
        default="shortest",
        help=(
            "How to choose among 0-warning clean trajectories for K=1 KL anchors: "
            "'shortest' (default) or 'median' (lower-median length)."
        ),
    )
    parser.add_argument(
        "--offline-grpo-name",
        default=DEFAULT_OFFLINE_GRPO_NAME,
        help=(
            "Output file/directory prefix for Offline GRPO artifacts "
            f"(default: {DEFAULT_OFFLINE_GRPO_NAME}, e.g. offline_grpo_v2)."
        ),
    )
    parser.add_argument(
        "--max-prompt-chars",
        type=int,
        default=DEFAULT_MAX_PROMPT_CHARS,
        help=(
            "Drop Offline GRPO rows whose total prompt characters exceed this limit "
            f"(default: {DEFAULT_MAX_PROMPT_CHARS}; 0 disables)."
        ),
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
        split_manifest_path=args.split_manifest,
        val_ratio=args.val_ratio,
        seed=args.seed,
        allow_reference_fallback=args.allow_reference_fallback,
        group_size=args.group_size,
        anchor_teacher=args.anchor_teacher,
        require_perfect=args.require_perfect,
        preserve_raw_response=args.preserve_raw_response,
        preserve_thinking=args.preserve_thinking,
        only_offline_grpo=args.only_offline_grpo,
        reward_profile=args.reward_profile,
        compile_ok_reward=args.compile_ok_reward,
        include_all_pass_kl_anchor=args.include_all_pass_kl_anchor,
        kl_anchor_length_policy=args.kl_anchor_length_policy,
        offline_grpo_name=args.offline_grpo_name,
        max_prompt_chars=args.max_prompt_chars,
        export_hf_datasets=args.export_hf_datasets,
        require_hf_datasets=args.require_hf_datasets,
        compiler=args.compiler,
        compile_timeout_s=args.compile_timeout,
        run_timeout_s=args.run_timeout,
    )
    if args.only_offline_grpo:
        off = summary["offline_grpo"]
        print(  # noqa: T201
            f"Built Offline GRPO dataset ({off['offline_grpo_name']}, "
            f"profile={off['reward_profile']}) in {args.output_dir}: "
            f"train={off['train_rows']} val={off['val_rows']} total={off['total_rows']} "
            f"(partial_credit={off['partial_credit_groups']}, "
            f"anchored={off['anchored_groups']}, "
            f"dropped_prompt_len={off['dropped_max_prompt_chars']}, "
            f"dropped_zero_var={off['dropped_zero_variance']}, "
            f"dropped_all_pass={off['dropped_all_pass']}, "
            f"kl_anchor_groups={off['kl_anchor_groups']}, "
            f"dropped_all_fail={off['dropped_all_fail']})"
        )
    else:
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
