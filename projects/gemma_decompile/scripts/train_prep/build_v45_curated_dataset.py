"""Build Arm A ``offline_grpo_v45_curated`` dataset (trusted-region + high-confidence K=16 mining).

Merges Gate 1 Thinking-ON K=6 rollouts with ONLY high-confidence Step 2A K=16 mined tasks:
- Curated K=16 admission filter: ``pass_count >= 2`` out of 16 AND at least one Clean Pass
  (0-warn, Ghidra-clean, closed ``<channel|>``, not truncated) with ``completion_tokens <= 6000``.
  Rejects noisy 1/16 lucky hits and long wandering trajectories.
- Gentle group-relative concise-thinking rewards ``{1.00, 0.98, 0.93, 0.15, 0.00}``:
  - ``1.00``: Clean Pass AND ``completion_tokens <= L_med`` (or ``<= 6000`` if single Clean Pass)
  - ``0.98``: Clean Pass AND ``completion_tokens > L_med``
  - ``0.93``: Pass (warnings or minor cleanliness issues)
  - ``0.15``: Compile OK (``status == "ok"``, closed ``<channel|>``, not truncated) but failed tests
  - ``0.00``: Compile fail, unclosed ``<channel|>``, truncation, safety violation, or error
- Mechanical strict sign-purity assertion on every mixed group + K=1 median Clean KL anchors.
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from scripts.train_prep.build_v5_thinking_dataset import (
    _build_token_counter,
    classify_rollout_outcome,
    compute_completion_token_count,
    select_kl_anchor_record,
    subsample_k16_to_balanced_k6,
)

V45_CONCISE_CLEAN_REWARD = 1.00
V45_LONG_CLEAN_REWARD = 0.98
V45_WARN_PASS_REWARD = 0.93
V45_COMPILE_ONLY_REWARD = 0.15
V45_HARD_FAIL_REWARD = 0.00
V45_SINGLE_CLEAN_LIMIT = 6000
_EPS = 1e-9


def is_high_confidence_k16_task(
    records: Sequence[Mapping[str, Any]],
    *,
    min_passes: int = 2,
    max_clean_tokens: int = 6000,
    token_counter: Callable[[str], int] | None = None,
) -> bool:
    """Return True iff K=16 pool has ``>= min_passes`` passes AND a clean pass ``<= max_clean_tokens``."""
    outcomes = [classify_rollout_outcome(r) for r in records]
    pass_count = sum(o in ("clean_pass", "warn_pass") for o in outcomes)
    if pass_count < min_passes:
        return False
    for rec, out in zip(records, outcomes, strict=True):
        if out == "clean_pass":
            tlen = compute_completion_token_count(rec, token_counter)
            if tlen <= max_clean_tokens:
                return True
    return False


def score_group_v45_curated(
    records: Sequence[Mapping[str, Any]],
    *,
    token_counter: Callable[[str], int] | None = None,
    single_clean_limit: int = V45_SINGLE_CLEAN_LIMIT,
) -> tuple[list[float], list[int], list[str]]:
    """Compute gentle group-relative rewards ``{1.00, 0.98, 0.93, 0.15, 0.00}``."""
    outcomes = [classify_rollout_outcome(r) for r in records]
    tok_lens = [compute_completion_token_count(r, token_counter) for r in records]
    clean_lens = [tok for out, tok in zip(outcomes, tok_lens, strict=True) if out == "clean_pass"]
    med = float(statistics.median(clean_lens)) if len(clean_lens) >= 2 else float(single_clean_limit)

    rewards: list[float] = []
    for out, tok in zip(outcomes, tok_lens, strict=True):
        if out == "clean_pass":
            rewards.append(V45_CONCISE_CLEAN_REWARD if tok <= med else V45_LONG_CLEAN_REWARD)
        elif out == "warn_pass":
            rewards.append(V45_WARN_PASS_REWARD)
        elif out == "compile_ok":
            rewards.append(V45_COMPILE_ONLY_REWARD)
        else:
            rewards.append(V45_HARD_FAIL_REWARD)
    return rewards, tok_lens, outcomes


def assert_v45_sign_purity(
    rewards: Sequence[float],
    *,
    func_id: str = "",
    opt_level: str = "",
) -> None:
    """Assert every Pass reward ``> group_mean`` and every Fail reward ``< group_mean``."""
    label = f"({func_id}, {opt_level})" if func_id or opt_level else "group"
    if len(rewards) < 2:
        raise AssertionError(f"Sign-purity failure for {label}: group size {len(rewards)} < 2")
    pass_r = [float(r) for r in rewards if float(r) >= V45_WARN_PASS_REWARD - _EPS]
    fail_r = [float(r) for r in rewards if float(r) <= V45_COMPILE_ONLY_REWARD + _EPS]
    if len(pass_r) + len(fail_r) != len(rewards) or not pass_r or not fail_r:
        raise AssertionError(f"Sign-purity failure for {label}: invalid band/mix {list(rewards)}")
    mean = sum(float(r) for r in rewards) / len(rewards)
    if not all(r > mean + _EPS for r in pass_r) or not all(r < mean - _EPS for r in fail_r):
        raise AssertionError(
            f"Sign-purity violation for {label}: mean={mean:.6f}, rewards={list(rewards)}"
        )


def build_v45_curated_dataset(
    *,
    env_train_path: Path,
    env_val_path: Path,
    gate1_rollouts_path: Path,
    mined_k16_rollouts_path: Path,
    output_dir: Path,
    holdout_paths: Sequence[Path] = (),
    tokenizer_model: str | None = None,
    min_k16_passes: int = 2,
    max_k16_clean_tokens: int = 6000,
    max_prompt_chars: int = 24000,
    group_size: int = 6,
    upload_repo_id: str | None = None,
    config_name: str = "offline_grpo_v45_curated",
) -> dict[str, Any]:
    """Build and optionally upload ``offline_grpo_v45_curated`` DatasetDict."""
    token_counter = _build_token_counter(tokenizer_model)

    holdout_ids: set[str] = set()
    for hp in holdout_paths:
        if hp.is_file():
            for line in hp.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    holdout_ids.add(str(json.loads(line)["func_id"]))

    env_tasks: dict[tuple[str, str], tuple[str, dict[str, Any]]] = {}
    for split, p in (("train", env_train_path), ("test", env_val_path)):
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                key = (str(r["func_id"]), str(r["opt_level"]))
                assert key[0] not in holdout_ids, f"Holdout leak: {key}"
                env_tasks[key] = (split, r)

    gate1_by_task: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for line in gate1_rollouts_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            gate1_by_task[(str(r["func_id"]), str(r["opt_level"]))].append(r)

    mined_by_task: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    if mined_k16_rollouts_path.is_file():
        for line in mined_k16_rollouts_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                mined_by_task[(str(r["func_id"]), str(r["opt_level"]))].append(r)

    train_rows: list[dict[str, Any]] = []
    test_rows: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    reward_hist: Counter[str] = Counter()

    for key, (split, env_row) in sorted(env_tasks.items()):
        prompt_msgs = env_row["prompt"]
        if sum(len(str(m.get("content", ""))) for m in prompt_msgs) > max_prompt_chars:
            counts["dropped_max_prompt_chars"] += 1
            continue

        g1 = gate1_by_task.get(key, [])
        g1_passes = sum(
            classify_rollout_outcome(r) in ("clean_pass", "warn_pass") for r in g1
        )

        selected: list[dict[str, Any]] | None = None
        source_tag = ""
        is_kl_anchor = False

        if len(g1) >= group_size and g1_passes == len(g1):
            selected = [select_kl_anchor_record(g1, token_counter=token_counter)]
            source_tag = "gate1_all_pass_kl_anchor"
            is_kl_anchor = True
        elif len(g1) >= group_size and 1 <= g1_passes < len(g1):
            selected = list(g1[:group_size])
            source_tag = "gate1_mixed"
        elif key in mined_by_task:
            pool = mined_by_task[key]
            if not is_high_confidence_k16_task(
                pool,
                min_passes=min_k16_passes,
                max_clean_tokens=max_k16_clean_tokens,
                token_counter=token_counter,
            ):
                counts[f"k16_filtered_low_conf_{split}"] += 1
                continue
            sub = subsample_k16_to_balanced_k6(
                pool, group_size=group_size, max_positives=3, token_counter=token_counter
            )
            if sub is None:
                counts[f"k16_unmixed_{split}"] += 1
                continue
            selected = sub
            source_tag = "k16_curated_high_conf"
        else:
            counts[f"dropped_unsolved_{split}"] += 1
            continue

        if is_kl_anchor:
            rewards = [V45_CONCISE_CLEAN_REWARD]
        else:
            rewards, _, _ = score_group_v45_curated(selected, token_counter=token_counter)
            assert_v45_sign_purity(rewards, func_id=key[0], opt_level=key[1])

        for rv in rewards:
            reward_hist[f"{rv:.2f}"] += 1

        row = {
            "prompt": prompt_msgs,
            "completions": [[{"role": "assistant", "content": str(r["raw_response"])}] for r in selected],
            "rewards": rewards,
            "func_id": key[0],
            "opt_level": key[1],
            "category": str(env_row.get("category", "")),
            "teacher_model": "google/gemma-4-E4B-it",
            "student_model": "google/gemma-4-E4B-it",
            "anchor_injected": is_kl_anchor,
            "replaced_index": -1,
            "source_tag": source_tag,
        }
        counts[f"{source_tag}_{split}"] += 1
        (train_rows if split == "train" else test_rows).append(row)

    train_fids = {r["func_id"] for r in train_rows}
    test_fids = {r["func_id"] for r in test_rows}
    assert train_fids.isdisjoint(test_fids), "Train/test func_id overlap!"
    assert train_fids.isdisjoint(holdout_ids) and test_fids.isdisjoint(holdout_ids), "Holdout leak!"

    output_dir.mkdir(parents=True, exist_ok=True)
    from datasets import Dataset, DatasetDict  # noqa: PLC0415

    ds_dict = DatasetDict(
        {"train": Dataset.from_list(train_rows), "test": Dataset.from_list(test_rows)}
    )
    ds_dict.save_to_disk(str(output_dir / f"{config_name}_dataset"))

    tr_exp = sum(len(r["completions"]) for r in train_rows)
    te_exp = sum(len(r["completions"]) for r in test_rows)
    summary = {
        "config_name": config_name,
        "train_groups": len(train_rows),
        "test_groups": len(test_rows),
        "train_expanded_rows": tr_exp,
        "test_expanded_rows": te_exp,
        "estimated_steps_per_epoch_ga8": round(tr_exp / 8.0, 1),
        "sign_purity_verified": True,
        "holdout_overlap": 0,
        "counts": dict(sorted(counts.items())),
        "reward_histogram": dict(sorted(reward_hist.items())),
    }
    (output_dir / f"{config_name}_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    if upload_repo_id:
        from huggingface_hub import HfApi  # noqa: PLC0415

        api = HfApi()
        assert api.repo_info(upload_repo_id, repo_type="dataset").private is True
        ds_dict.push_to_hub(
            upload_repo_id,
            config_name=config_name,
            private=True,
            commit_message=(
                f"Upload {config_name} ({len(train_rows)} train / {len(test_rows)} test groups, "
                "curated K=16 >=2/16 & <=6000 tok, gentle {1.00, 0.98, 0.93, 0.15, 0.00})"
            ),
        )
        summary["uploaded_to"] = f"{upload_repo_id}:{config_name}"
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build Arm A offline_grpo_v45_curated dataset.")
    parser.add_argument("--env-train", type=Path, required=True)
    parser.add_argument("--env-val", type=Path, required=True)
    parser.add_argument("--gate1-rollouts", type=Path, required=True)
    parser.add_argument("--mined-k16-rollouts", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--holdout", type=Path, action="append", default=[])
    parser.add_argument("--tokenizer-model", default=None)
    parser.add_argument("--upload-repo-id", default=None)
    parser.add_argument("--config-name", default="offline_grpo_v45_curated")
    args = parser.parse_args(argv)

    summary = build_v45_curated_dataset(
        env_train_path=args.env_train,
        env_val_path=args.env_val,
        gate1_rollouts_path=args.gate1_rollouts,
        mined_k16_rollouts_path=args.mined_k16_rollouts,
        output_dir=args.output_dir,
        holdout_paths=args.holdout,
        tokenizer_model=args.tokenizer_model,
        upload_repo_id=args.upload_repo_id,
        config_name=args.config_name,
    )
    print(json.dumps(summary, indent=2), flush=True)  # noqa: T201
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
