"""Build Phase 2 Offline GRPO v5 dataset (``offline_grpo_thinking_on_v5``).

Combines Gate 1 Thinking-ON K=6 rollouts with Step 2A K=16 deep-mining rollouts on
previously unsolved tasks:
1. Balanced ``K=6`` subsampling on newly solved K=16 tasks (up to 3 passing traces
   preferring Clean Pass, filled to K=6 with balanced Compile-only and Compile-fail
   on-policy negatives).
2. Group-relative concise-thinking reward profile ``{1.00, 0.96, 0.90, 0.15, 0.00}``:
   - ``1.00``: Clean Pass (0-warn, Ghidra-clean, closed ``<channel|>``, not truncated)
     with ``completion_tokens <= L_med`` (median clean-pass token length within the
     same group; when the group has only 1 Clean Pass, ``<= 6000`` tokens).
   - ``0.96``: Clean Pass with ``completion_tokens > L_med`` (or ``> 6000`` if single).
   - ``0.90``: Pass (all tests pass, closed ``<channel|>``, not truncated, but warnings
     or minor style/cleanliness issues).
   - ``0.15``: Compile OK (compiled, ``status == "ok"``, closed ``<channel|>``, not
     truncated, no safety violations) but failed tests.
   - ``0.00``: Compile failure, crash/timeout/harness error, safety violation, unclosed
     ``<|channel>thought``, truncation (``finish_reason == "length"``), or API error.
3. Strict mechanical sign-purity assertion on every mixed group (every Pass > mean >
   every Fail, 0 violations) and ``K=1`` Clean KL anchors for ``all_pass`` tasks.
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

SINGLE_CLEAN_CONCISE_TOKEN_LIMIT = 6000
CONCISE_CLEAN_REWARD = 1.00
LONG_CLEAN_REWARD = 0.96
WARN_PASS_REWARD = 0.90
COMPILE_ONLY_REWARD = 0.15
HARD_FAIL_REWARD = 0.00
_EPS = 1e-9


def is_closed_thinking_complete(rec: Mapping[str, Any]) -> bool:
    """Return True iff the rollout finished cleanly with closed ``<channel|>`` when thinking."""
    if rec.get("api_error"):
        return False
    finish_reason = str(rec.get("finish_reason") or "").strip().lower()
    if bool(rec.get("truncated")) or finish_reason == "length":
        return False
    raw = str(rec.get("raw_response") or "")
    if not raw.strip():
        return False
    if "<|channel>thought" in raw and "<channel|>" not in raw:
        return False
    return "<channel|>" in raw


def classify_rollout_outcome(rec: Mapping[str, Any]) -> str:
    """Classify a single Thinking-ON rollout into ``clean_pass|warn_pass|compile_ok|fail``."""
    if not is_closed_thinking_complete(rec):
        return "fail"
    if bool(rec.get("safety_violations")):
        return "fail"
    if not bool(rec.get("compiled")):
        return "fail"
    status = str(rec.get("status") or "").strip().lower()
    if status != "ok":
        return "fail"
    total_cases = int(rec.get("total_cases") or 0)
    passed_cases = int(rec.get("passed_cases") or 0)
    if total_cases <= 0:
        return "fail"
    if passed_cases == total_cases:
        is_clean = (
            int(rec.get("warning_count") or 0) == 0
            and not bool(rec.get("ghidra_artifacts"))
            and not bool(rec.get("compliance_violations"))
        )
        return "clean_pass" if is_clean else "warn_pass"
    return "compile_ok"


def compute_completion_token_count(
    rec: Mapping[str, Any],
    token_counter: Callable[[str], int] | None = None,
) -> int:
    """Return exact token length of ``raw_response`` (falling back to recorded/char estimate)."""
    raw = str(rec.get("raw_response") or "")
    if token_counter is not None and raw:
        return int(token_counter(raw))
    recorded = rec.get("completion_tokens")
    if isinstance(recorded, int) and recorded > 0:
        return recorded
    return max(1, len(raw) // 4)


def score_group_concise_thinking(
    records: Sequence[Mapping[str, Any]],
    *,
    token_counter: Callable[[str], int] | None = None,
    single_clean_limit: int = SINGLE_CLEAN_CONCISE_TOKEN_LIMIT,
) -> tuple[list[float], list[int], list[str]]:
    """Compute group-relative concise-thinking rewards ``{1.00, 0.96, 0.90, 0.15, 0.00}``."""
    outcomes = [classify_rollout_outcome(r) for r in records]
    tok_lens = [compute_completion_token_count(r, token_counter) for r in records]
    clean_lens = [tok for out, tok in zip(outcomes, tok_lens, strict=True) if out == "clean_pass"]

    median_clean_len = (
        float(statistics.median(clean_lens))
        if len(clean_lens) >= 2
        else float(single_clean_limit)
    )

    rewards: list[float] = []
    for out, tok in zip(outcomes, tok_lens, strict=True):
        if out == "clean_pass":
            rewards.append(
                CONCISE_CLEAN_REWARD if tok <= median_clean_len else LONG_CLEAN_REWARD
            )
        elif out == "warn_pass":
            rewards.append(WARN_PASS_REWARD)
        elif out == "compile_ok":
            rewards.append(COMPILE_ONLY_REWARD)
        else:
            rewards.append(HARD_FAIL_REWARD)
    return rewards, tok_lens, outcomes


def assert_v5_sign_purity(
    rewards: Sequence[float],
    *,
    func_id: str = "",
    opt_level: str = "",
) -> None:
    """Assert every Pass reward ``> group_mean`` and every Fail reward ``< group_mean``."""
    label = f"({func_id}, {opt_level})" if func_id or opt_level else "group"
    if len(rewards) < 2:
        raise AssertionError(f"Sign-purity failure for {label}: group size {len(rewards)} < 2")
    pass_r = [float(r) for r in rewards if float(r) >= WARN_PASS_REWARD - _EPS]
    fail_r = [float(r) for r in rewards if float(r) <= COMPILE_ONLY_REWARD + _EPS]
    if len(pass_r) + len(fail_r) != len(rewards):
        raise AssertionError(
            f"Sign-purity failure for {label}: reward outside allowed bands: {list(rewards)}"
        )
    if not pass_r or not fail_r:
        raise AssertionError(
            f"Sign-purity failure for {label}: expected mixed pass/fail, got {list(rewards)}"
        )
    mean = sum(float(r) for r in rewards) / len(rewards)
    if not all(r > mean + _EPS for r in pass_r):
        raise AssertionError(
            f"Sign-purity violation for {label}: pass <= mean ({mean:.6f}) in {list(rewards)}"
        )
    if not all(r < mean - _EPS for r in fail_r):
        raise AssertionError(
            f"Sign-purity violation for {label}: fail >= mean ({mean:.6f}) in {list(rewards)}"
        )


def subsample_k16_to_balanced_k6(
    records: Sequence[Mapping[str, Any]],
    *,
    group_size: int = 6,
    max_positives: int = 3,
    token_counter: Callable[[str], int] | None = None,
) -> list[dict[str, Any]] | None:
    """Subsample a K=16 mining pool into a balanced K=6 mixed group (or None if unmixed).

    Prefers up to ``max_positives`` passing completions (Clean Pass first, spanning concise
    and median lengths), then fills the remaining slots with a balanced mix of Compile-only
    and hard Compile-fail/unclosed on-policy negatives.
    """
    annotated: list[tuple[str, int, int, dict[str, Any]]] = []
    for idx, rec in enumerate(records):
        out = classify_rollout_outcome(rec)
        tlen = compute_completion_token_count(rec, token_counter)
        annotated.append((out, tlen, idx, dict(rec)))

    clean_passes = sorted(
        [a for a in annotated if a[0] == "clean_pass"], key=lambda x: (x[1], x[2])
    )
    warn_passes = sorted(
        [a for a in annotated if a[0] == "warn_pass"], key=lambda x: (x[1], x[2])
    )
    compile_fails = sorted(
        [a for a in annotated if a[0] == "compile_ok"],
        key=lambda x: (-int(x[3].get("passed_cases") or 0), x[1], x[2]),
    )
    hard_fails = sorted(
        [a for a in annotated if a[0] == "fail"], key=lambda x: (x[1], x[2])
    )

    all_passes = clean_passes + warn_passes
    all_fails = compile_fails + hard_fails
    if not all_passes or not all_fails:
        return None
    if len(all_passes) + len(all_fails) < group_size:
        return None

    # Choose up to min(max_positives, group_size - 1) positives (Clean Pass first)
    n_pos_target = min(max_positives, len(all_passes), group_size - 1)
    n_neg_target = group_size - n_pos_target
    if len(all_fails) < n_neg_target:
        n_neg_target = len(all_fails)
        n_pos_target = group_size - n_neg_target

    # Pick positives: prefer Clean Pass spanning shortest -> median -> longer for concise signal
    chosen_pos: list[tuple[str, int, int, dict[str, Any]]] = []
    if len(clean_passes) >= n_pos_target:
        if n_pos_target == 1:
            chosen_pos = [clean_passes[0]]
        elif n_pos_target == 2:
            chosen_pos = [clean_passes[0], clean_passes[-1]]
        else:
            mid = len(clean_passes) // 2
            idxs = [0, mid, len(clean_passes) - 1]
            seen_i: set[int] = set()
            for ii in idxs:
                if ii not in seen_i:
                    chosen_pos.append(clean_passes[ii])
                    seen_i.add(ii)
            for item in clean_passes:
                if len(chosen_pos) >= n_pos_target:
                    break
                if item[2] not in {c[2] for c in chosen_pos}:
                    chosen_pos.append(item)
    else:
        chosen_pos = list(clean_passes) + warn_passes[: n_pos_target - len(clean_passes)]

    # Balance negatives between compile_ok and hard_fail (alternating)
    chosen_neg: list[tuple[str, int, int, dict[str, Any]]] = []
    ci, hi = 0, 0
    while len(chosen_neg) < n_neg_target:
        added = False
        if ci < len(compile_fails) and len(chosen_neg) < n_neg_target:
            chosen_neg.append(compile_fails[ci])
            ci += 1
            added = True
        if hi < len(hard_fails) and len(chosen_neg) < n_neg_target:
            chosen_neg.append(hard_fails[hi])
            hi += 1
            added = True
        if not added:
            break

    combined = chosen_pos + chosen_neg
    if len(combined) != group_size:
        return None
    return [c[3] for c in combined]


def select_kl_anchor_record(
    records: Sequence[Mapping[str, Any]],
    *,
    token_counter: Callable[[str], int] | None = None,
) -> dict[str, Any]:
    """Select median-length Clean Pass (fallback: median Warn Pass) for K=1 KL anchor."""
    clean = [
        (compute_completion_token_count(r, token_counter), i, dict(r))
        for i, r in enumerate(records)
        if classify_rollout_outcome(r) == "clean_pass"
    ]
    pool = clean
    if not pool:
        pool = [
            (compute_completion_token_count(r, token_counter), i, dict(r))
            for i, r in enumerate(records)
            if classify_rollout_outcome(r) == "warn_pass"
        ]
    if not pool:
        raise ValueError("Cannot select KL anchor from records with 0 passing rollouts")
    pool.sort(key=lambda x: (x[0], x[1]))
    return pool[(len(pool) - 1) // 2][2]


def _build_token_counter(tokenizer_model: str | None) -> Callable[[str], int] | None:
    if not tokenizer_model:
        return None
    p = Path(tokenizer_model)
    if p.is_file() and p.name.endswith(".json"):
        from tokenizers import Tokenizer  # noqa: PLC0415

        fast_tok = Tokenizer.from_file(str(p))

        def _count_fast(text: str) -> int:
            return len(fast_tok.encode(text, add_special_tokens=False).ids)

        return _count_fast
    from transformers import AutoTokenizer  # noqa: PLC0415

    tok = AutoTokenizer.from_pretrained(tokenizer_model)

    def _count(text: str) -> int:
        return len(tok.encode(text, add_special_tokens=False))

    return _count


def build_v5_dataset(
    *,
    env_train_path: Path,
    env_val_path: Path,
    gate1_rollouts_path: Path,
    mined_k16_rollouts_path: Path,
    output_dir: Path,
    holdout_paths: Sequence[Path] = (),
    tokenizer_model: str | None = None,
    max_prompt_chars: int = 24000,
    group_size: int = 6,
    upload_repo_id: str | None = None,
    config_name: str = "offline_grpo_thinking_on_v5",
) -> dict[str, Any]:
    """Build and optionally upload ``offline_grpo_thinking_on_v5`` DatasetDict."""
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
                assert key[0] not in holdout_ids, f"Holdout leak detected: {key}"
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
    stats_counts: Counter[str] = Counter()
    reward_hist: Counter[str] = Counter()
    clean_tok_lens: list[int] = []

    for key, (split, env_row) in sorted(env_tasks.items()):
        prompt_msgs = env_row["prompt"]
        pchars = sum(len(str(m.get("content", ""))) for m in prompt_msgs)
        if pchars > max_prompt_chars:
            stats_counts["dropped_max_prompt_chars"] += 1
            continue

        g1 = gate1_by_task.get(key, [])
        g1_outcomes = [classify_rollout_outcome(r) for r in g1]
        g1_passes = sum(o in ("clean_pass", "warn_pass") for o in g1_outcomes)

        selected: list[dict[str, Any]] | None = None
        source_tag = ""
        is_kl_anchor = False

        if len(g1) >= group_size and g1_passes == len(g1):
            # All-pass K=1 Clean KL anchor (median length, advantage=0.0)
            anchor = select_kl_anchor_record(g1, token_counter=token_counter)
            selected = [anchor]
            source_tag = "gate1_all_pass_kl_anchor"
            is_kl_anchor = True
        elif len(g1) >= group_size and 1 <= g1_passes < len(g1):
            selected = list(g1[:group_size])
            source_tag = "gate1_mixed"
        elif key in mined_by_task:
            sub = subsample_k16_to_balanced_k6(
                mined_by_task[key],
                group_size=group_size,
                max_positives=3,
                token_counter=token_counter,
            )
            if sub is not None:
                selected = sub
                source_tag = "step2a_k16_mined_mixed"
            else:
                stats_counts[f"unsolved_after_k16_{split}"] += 1
                continue
        else:
            stats_counts[f"dropped_unsolved_{split}"] += 1
            continue

        if is_kl_anchor:
            rewards = [CONCISE_CLEAN_REWARD]
            t_lens = [compute_completion_token_count(selected[0], token_counter)]
            clean_tok_lens.extend(t_lens)
            assert len(rewards) == 1 and rewards[0] == 1.0
        else:
            rewards, t_lens, outs = score_group_concise_thinking(
                selected, token_counter=token_counter
            )
            assert_v5_sign_purity(rewards, func_id=key[0], opt_level=key[1])
            for out, tl in zip(outs, t_lens, strict=True):
                if out == "clean_pass":
                    clean_tok_lens.append(tl)

        for rv in rewards:
            reward_hist[f"{rv:.2f}"] += 1

        completions = [[{"role": "assistant", "content": str(r["raw_response"])}] for r in selected]
        row = {
            "prompt": prompt_msgs,
            "completions": completions,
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
        stats_counts[f"{source_tag}_{split}"] += 1
        if split == "train":
            train_rows.append(row)
        else:
            test_rows.append(row)

    # Disjointness assertions
    train_fids = {r["func_id"] for r in train_rows}
    test_fids = {r["func_id"] for r in test_rows}
    assert train_fids.isdisjoint(test_fids), "Train/test func_id overlap!"
    assert train_fids.isdisjoint(holdout_ids) and test_fids.isdisjoint(holdout_ids), "Holdout leak!"

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f"{config_name}_train.jsonl").write_text(
        "\n".join(json.dumps(r) for r in train_rows) + "\n", encoding="utf-8"
    )
    (output_dir / f"{config_name}_test.jsonl").write_text(
        "\n".join(json.dumps(r) for r in test_rows) + "\n", encoding="utf-8"
    )

    from datasets import Dataset, DatasetDict  # noqa: PLC0415

    ds_dict = DatasetDict(
        {
            "train": Dataset.from_list(train_rows),
            "test": Dataset.from_list(test_rows),
        }
    )
    ds_dir = output_dir / f"{config_name}_dataset"
    ds_dict.save_to_disk(str(ds_dir))

    train_expanded_rows = sum(len(r["completions"]) for r in train_rows)
    test_expanded_rows = sum(len(r["completions"]) for r in test_rows)
    summary = {
        "config_name": config_name,
        "train_groups": len(train_rows),
        "test_groups": len(test_rows),
        "train_expanded_rows": train_expanded_rows,
        "test_expanded_rows": test_expanded_rows,
        "estimated_steps_per_epoch_ga8": round(train_expanded_rows / 8.0, 1),
        "sign_purity_verified": True,
        "holdout_overlap": 0,
        "clean_pass_median_tokens": round(statistics.median(clean_tok_lens), 1)
        if clean_tok_lens
        else 0.0,
        "counts": dict(sorted(stats_counts.items())),
        "reward_histogram": dict(sorted(reward_hist.items())),
    }
    (output_dir / f"{config_name}_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    if upload_repo_id:
        from huggingface_hub import HfApi  # noqa: PLC0415

        api = HfApi()
        info = api.repo_info(upload_repo_id, repo_type="dataset")
        assert info.private is True, f"Refusing to push experiment config to public repo: {upload_repo_id}"
        ds_dict.push_to_hub(
            upload_repo_id,
            config_name=config_name,
            private=True,
            commit_message=(
                f"Upload {config_name} ({len(train_rows)} train / {len(test_rows)} test groups, "
                f"group-relative concise-thinking rewards, sign-pure)"
            ),
        )
        summary["uploaded_to"] = f"{upload_repo_id}:{config_name}"

    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build Offline GRPO v5 Thinking-ON dataset.")
    parser.add_argument("--env-train", type=Path, required=True)
    parser.add_argument("--env-val", type=Path, required=True)
    parser.add_argument("--gate1-rollouts", type=Path, required=True)
    parser.add_argument("--mined-k16-rollouts", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--holdout", type=Path, action="append", default=[])
    parser.add_argument("--tokenizer-model", default=None)
    parser.add_argument("--upload-repo-id", default=None)
    parser.add_argument("--config-name", default="offline_grpo_thinking_on_v5")
    args = parser.parse_args(argv)

    summary = build_v5_dataset(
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
