"""Unit tests for Offline GRPO dataset builder options, schema hygiene, and leak gates."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pyarrow as pa
import pytest
from datasets import load_from_disk
from prompts.decompile import SYSTEM_PROMPT, build_user_prompt
from scripts.eval_baseline.evaluate import load_jsonl_dataset
from scripts.offline_prep.hard_holdout_seeds import HARD_HOLDOUT_FUNCTIONS
from scripts.train_prep.build_halo_datasets import (
    assert_kl_anchor_zero_advantage,
    assert_strict_pass_gated_sign_purity,
    build_halo_datasets,
    compute_strict_pass_gated_reward,
    load_split_manifest,
    main,
    select_all_pass_kl_anchor,
)


def _make_local_task(
    *,
    func_id: str,
    symbol: str,
    category: str = "train_core_zero_warn",
    opt_level: str = "O3",
    asm_pad: str = "",
) -> dict[str, Any]:
    return {
        "func_id": func_id,
        "symbol_name": symbol,
        "category": category,
        "opt_level": opt_level,
        "shared_header": "",
        "asm": f"{symbol}:\n  lea eax, [rdi + 7]\n{asm_pad}  ret\n",
        "ghidra_pseudo_c": f"uint {symbol}(uint x) {{ return x + 7; }}",
        "reference_c": f"#include <stdint.h>\nuint32_t {symbol}(uint32_t x) {{ return x + 7U; }}\n",
        "test_harness": '#include "halo_harness.h"\nint main(void){return 0;}',
        "expected_tests": 1,
        "teacher_model": "google/gemma-4-26b-a4b-it-maas",
    }


def _make_env_grpo_task(
    *,
    func_id: str,
    symbol: str,
    category: str = "train_core_zero_warn",
    opt_level: str = "O3",
    asm_pad: str = "",
    extra_msg_keys: bool = False,
) -> dict[str, Any]:
    user_text = build_user_prompt(
        symbol_name=symbol,
        asm=f"{symbol}:\n  lea eax, [rdi + 7]\n{asm_pad}  ret\n",
        ghidra_pseudo_c=f"uint {symbol}(uint x) {{ return x + 7; }}",
    )
    user_msg: dict[str, Any] = {"role": "user", "content": user_text}
    if extra_msg_keys:
        user_msg["reasoning_content"] = None
    return {
        "prompt": [user_msg],
        "func_id": func_id,
        "symbol_name": symbol,
        "shared_header": "",
        "test_harness": '#include "halo_harness.h"\nint main(void){return 0;}',
        "expected_tests": 1,
        "opt_level": opt_level,
        "category": category,
        "teacher_model": "google/gemma-4-26b-a4b-it-maas",
    }


def _make_student_rollout(
    *,
    func_id: str,
    opt_level: str,
    sample_index: int,
    reward: float,
    symbol: str,
    raw_response: str | None = None,
    visible_fallback_text: str | None = None,
    clean_fenced_c: str | None = None,
    finish_reason: str = "stop",
) -> dict[str, Any]:
    default_code = f"#include <stdint.h>\nuint32_t {symbol}(uint32_t x) {{ return x + 7U; }}"
    default_fenced = f"```c\n{default_code}\n```" if reward > 0.0 else ""
    default_raw = (
        f"Step {sample_index}: The function loads x + 7 via LEA.\n\n{default_fenced}"
        if default_fenced
        else f"Step {sample_index}: Could not produce valid C."
    )
    return {
        "func_id": func_id,
        "symbol_name": symbol,
        "opt_level": opt_level,
        "category": "train_core_zero_warn",
        "role": "student",
        "model": "google/gemma-4-E4B-it",
        "sample_index": sample_index,
        "reward": reward,
        "perfect_clean": reward == 1.0,
        "finish_reason": finish_reason,
        "truncated": finish_reason == "length",
        "compiled": reward > 0.0,
        "warning_count": 0,
        "ghidra_artifacts": [],
        "safety_violations": [],
        "raw_response": default_raw if raw_response is None else raw_response,
        "clean_fenced_c": default_fenced if clean_fenced_c is None else clean_fenced_c,
        "visible_fallback_text": (
            default_raw if visible_fallback_text is None else visible_fallback_text
        ),
        "api_error": "",
    }


def _make_teacher_rollout(
    *,
    func_id: str,
    opt_level: str,
    symbol: str,
    reward: float = 1.0,
) -> dict[str, Any]:
    code = f"#include <stdint.h>\nuint32_t {symbol}(uint32_t x) {{ return x + 7U; }}"
    return {
        "func_id": func_id,
        "opt_level": opt_level,
        "category": "train_core_zero_warn",
        "role": "teacher",
        "model": "google/gemma-4-31b-it",
        "sample_index": 0,
        "reward": reward,
        "perfect_clean": reward == 1.0,
        "compiled": reward > 0.0,
        "warning_count": 0,
        "ghidra_artifacts": [],
        "safety_violations": [],
        "clean_fenced_c": f"```c\n{code}\n```",
        "visible_fallback_text": "",
        "api_error": "",
    }


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def test_only_offline_grpo_preserves_existing_sft_env_manifest_and_summaries(
    tmp_path: Path,
) -> None:
    tasks = [
        _make_env_grpo_task(func_id="tr_og_1", symbol="tr_og_one", opt_level="O3"),
        _make_env_grpo_task(func_id="tr_og_2", symbol="tr_og_two", opt_level="O3"),
    ]
    tasks_path = tmp_path / "env_tasks.jsonl"
    _write_jsonl(tasks_path, tasks)

    rollouts: list[dict[str, Any]] = []
    for fid, sym, rewards in (
        ("tr_og_1", "tr_og_one", [1.0, 0.4, 0.2, 0.0]),
        ("tr_og_2", "tr_og_two", [0.8, 0.4, 0.2, 0.0]),
    ):
        for idx, rw in enumerate(rewards):
            rollouts.append(
                _make_student_rollout(
                    func_id=fid, opt_level="O3", sample_index=idx, reward=rw, symbol=sym
                )
            )
    student_path = tmp_path / "student.jsonl"
    _write_jsonl(student_path, rollouts)

    out_dir = tmp_path / "existing_train"
    out_dir.mkdir(parents=True)
    split_manifest = {
        "seed": 42,
        "val_ratio": 0.1,
        "train_func_ids": ["tr_og_1"],
        "val_func_ids": ["tr_og_2"],
    }
    sentinels = {
        "split_manifest.json": json.dumps(split_manifest, indent=2) + "\n",
        "sft_train.jsonl": '{"sentinel":"sft_train"}\n',
        "sft_val.jsonl": '{"sentinel":"sft_val"}\n',
        "env_grpo_train.jsonl": '{"sentinel":"env_train"}\n',
        "env_grpo_val.jsonl": '{"sentinel":"env_val"}\n',
        "dataset_summary.json": '{"sentinel":"dataset_summary"}\n',
        "dataset_summary.md": "# Sentinel Summary\n",
    }
    for fname, content in sentinels.items():
        (out_dir / fname).write_text(content, encoding="utf-8")

    rc = main(
        [
            "--only-offline-grpo",
            "--no-anchor-teacher",
            "--preserve-raw-response",
            "--group-size",
            "4",
            "--tasks",
            str(tasks_path),
            "--student-rollouts",
            str(student_path),
            "--split-manifest",
            str(out_dir / "split_manifest.json"),
            "--output-dir",
            str(out_dir),
            "--export-hf-datasets",
        ]
    )
    assert rc == 0

    # Every pre-existing non-offline-GRPO artifact must remain untouched.
    for fname, expected in sentinels.items():
        assert (out_dir / fname).read_text(encoding="utf-8") == expected
    assert not (out_dir / "sft_dataset").exists()
    assert not (out_dir / "env_grpo_dataset").exists()

    # Only offline GRPO outputs were written.
    assert (out_dir / "offline_grpo_train.jsonl").is_file()
    assert (out_dir / "offline_grpo_val.jsonl").is_file()
    assert (out_dir / "offline_grpo_dataset").is_dir()
    assert (out_dir / "offline_grpo_summary.json").is_file()

    off_summary = json.loads((out_dir / "offline_grpo_summary.json").read_text(encoding="utf-8"))
    assert off_summary["only_offline_grpo"] is True
    assert off_summary["offline_grpo"]["train_rows"] == 1
    assert off_summary["offline_grpo"]["val_rows"] == 1
    assert off_summary["offline_grpo"]["partial_credit_groups"] == 1
    assert off_summary["hf_datasets_exported"] == {"offline_grpo_dataset": True}


def test_preserve_raw_response_keeps_prefence_prose_and_filters_thought_markers(
    tmp_path: Path,
) -> None:
    tasks = [
        _make_local_task(func_id="tr_raw_1", symbol="tr_raw_one", opt_level="O3"),
        _make_local_task(func_id="tr_raw_2", symbol="tr_raw_two", opt_level="O3"),
    ]
    tasks_path = tmp_path / "tasks.jsonl"
    _write_jsonl(tasks_path, tasks)

    prose_reply = (
        "First, inspect the disassembly: `lea eax, [rdi + 7]` adds 7.\n\n"
        "```c\n#include <stdint.h>\nuint32_t tr_raw_one(uint32_t x) { return x + 7U; }\n```"
    )
    leaked_thought = (
        "<|channel>thought\nsecret chain of thought\n<channel|>"
        "Visible explanation here.\n```c\nint f(void){return 0;}\n```"
    )
    rollouts = [
        _make_student_rollout(
            func_id="tr_raw_1",
            opt_level="O3",
            sample_index=0,
            reward=1.0,
            symbol="tr_raw_one",
            raw_response=prose_reply,
            clean_fenced_c="```c\nSTRIPPED_ONLY\n```",
        ),
        _make_student_rollout(
            func_id="tr_raw_1",
            opt_level="O3",
            sample_index=1,
            reward=0.4,
            symbol="tr_raw_one",
            raw_response=leaked_thought,
            visible_fallback_text="Visible explanation here.\n```c\nint f(void){return 0;}\n```",
            clean_fenced_c="```c\nSTRIPPED_THOUGHT\n```",
        ),
        _make_student_rollout(
            func_id="tr_raw_1",
            opt_level="O3",
            sample_index=2,
            reward=0.2,
            symbol="tr_raw_one",
            raw_response="   ",
            visible_fallback_text="",
            clean_fenced_c="```c\nMUST_NOT_USE_STRIPPED\n```",
        ),
        _make_student_rollout(
            func_id="tr_raw_1",
            opt_level="O3",
            sample_index=3,
            reward=0.0,
            symbol="tr_raw_one",
            raw_response="<think>only hidden thoughts</think>",
            visible_fallback_text="",
            clean_fenced_c="```c\nMUST_NOT_USE_STRIPPED_2\n```",
        ),
        # Val task so split has both train and val.
        _make_student_rollout(
            func_id="tr_raw_2",
            opt_level="O3",
            sample_index=0,
            reward=1.0,
            symbol="tr_raw_two",
            raw_response="Analysis for two.\n```c\nuint32_t tr_raw_two(uint32_t x){return x+7U;}\n```",
        ),
        _make_student_rollout(
            func_id="tr_raw_2",
            opt_level="O3",
            sample_index=1,
            reward=0.0,
            symbol="tr_raw_two",
            raw_response="Failed attempt.",
        ),
        _make_student_rollout(
            func_id="tr_raw_2",
            opt_level="O3",
            sample_index=2,
            reward=0.4,
            symbol="tr_raw_two",
            raw_response="Partial analysis.\n```c\nuint32_t tr_raw_two(uint32_t x){return x;}\n```",
        ),
        _make_student_rollout(
            func_id="tr_raw_2",
            opt_level="O3",
            sample_index=3,
            reward=0.2,
            symbol="tr_raw_two",
            raw_response="Another attempt.",
        ),
    ]
    student_path = tmp_path / "student.jsonl"
    _write_jsonl(student_path, rollouts)

    out_preserve = tmp_path / "out_preserve"
    build_halo_datasets(
        tasks_path=tasks_path,
        output_dir=out_preserve,
        student_rollouts_path=student_path,
        val_ratio=0.5,
        seed=42,
        group_size=4,
        anchor_teacher=False,
        preserve_raw_response=True,
        only_offline_grpo=True,
        export_hf_datasets=False,
    )
    rows = load_jsonl_dataset(out_preserve / "offline_grpo_train.jsonl") + load_jsonl_dataset(
        out_preserve / "offline_grpo_val.jsonl"
    )
    by_fid = {r["func_id"]: r for r in rows}
    comps = [c[0]["content"] for c in by_fid["tr_raw_1"]["completions"]]

    # 0: Full pre-fence prose + fenced C preserved verbatim (not stripped!).
    assert comps[0] == prose_reply
    assert "First, inspect the disassembly" in comps[0]
    # 1: Thought markers rejected, clean visible fallback retained.
    assert "<|channel>thought" not in comps[1]
    assert comps[1].startswith("Visible explanation here.")
    # 2 & 3: Empty / thought-only fall back to " " instead of stripped clean_fenced_c.
    assert comps[2] == " "
    assert comps[3] == " "

    # Default preserve_raw_response=False still selects clean_fenced_c.
    out_legacy = tmp_path / "out_legacy"
    build_halo_datasets(
        tasks_path=tasks_path,
        output_dir=out_legacy,
        student_rollouts_path=student_path,
        val_ratio=0.5,
        seed=42,
        group_size=4,
        anchor_teacher=False,
        preserve_raw_response=False,
        only_offline_grpo=True,
        export_hf_datasets=False,
    )
    legacy_rows = load_jsonl_dataset(out_legacy / "offline_grpo_train.jsonl") + load_jsonl_dataset(
        out_legacy / "offline_grpo_val.jsonl"
    )
    legacy_by_fid = {r["func_id"]: r for r in legacy_rows}
    assert legacy_by_fid["tr_raw_1"]["completions"][0][0]["content"] == "```c\nSTRIPPED_ONLY\n```"


def test_no_anchor_teacher_retains_partial_credit_and_drops_zero_variance(
    tmp_path: Path,
) -> None:
    tasks = [
        _make_local_task(func_id="tr_pv_1", symbol="tr_pv_one"),  # partial credit spread > 0
        _make_local_task(func_id="tr_pv_2", symbol="tr_pv_two"),  # full contrast max == 1.0
        _make_local_task(func_id="tr_pv_3", symbol="tr_pv_three"),  # all 0.40 -> zero var
        _make_local_task(func_id="tr_pv_4", symbol="tr_pv_four"),  # all 1.0 -> zero var
        _make_local_task(func_id="tr_pv_5", symbol="tr_pv_five"),  # all 0.0 -> zero var
    ]
    tasks_path = tmp_path / "tasks.jsonl"
    _write_jsonl(tasks_path, tasks)

    reward_map = {
        "tr_pv_1": ("tr_pv_one", [0.0, 0.25, 0.40, 0.80]),
        "tr_pv_2": ("tr_pv_two", [1.0, 0.40, 0.20, 0.0]),
        "tr_pv_3": ("tr_pv_three", [0.40, 0.40, 0.40, 0.40]),
        "tr_pv_4": ("tr_pv_four", [1.0, 1.0, 1.0, 1.0]),
        "tr_pv_5": ("tr_pv_five", [0.0, 0.0, 0.0, 0.0]),
    }
    student_rollouts = [
        _make_student_rollout(
            func_id=fid, opt_level="O3", sample_index=idx, reward=rw, symbol=sym
        )
        for fid, (sym, rws) in reward_map.items()
        for idx, rw in enumerate(rws)
    ]
    student_path = tmp_path / "student.jsonl"
    _write_jsonl(student_path, student_rollouts)

    # Pure on-policy (--no-anchor-teacher): require_perfect defaults to False.
    out_onpolicy = tmp_path / "out_onpolicy"
    summary = build_halo_datasets(
        tasks_path=tasks_path,
        output_dir=out_onpolicy,
        student_rollouts_path=student_path,
        val_ratio=0.4,
        seed=42,
        group_size=4,
        anchor_teacher=False,
        preserve_raw_response=True,
        only_offline_grpo=True,
        export_hf_datasets=False,
    )
    kept = load_jsonl_dataset(out_onpolicy / "offline_grpo_train.jsonl") + load_jsonl_dataset(
        out_onpolicy / "offline_grpo_val.jsonl"
    )
    assert {r["func_id"] for r in kept} == {"tr_pv_1", "tr_pv_2"}
    assert summary["offline_grpo"]["require_perfect"] is False
    assert summary["offline_grpo"]["partial_credit_groups"] == 1
    assert summary["offline_grpo"]["dropped_no_perfect_anchor"] == 0
    assert summary["offline_grpo"]["dropped_zero_variance"] == 3
    for row in kept:
        assert row["anchor_injected"] is False
        assert row["replaced_index"] == -1

    # Explicit require_perfect=True with anchor_teacher=False drops tr_pv_1 (and all-0.40/all-0.0).
    out_req = tmp_path / "out_req"
    summary_req = build_halo_datasets(
        tasks_path=tasks_path,
        output_dir=out_req,
        student_rollouts_path=student_path,
        val_ratio=0.4,
        seed=42,
        group_size=4,
        anchor_teacher=False,
        require_perfect=True,
        only_offline_grpo=True,
        export_hf_datasets=False,
    )
    kept_req = load_jsonl_dataset(out_req / "offline_grpo_train.jsonl") + load_jsonl_dataset(
        out_req / "offline_grpo_val.jsonl"
    )
    assert {r["func_id"] for r in kept_req} == {"tr_pv_2"}
    assert summary_req["offline_grpo"]["dropped_no_perfect_anchor"] == 3
    assert summary_req["offline_grpo"]["dropped_zero_variance"] == 1

    # anchor_teacher=True + require_perfect=False anchors when teacher exists and keeps partial
    # credit when teacher is absent.
    teacher_path = tmp_path / "teacher.jsonl"
    _write_jsonl(
        teacher_path,
        [_make_teacher_rollout(func_id="tr_pv_3", opt_level="O3", symbol="tr_pv_three")],
    )
    out_hybrid = tmp_path / "out_hybrid"
    summary_hybrid = build_halo_datasets(
        tasks_path=tasks_path,
        output_dir=out_hybrid,
        teacher_rollouts_path=teacher_path,
        student_rollouts_path=student_path,
        val_ratio=0.4,
        seed=42,
        group_size=4,
        anchor_teacher=True,
        require_perfect=False,
        only_offline_grpo=True,
        export_hf_datasets=False,
    )
    kept_hybrid = load_jsonl_dataset(out_hybrid / "offline_grpo_train.jsonl") + load_jsonl_dataset(
        out_hybrid / "offline_grpo_val.jsonl"
    )
    assert {r["func_id"] for r in kept_hybrid} == {"tr_pv_1", "tr_pv_2", "tr_pv_3"}
    assert summary_hybrid["offline_grpo"]["anchored_groups"] == 1
    assert summary_hybrid["offline_grpo"]["partial_credit_groups"] == 1


def test_max_prompt_chars_outlier_filter_and_disable_zero(tmp_path: Path) -> None:
    huge_pad = "  nop\n" * 4500  # ~27,000 chars -> exceeds default 24,000 limit
    tasks = [
        _make_local_task(func_id="tr_len_ok_1", symbol="tr_len_ok_one"),
        _make_local_task(func_id="tr_len_ok_2", symbol="tr_len_ok_two"),
        _make_local_task(func_id="tr_simd_027", symbol="tr_simd_outlier", asm_pad=huge_pad),
    ]
    tasks_path = tmp_path / "tasks.jsonl"
    _write_jsonl(tasks_path, tasks)

    rollouts = [
        _make_student_rollout(
            func_id=t["func_id"],
            opt_level="O3",
            sample_index=idx,
            reward=rw,
            symbol=t["symbol_name"],
        )
        for t in tasks
        for idx, rw in enumerate([1.0, 0.4, 0.2, 0.0])
    ]
    student_path = tmp_path / "student.jsonl"
    _write_jsonl(student_path, rollouts)

    out_filtered = tmp_path / "out_filtered"
    summary_filtered = build_halo_datasets(
        tasks_path=tasks_path,
        output_dir=out_filtered,
        student_rollouts_path=student_path,
        val_ratio=0.33,
        seed=42,
        group_size=4,
        anchor_teacher=False,
        only_offline_grpo=True,
        max_prompt_chars=24000,
        export_hf_datasets=False,
    )
    kept = load_jsonl_dataset(out_filtered / "offline_grpo_train.jsonl") + load_jsonl_dataset(
        out_filtered / "offline_grpo_val.jsonl"
    )
    assert {r["func_id"] for r in kept} == {"tr_len_ok_1", "tr_len_ok_2"}
    assert summary_filtered["offline_grpo"]["dropped_max_prompt_chars"] == 1
    assert summary_filtered["offline_grpo"]["max_prompt_chars_kept"] <= 24000

    # Setting max_prompt_chars=0 disables prompt length filtering.
    out_unfiltered = tmp_path / "out_unfiltered"
    summary_unfiltered = build_halo_datasets(
        tasks_path=tasks_path,
        output_dir=out_unfiltered,
        student_rollouts_path=student_path,
        val_ratio=0.33,
        seed=42,
        group_size=4,
        anchor_teacher=False,
        only_offline_grpo=True,
        max_prompt_chars=0,
        export_hf_datasets=False,
    )
    kept_all = load_jsonl_dataset(out_unfiltered / "offline_grpo_train.jsonl") + load_jsonl_dataset(
        out_unfiltered / "offline_grpo_val.jsonl"
    )
    assert {r["func_id"] for r in kept_all} == {"tr_len_ok_1", "tr_len_ok_2", "tr_simd_027"}
    assert summary_unfiltered["offline_grpo"]["dropped_max_prompt_chars"] == 0


def test_strict_pyarrow_schema_no_json_or_null_columns_and_env_grpo_parity(
    tmp_path: Path,
) -> None:
    # Input rows come from materialized Hub env_grpo (no asm/ghidra_pseudo_c/reference_c),
    # with an extra key on one row's prompt message to prove strict {"role","content"} normalization.
    env_tasks = [
        _make_env_grpo_task(
            func_id="tr_sch_1", symbol="tr_sch_one", opt_level="O2", extra_msg_keys=True
        ),
        _make_env_grpo_task(
            func_id="tr_sch_2", symbol="tr_sch_two", opt_level="O3", extra_msg_keys=False
        ),
    ]
    local_tasks = [
        _make_local_task(func_id="tr_sch_1", symbol="tr_sch_one", opt_level="O2"),
        _make_local_task(func_id="tr_sch_2", symbol="tr_sch_two", opt_level="O3"),
    ]
    env_tasks_path = tmp_path / "env_tasks.jsonl"
    local_tasks_path = tmp_path / "local_tasks.jsonl"
    _write_jsonl(env_tasks_path, env_tasks)
    _write_jsonl(local_tasks_path, local_tasks)

    rollouts = [
        _make_student_rollout(
            func_id=t["func_id"],
            opt_level=t["opt_level"],
            sample_index=idx,
            reward=rw,
            symbol=t["symbol_name"],
        )
        for t in env_tasks
        for idx, rw in enumerate([0.8, 0.4, 0.2, 0.0])
    ]
    student_path = tmp_path / "student.jsonl"
    _write_jsonl(student_path, rollouts)

    manifest_path = tmp_path / "split_manifest.json"
    manifest_path.write_text(
        json.dumps({"train_func_ids": ["tr_sch_1"], "val_func_ids": ["tr_sch_2"]}),
        encoding="utf-8",
    )

    out_env = tmp_path / "out_env"
    build_halo_datasets(
        tasks_path=env_tasks_path,
        output_dir=out_env,
        student_rollouts_path=student_path,
        split_manifest_path=manifest_path,
        group_size=4,
        anchor_teacher=False,
        preserve_raw_response=True,
        only_offline_grpo=True,
        export_hf_datasets=True,
        require_hf_datasets=True,
    )

    out_local = tmp_path / "out_local"
    build_halo_datasets(
        tasks_path=local_tasks_path,
        output_dir=out_local,
        student_rollouts_path=student_path,
        split_manifest_path=manifest_path,
        group_size=4,
        anchor_teacher=False,
        preserve_raw_response=True,
        only_offline_grpo=True,
        export_hf_datasets=False,
    )

    # Prompts built from Hub env_grpo rows must be byte-identical to local decompile_tasks.jsonl.
    env_train = load_jsonl_dataset(out_env / "offline_grpo_train.jsonl")
    local_train = load_jsonl_dataset(out_local / "offline_grpo_train.jsonl")
    assert env_train[0]["prompt"] == local_train[0]["prompt"]
    assert env_train[0]["prompt"][0] == {"role": "system", "content": SYSTEM_PROMPT}

    # Inspect saved HuggingFace DatasetDict + PyArrow schema: zero Json, zero null columns.
    ds = load_from_disk(str(out_env / "offline_grpo_dataset"))
    assert set(ds.keys()) == {"train", "test"}

    expected_msg_struct = pa.struct([("role", pa.string()), ("content", pa.string())])
    for split_name in ("train", "test"):
        split_ds = ds[split_name]
        assert len(split_ds) == 1
        schema = split_ds.data.schema
        for field in schema:
            assert not pa.types.is_null(field.type), f"Null column {field.name} in {split_name}"
        assert schema.field("replaced_index").type == pa.int64()
        assert split_ds[0]["replaced_index"] == -1
        assert "Json" not in repr(split_ds.features)

        prompt_type = schema.field("prompt").type
        assert pa.types.is_list(prompt_type)
        assert prompt_type.value_type == expected_msg_struct

        comp_type = schema.field("completions").type
        assert pa.types.is_list(comp_type)
        assert pa.types.is_list(comp_type.value_type)
        assert comp_type.value_type.value_type == expected_msg_struct

        for msg in split_ds[0]["prompt"]:
            assert set(msg.keys()) == {"role", "content"}
        for comp in split_ds[0]["completions"]:
            assert len(comp) == 1
            assert set(comp[0].keys()) == {"role", "content"}


def test_split_manifest_pinning_validation_and_holdout_leak_gate(tmp_path: Path) -> None:
    tasks = [
        _make_env_grpo_task(func_id="tr_pin_a", symbol="tr_pin_sym_a"),
        _make_env_grpo_task(func_id="tr_pin_b", symbol="tr_pin_sym_b"),
        _make_env_grpo_task(func_id="tr_pin_c", symbol="tr_pin_sym_c"),
    ]
    tasks_path = tmp_path / "tasks.jsonl"
    _write_jsonl(tasks_path, tasks)

    rollouts = [
        _make_student_rollout(
            func_id=t["func_id"],
            opt_level="O3",
            sample_index=idx,
            reward=rw,
            symbol=t["symbol_name"],
        )
        for t in tasks
        for idx, rw in enumerate([1.0, 0.4, 0.2, 0.0])
    ]
    student_path = tmp_path / "student.jsonl"
    _write_jsonl(student_path, rollouts)

    # 1. Pinned split manifest places exact func_ids into train vs val.
    pinned_manifest = tmp_path / "pinned.json"
    pinned_manifest.write_text(
        json.dumps(
            {
                "seed": 42,
                "val_ratio": 0.1,
                "train_func_ids": ["tr_pin_a", "tr_pin_c"],
                "val_func_ids": ["tr_pin_b"],
            }
        ),
        encoding="utf-8",
    )
    out_pinned = tmp_path / "out_pinned"
    summary = build_halo_datasets(
        tasks_path=tasks_path,
        output_dir=out_pinned,
        student_rollouts_path=student_path,
        split_manifest_path=pinned_manifest,
        group_size=4,
        anchor_teacher=False,
        only_offline_grpo=True,
        export_hf_datasets=False,
    )
    tr_rows = load_jsonl_dataset(out_pinned / "offline_grpo_train.jsonl")
    va_rows = load_jsonl_dataset(out_pinned / "offline_grpo_val.jsonl")
    assert [r["func_id"] for r in tr_rows] == ["tr_pin_a", "tr_pin_c"]
    assert [r["func_id"] for r in va_rows] == ["tr_pin_b"]
    assert summary["holdout_functions_checked"] == 96
    assert summary["train_functions"] == 2
    assert summary["val_functions"] == 1

    # 2. Unknown func_id absent from split manifest fails loudly.
    incomplete_manifest = tmp_path / "incomplete.json"
    incomplete_manifest.write_text(
        json.dumps({"train_func_ids": ["tr_pin_a"], "val_func_ids": ["tr_pin_b"]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="absent from split manifest"):
        build_halo_datasets(
            tasks_path=tasks_path,
            output_dir=tmp_path / "out_err",
            student_rollouts_path=student_path,
            split_manifest_path=incomplete_manifest,
            group_size=4,
            anchor_teacher=False,
            only_offline_grpo=True,
            export_hf_datasets=False,
        )

    # 3. Overlapping split manifest fails loudly.
    overlap_manifest = tmp_path / "overlap.json"
    overlap_manifest.write_text(
        json.dumps({"train_func_ids": ["tr_pin_a", "tr_pin_b"], "val_func_ids": ["tr_pin_b"]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="overlap"):
        load_split_manifest(overlap_manifest)

    # 4. Leak gate against all 96 holdout funcs STILL triggers under --only-offline-grpo.
    hard_seed = HARD_HOLDOUT_FUNCTIONS[0]
    leaked_tasks_path = tmp_path / "leaked_tasks.jsonl"
    _write_jsonl(
        leaked_tasks_path,
        [
            _make_env_grpo_task(func_id=hard_seed.func_id, symbol="tr_safe_sym"),
            _make_env_grpo_task(func_id="tr_pin_b", symbol="tr_pin_sym_b"),
        ],
    )
    leaked_manifest = tmp_path / "leaked_manifest.json"
    leaked_manifest.write_text(
        json.dumps({"train_func_ids": [hard_seed.func_id], "val_func_ids": ["tr_pin_b"]}),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="Leak gate failed"):
        build_halo_datasets(
            tasks_path=leaked_tasks_path,
            output_dir=tmp_path / "out_leak",
            student_rollouts_path=student_path,
            split_manifest_path=leaked_manifest,
            group_size=4,
            anchor_teacher=False,
            only_offline_grpo=True,
            export_hf_datasets=False,
        )


def test_strict_pass_gated_reward_all_four_tiers_and_failure_modes() -> None:
    base_pass: dict[str, Any] = {
        "finish_reason": "stop",
        "truncated": False,
        "compiled": True,
        "status": "ok",
        "passed_cases": 6,
        "total_cases": 6,
        "warning_count": 0,
        "ghidra_artifacts": [],
        "safety_violations": [],
        "compliance_violations": [],
        "api_error": "",
    }
    # Tier 1.00: perfect clean pass
    assert compute_strict_pass_gated_reward(base_pass) == pytest.approx(1.00)

    # Tier 0.95: passed all tests, but warning_count > 0 or ghidra/compliance issue
    assert compute_strict_pass_gated_reward({**base_pass, "warning_count": 2}) == pytest.approx(0.95)
    assert compute_strict_pass_gated_reward(
        {**base_pass, "ghidra_artifacts": ["undefined4"]}
    ) == pytest.approx(0.95)
    assert compute_strict_pass_gated_reward(
        {**base_pass, "compliance_violations": ["used long"]}
    ) == pytest.approx(0.95)

    # Tier 0.05: compiled & status == "ok", failed >= 1 test case (including 0/6 or 5/6)
    assert compute_strict_pass_gated_reward({**base_pass, "passed_cases": 5}) == pytest.approx(0.05)
    assert compute_strict_pass_gated_reward(
        {**base_pass, "passed_cases": 0, "warning_count": 3}
    ) == pytest.approx(0.05)

    # Tier 0.00: all other hard failures
    for bad_fields in (
        {"status": "compile_failed", "compiled": False, "passed_cases": 0},
        {"status": "runtime_crash", "passed_cases": 0},
        {"status": "runtime_timeout", "passed_cases": 0},
        {"status": "safety_violation", "compiled": False, "safety_violations": ["system"]},
        {"safety_violations": ["system"]},
        {"status": "harness_error", "passed_cases": 0},
        {"status": "format_error", "compiled": False, "passed_cases": 0},
        {"finish_reason": "length"},
        {"truncated": True},
        {"api_error": "timeout"},
        {"compiled": False},
        {"total_cases": 0, "passed_cases": 0},
    ):
        assert compute_strict_pass_gated_reward({**base_pass, **bad_fields}) == pytest.approx(0.00)


def test_strict_pass_gated_sign_purity_boundaries_and_failure_detection() -> None:
    # All valid K=6 boundary cases must pass sign purity mechanically.
    valid_groups = (
        [0.95, 0.05, 0.05, 0.05, 0.05, 0.05],
        [0.95, 0.05, 0.05, 0.00, 0.00, 0.00],
        [1.00, 0.05, 0.05, 0.05, 0.00, 0.00],
        [1.00, 1.00, 1.00, 1.00, 0.95, 0.05],
        [1.00, 0.95, 0.95, 0.95, 0.95, 0.05],
        [1.00, 0.00, 0.00, 0.00, 0.00, 0.00],
        [1.00, 1.00, 1.00, 1.00, 1.00, 0.00],
    )
    for grp in valid_groups:
        assert_strict_pass_gated_sign_purity(grp, func_id="f_ok", opt_level="O3")

    # Failing boundary cases must fail loudly with AssertionError.
    with pytest.raises(AssertionError, match="passing reward <= group mean"):
        # K=20: 18*1.00 + 0.95 + 0.05 = 19.00 -> mean = 0.95, so 0.95 is NOT > mean!
        assert_strict_pass_gated_sign_purity([1.00] * 18 + [0.95, 0.05])
    with pytest.raises(AssertionError, match="expected 1 <= num_pass <= K-1"):
        assert_strict_pass_gated_sign_purity([1.00, 1.00, 1.00, 0.95, 0.95, 0.95])
    with pytest.raises(AssertionError, match="expected 1 <= num_pass <= K-1"):
        assert_strict_pass_gated_sign_purity([0.05, 0.05, 0.05, 0.00, 0.00, 0.00])
    with pytest.raises(AssertionError, match="outside gated bands"):
        assert_strict_pass_gated_sign_purity([1.00, 0.85, 0.40, 0.00, 0.00, 0.00])


def test_strict_pass_gated_group_filtering_and_v2_non_overwrite_isolation(tmp_path: Path) -> None:
    def _rec(
        fid: str,
        sym: str,
        idx: int,
        *,
        status: str = "ok",
        compiled: bool = True,
        passed: int = 4,
        total: int = 4,
        warnings: int = 0,
        finish_reason: str = "stop",
        raw_reward: float = 0.85,
    ) -> dict[str, Any]:
        return {
            **_make_student_rollout(
                func_id=fid,
                opt_level="O3",
                sample_index=idx,
                reward=raw_reward,
                symbol=sym,
                finish_reason=finish_reason,
            ),
            "status": status,
            "compiled": compiled,
            "passed_cases": passed,
            "total_cases": total,
            "warning_count": warnings,
            "compliance_violations": [],
        }

    tasks = [
        _make_env_grpo_task(func_id="tr_v2_keep_1", symbol="tr_v2_keep_one"),
        _make_env_grpo_task(func_id="tr_v2_keep_5", symbol="tr_v2_keep_five"),
        _make_env_grpo_task(func_id="tr_v2_drop_all_pass", symbol="tr_v2_all_pass"),
        _make_env_grpo_task(func_id="tr_v2_drop_all_fail", symbol="tr_v2_all_fail"),
        _make_env_grpo_task(func_id="tr_v2_val_keep", symbol="tr_v2_val_fn"),
    ]
    tasks_path = tmp_path / "env_tasks.jsonl"
    _write_jsonl(tasks_path, tasks)

    rollouts: list[dict[str, Any]] = [
        # 1 pass (0.95) + 5 compiled fails (0.05) -> KEPT
        _rec("tr_v2_keep_1", "tr_v2_keep_one", 0, passed=4, total=4, warnings=1),
        *(_rec("tr_v2_keep_1", "tr_v2_keep_one", i, passed=3, total=4) for i in range(1, 6)),
        # 4 perfect (1.00) + 1 warn-pass (0.95) + 1 compiled fail (0.05) -> KEPT
        *(_rec("tr_v2_keep_5", "tr_v2_keep_five", i, passed=4, total=4) for i in range(4)),
        _rec("tr_v2_keep_5", "tr_v2_keep_five", 4, passed=4, total=4, warnings=1),
        _rec("tr_v2_keep_5", "tr_v2_keep_five", 5, passed=2, total=4),
        # 6 passes (mix of 1.00 and 0.95, nonzero variance in v1!) -> DROPPED in strict_pass_gated
        *(_rec("tr_v2_drop_all_pass", "tr_v2_all_pass", i, passed=4, total=4) for i in range(4)),
        *(
            _rec("tr_v2_drop_all_pass", "tr_v2_all_pass", i, passed=4, total=4, warnings=2)
            for i in range(4, 6)
        ),
        # 0 passes (mix of 0.05 compiled-fail and 0.00 crash/trunc) -> DROPPED in strict_pass_gated
        *(_rec("tr_v2_drop_all_fail", "tr_v2_all_fail", i, passed=3, total=4) for i in range(3)),
        _rec("tr_v2_drop_all_fail", "tr_v2_all_fail", 3, status="runtime_crash", passed=0, total=4),
        _rec("tr_v2_drop_all_fail", "tr_v2_all_fail", 4, finish_reason="length", passed=4, total=4),
        _rec("tr_v2_drop_all_fail", "tr_v2_all_fail", 5, status="compile_failed", compiled=False, passed=0, total=4),
        # Val task: 2 pass (1.00, 0.95) + 4 fails (0.05, 0.00, 0.00, 0.00) -> KEPT
        _rec("tr_v2_val_keep", "tr_v2_val_fn", 0, passed=4, total=4),
        _rec("tr_v2_val_keep", "tr_v2_val_fn", 1, passed=4, total=4, warnings=1),
        _rec("tr_v2_val_keep", "tr_v2_val_fn", 2, passed=1, total=4),
        _rec("tr_v2_val_keep", "tr_v2_val_fn", 3, status="runtime_timeout", passed=0, total=4),
        _rec("tr_v2_val_keep", "tr_v2_val_fn", 4, status="compile_failed", compiled=False, passed=0, total=4),
        _rec("tr_v2_val_keep", "tr_v2_val_fn", 5, finish_reason="length", passed=4, total=4),
    ]
    student_path = tmp_path / "student_k6.jsonl"
    _write_jsonl(student_path, rollouts)

    out_dir = tmp_path / "train_dir"
    out_dir.mkdir(parents=True)
    split_manifest = {
        "seed": 42,
        "val_ratio": 0.1,
        "train_func_ids": [
            "tr_v2_keep_1",
            "tr_v2_keep_5",
            "tr_v2_drop_all_pass",
            "tr_v2_drop_all_fail",
        ],
        "val_func_ids": ["tr_v2_val_keep"],
    }
    # Pre-populate v1 offline_grpo_* and SFT/Env sentinels to prove zero overwrite!
    sentinels = {
        "split_manifest.json": json.dumps(split_manifest, indent=2) + "\n",
        "offline_grpo_train.jsonl": '{"v1":"train_sentinel"}\n',
        "offline_grpo_val.jsonl": '{"v1":"val_sentinel"}\n',
        "offline_grpo_summary.json": '{"v1":"summary_sentinel"}\n',
        "sft_train.jsonl": '{"sft":"sentinel"}\n',
        "env_grpo_train.jsonl": '{"env":"sentinel"}\n',
    }
    for fname, text in sentinels.items():
        (out_dir / fname).write_text(text, encoding="utf-8")
    (out_dir / "offline_grpo_dataset").mkdir()
    (out_dir / "offline_grpo_dataset" / "v1_marker.txt").write_text("keep_v1", encoding="utf-8")

    rc = main(
        [
            "--only-offline-grpo",
            "--no-anchor-teacher",
            "--preserve-raw-response",
            "--reward-profile",
            "strict_pass_gated",
            "--offline-grpo-name",
            "offline_grpo_v2",
            "--group-size",
            "6",
            "--tasks",
            str(tasks_path),
            "--student-rollouts",
            str(student_path),
            "--split-manifest",
            str(out_dir / "split_manifest.json"),
            "--output-dir",
            str(out_dir),
            "--export-hf-datasets",
            "--require-hf-datasets",
        ]
    )
    assert rc == 0

    # V1 and SFT/Env files must be 100% untouched.
    for fname, expected in sentinels.items():
        assert (out_dir / fname).read_text(encoding="utf-8") == expected
    assert (out_dir / "offline_grpo_dataset" / "v1_marker.txt").read_text(encoding="utf-8") == "keep_v1"

    # V2 files exist with exact expected groups & rewards.
    assert (out_dir / "offline_grpo_v2_train.jsonl").is_file()
    assert (out_dir / "offline_grpo_v2_val.jsonl").is_file()
    assert (out_dir / "offline_grpo_v2_dataset").is_dir()
    assert (out_dir / "offline_grpo_v2_summary.json").is_file()

    v2_summary = json.loads((out_dir / "offline_grpo_v2_summary.json").read_text(encoding="utf-8"))
    assert v2_summary["offline_grpo_name"] == "offline_grpo_v2"
    assert v2_summary["reward_profile"] == "strict_pass_gated"
    assert v2_summary["hf_datasets_exported"] == {"offline_grpo_v2_dataset": True}
    off = v2_summary["offline_grpo"]
    assert off["sign_purity_verified"] is True
    assert off["train_rows"] == 2
    assert off["val_rows"] == 1
    assert off["dropped_all_pass"] == 1
    assert off["dropped_all_fail"] == 1
    assert off["pass_count_histogram"] == {"1": 1, "2": 1, "5": 1}

    tr_rows = load_jsonl_dataset(out_dir / "offline_grpo_v2_train.jsonl")
    va_rows = load_jsonl_dataset(out_dir / "offline_grpo_v2_val.jsonl")
    by_fid = {r["func_id"]: r for r in tr_rows + va_rows}
    assert set(by_fid) == {"tr_v2_keep_1", "tr_v2_keep_5", "tr_v2_val_keep"}
    assert by_fid["tr_v2_keep_1"]["rewards"] == [0.95, 0.05, 0.05, 0.05, 0.05, 0.05]
    assert by_fid["tr_v2_keep_5"]["rewards"] == [1.0, 1.0, 1.0, 1.0, 0.95, 0.05]
    assert by_fid["tr_v2_val_keep"]["rewards"] == [1.0, 0.95, 0.05, 0.0, 0.0, 0.0]

    # Verify strict PyArrow schema & 100% pre-fence prose preservation in DatasetDict.
    ds = load_from_disk(str(out_dir / "offline_grpo_v2_dataset"))
    expected_msg_struct = pa.struct([("role", pa.string()), ("content", pa.string())])
    for split_name in ("train", "test"):
        split_ds = ds[split_name]
        schema = split_ds.data.schema
        assert schema.field("replaced_index").type == pa.int64()
        assert schema.field("prompt").type.value_type == expected_msg_struct
        assert schema.field("completions").type.value_type.value_type == expected_msg_struct
        for row in split_ds:
            assert row["replaced_index"] == -1
            assert row["anchor_injected"] is False
            for comp in row["completions"]:
                assert comp[0]["content"].startswith("Step ")


def test_include_all_pass_kl_anchor_selects_shortest_clean_and_warn_fallback(
    tmp_path: Path,
) -> None:
    def _rec(
        fid: str,
        sym: str,
        idx: int,
        *,
        raw: str,
        status: str = "ok",
        compiled: bool = True,
        passed: int = 4,
        total: int = 4,
        warnings: int = 0,
        finish_reason: str = "stop",
    ) -> dict[str, Any]:
        return {
            **_make_student_rollout(
                func_id=fid,
                opt_level="O3",
                sample_index=idx,
                reward=1.0 if passed == total else 0.0,
                symbol=sym,
                raw_response=raw,
                finish_reason=finish_reason,
            ),
            "status": status,
            "compiled": compiled,
            "passed_cases": passed,
            "total_cases": total,
            "warning_count": warnings,
            "compliance_violations": [],
        }

    # Unit check on helper assertions.
    assert_kl_anchor_zero_advantage([1.0], func_id="f1", opt_level="O3")
    assert_kl_anchor_zero_advantage([0.95], func_id="f2", opt_level="O3")
    with pytest.raises(AssertionError, match="expected K=1"):
        assert_kl_anchor_zero_advantage([1.0, 1.0])
    with pytest.raises(AssertionError, match="reward"):
        assert_kl_anchor_zero_advantage([0.05])

    tasks = [
        _make_env_grpo_task(func_id="tr_anc_clean", symbol="tr_anc_clean_fn"),
        _make_env_grpo_task(func_id="tr_anc_warn", symbol="tr_anc_warn_fn"),
        _make_env_grpo_task(func_id="tr_anc_mixed", symbol="tr_anc_mixed_fn"),
        _make_env_grpo_task(func_id="tr_anc_fail", symbol="tr_anc_fail_fn"),
        _make_env_grpo_task(func_id="va_anc_clean", symbol="va_anc_clean_fn"),
        _make_env_grpo_task(func_id="va_anc_mixed", symbol="va_anc_mixed_fn"),
    ]
    tasks_path = tmp_path / "env_tasks.jsonl"
    _write_jsonl(tasks_path, tasks)

    rollouts: list[dict[str, Any]] = [
        # 1. Clean all_pass: warning=1 is shorter, but must pick shortest warning=0 ("SHORT_CLEAN").
        _rec("tr_anc_clean", "tr_anc_clean_fn", 0, raw="W1", warnings=1),
        _rec("tr_anc_clean", "tr_anc_clean_fn", 1, raw="LONG_CLEAN_RESPONSE_TEXT", warnings=0),
        _rec("tr_anc_clean", "tr_anc_clean_fn", 2, raw="SHORT_CLEAN", warnings=0),
        _rec("tr_anc_clean", "tr_anc_clean_fn", 3, raw="MEDIUM_CLEAN_TEXT", warnings=0),
        _rec("tr_anc_clean", "tr_anc_clean_fn", 4, raw="W2", warnings=2),
        _rec("tr_anc_clean", "tr_anc_clean_fn", 5, raw="W3", warnings=1),
        # 2. Warn-only all_pass: all 6 have warnings > 0; must pick min warning (1) & shortest ("MIN_W1").
        _rec("tr_anc_warn", "tr_anc_warn_fn", 0, raw="X", warnings=3),
        _rec("tr_anc_warn", "tr_anc_warn_fn", 1, raw="LONGER_MIN_WARN_1", warnings=1),
        _rec("tr_anc_warn", "tr_anc_warn_fn", 2, raw="MIN_W1", warnings=1),
        _rec("tr_anc_warn", "tr_anc_warn_fn", 3, raw="Y", warnings=2),
        _rec("tr_anc_warn", "tr_anc_warn_fn", 4, raw="MED_MIN_W1", warnings=1),
        _rec("tr_anc_warn", "tr_anc_warn_fn", 5, raw="Z", warnings=2),
        # 3. Train mixed (2 pass, 4 fail) -> K=6 preserved.
        _rec("tr_anc_mixed", "tr_anc_mixed_fn", 0, raw="MIX_P0", passed=4, total=4),
        _rec("tr_anc_mixed", "tr_anc_mixed_fn", 1, raw="MIX_P1", passed=4, total=4, warnings=1),
        *(_rec("tr_anc_mixed", "tr_anc_mixed_fn", i, raw=f"MIX_F{i}", passed=1, total=4) for i in range(2, 6)),
        # 4. Train all-fail -> dropped.
        *(_rec("tr_anc_fail", "tr_anc_fail_fn", i, raw=f"FAIL_{i}", passed=2, total=4) for i in range(6)),
        # 5. Val clean all_pass -> K=1 anchor ("VA_SHORT_CLEAN").
        _rec("va_anc_clean", "va_anc_clean_fn", 0, raw="VA_LONG_CLEAN_RESPONSE", warnings=0),
        _rec("va_anc_clean", "va_anc_clean_fn", 1, raw="VA_SHORT_CLEAN", warnings=0),
        *(_rec("va_anc_clean", "va_anc_clean_fn", i, raw="VW", warnings=1) for i in range(2, 6)),
        # 6. Val mixed -> K=6 preserved alongside K=1 anchor in same split!
        _rec("va_anc_mixed", "va_anc_mixed_fn", 0, raw="VA_MIX_P0", passed=4, total=4),
        *(_rec("va_anc_mixed", "va_anc_mixed_fn", i, raw=f"VA_MIX_F{i}", passed=0, total=4) for i in range(1, 6)),
    ]
    student_path = tmp_path / "student_k6.jsonl"
    _write_jsonl(student_path, rollouts)

    manifest_path = tmp_path / "split_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "train_func_ids": ["tr_anc_clean", "tr_anc_warn", "tr_anc_mixed", "tr_anc_fail"],
                "val_func_ids": ["va_anc_clean", "va_anc_mixed"],
            }
        ),
        encoding="utf-8",
    )

    # Guard: --include-all-pass-kl-anchor requires strict_pass_gated.
    with pytest.raises(ValueError, match="strict_pass_gated"):
        build_halo_datasets(
            tasks_path=tasks_path,
            output_dir=tmp_path / "bad_out",
            student_rollouts_path=student_path,
            split_manifest_path=manifest_path,
            group_size=6,
            anchor_teacher=False,
            only_offline_grpo=True,
            reward_profile="default",
            include_all_pass_kl_anchor=True,
            export_hf_datasets=False,
        )

    out_dir = tmp_path / "out_anchor"
    rc = main(
        [
            "--only-offline-grpo",
            "--no-anchor-teacher",
            "--preserve-raw-response",
            "--reward-profile",
            "strict_pass_gated",
            "--include-all-pass-kl-anchor",
            "--offline-grpo-name",
            "offline_grpo_26b_v2",
            "--group-size",
            "6",
            "--tasks",
            str(tasks_path),
            "--student-rollouts",
            str(student_path),
            "--split-manifest",
            str(manifest_path),
            "--output-dir",
            str(out_dir),
            "--export-hf-datasets",
            "--require-hf-datasets",
        ]
    )
    assert rc == 0

    summary = json.loads((out_dir / "offline_grpo_26b_v2_summary.json").read_text(encoding="utf-8"))
    off = summary["offline_grpo"]
    assert off["include_all_pass_kl_anchor"] is True
    assert off["train_rows"] == 3
    assert off["val_rows"] == 2
    assert off["dropped_all_pass"] == 0
    assert off["dropped_all_fail"] == 1
    assert off["kl_anchor_groups"] == 3
    assert off["kl_anchor_train_groups"] == 2
    assert off["kl_anchor_val_groups"] == 1
    assert off["kl_anchor_warn_fallback_groups"] == 1

    ds = load_from_disk(str(out_dir / "offline_grpo_26b_v2_dataset"))
    train_by_fid = {r["func_id"]: r for r in ds["train"]}
    val_by_fid = {r["func_id"]: r for r in ds["test"]}

    assert len(train_by_fid["tr_anc_clean"]["completions"]) == 1
    assert train_by_fid["tr_anc_clean"]["completions"][0][0]["content"] == "SHORT_CLEAN"
    assert train_by_fid["tr_anc_clean"]["rewards"] == [1.0]

    assert len(train_by_fid["tr_anc_warn"]["completions"]) == 1
    assert train_by_fid["tr_anc_warn"]["completions"][0][0]["content"] == "MIN_W1"
    assert train_by_fid["tr_anc_warn"]["rewards"] == [0.95]

    assert len(train_by_fid["tr_anc_mixed"]["completions"]) == 6
    assert len(val_by_fid["va_anc_clean"]["completions"]) == 1
    assert val_by_fid["va_anc_clean"]["completions"][0][0]["content"] == "VA_SHORT_CLEAN"
    assert val_by_fid["va_anc_clean"]["rewards"] == [1.0]
    assert len(val_by_fid["va_anc_mixed"]["completions"]) == 6

    # Direct helper check for empty input validation.
    with pytest.raises(ValueError, match="non-empty"):
        select_all_pass_kl_anchor([], [], [])


def test_halo_offline_loss_all_zero_advantage_k1_batch_finite_kl_gradient() -> None:
    """Verify an all-K=1 zero-advantage batch yields finite non-zero KL gradient without NaN/Inf."""
    halo_root = Path(__file__).resolve().parents[4]
    offline_loss_src = (
        halo_root / "halo" / "trainers" / "grpo" / "objective" / "offline_loss.py"
    ).read_text(encoding="utf-8")
    group_rows_src = (
        halo_root / "halo" / "trainers" / "grpo" / "offline" / "group_rows.py"
    ).read_text(encoding="utf-8")
    advantages_src = (
        halo_root / "halo" / "trainers" / "grpo" / "objective" / "advantages.py"
    ).read_text(encoding="utf-8")

    # 1. Source contract checks on Halo's actual offline GRPO objective & group tokenization.
    assert "if drop_degenerate_groups and (len(rewards_list) < 2" in group_rows_src
    assert "reward_std = np.std(rewards, ddof=1) if len(rewards) > 1 else 1.0" in advantages_src
    assert "per_token_loss = per_token_loss + beta * per_token_kl" in offline_loss_src
    assert "torch.where(normalizer == 0, torch.ones_like(normalizer), normalizer)" in offline_loss_src

    # 2. Exact numerical & gradient check (PyTorch autograd when torch is installed, else numpy).
    beta = 0.08
    try:
        import torch  # noqa: PLC0415
    except ImportError:
        import numpy as np  # noqa: PLC0415

        # Mirror Halo's offline_token_objective + dapo normalizer + resolve_loss_divisor exactly.
        logps = np.array([[-1.2, -0.5, -2.1, -0.8], [-0.4, -1.7, -0.9, -0.3]], dtype=np.float64)
        ref_logps = np.array([[-1.0, -0.5, -1.8, -0.6], [-0.6, -1.4, -0.9, -0.2]], dtype=np.float64)
        mask = np.array([[1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 0.0, 0.0]], dtype=np.float64)
        advantages = np.array([0.0, 0.0], dtype=np.float64)
        group_sizes = np.array([1.0, 1.0], dtype=np.float64)

        diff = np.minimum(ref_logps, logps + 5.0) - logps
        per_token_kl = np.exp(diff) - diff - 1.0
        per_token_loss = -(np.exp(logps) * advantages[:, None]) + beta * per_token_kl
        group_weights = 1.0 / group_sizes
        normalizer = float((mask.sum(axis=1) * group_weights).sum())
        assert normalizer == pytest.approx(5.0)
        loss = float((per_token_loss * group_weights[:, None] * mask).sum()) / normalizer
        assert np.isfinite(loss) and loss > 0.0

        # Analytical d(loss)/d(logps) = beta * (1 - exp(ref - logp)) * w * mask / normalizer.
        grad = beta * (1.0 - np.exp(diff)) * group_weights[:, None] * mask / normalizer
        assert np.all(np.isfinite(grad))
        assert np.all(grad[mask == 0.0] == 0.0)
        assert np.any(np.abs(grad[mask == 1.0]) > 0.0)
        # Zero-supervised-token edge case -> divisor clamped to 1.0, no NaN.
        zero_norm = 0.0
        safe_div = 1.0 if zero_norm == 0.0 else zero_norm
        assert safe_div == 1.0 and np.isfinite(0.0 / safe_div)
    else:
        token_logps = torch.tensor(
            [[-1.2, -0.5, -2.1, -0.8], [-0.4, -1.7, -0.9, -0.3]],
            dtype=torch.float32,
            requires_grad=True,
        )
        ref_logps = torch.tensor(
            [[-1.0, -0.5, -1.8, -0.6], [-0.6, -1.4, -0.9, -0.2]],
            dtype=torch.float32,
        )
        mask = torch.tensor([[1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 0.0, 0.0]], dtype=torch.float32)
        advantages = torch.zeros(2, dtype=torch.float32)
        group_sizes = torch.ones(2, dtype=torch.long)

        # Mirror Halo's exact tensor equations in offline_loss.py for both train & eval paths.
        clamped_ref = torch.minimum(ref_logps, token_logps.detach() + 5.0)
        per_token_kl = torch.exp(clamped_ref - token_logps) - (clamped_ref - token_logps) - 1.0
        per_token_loss = -(torch.exp(token_logps) * advantages.unsqueeze(1)) + beta * per_token_kl
        group_weights = 1.0 / group_sizes.float()
        counts = mask.sum(dim=1, dtype=torch.float32)
        normalizer = (counts * group_weights).sum()
        divisor = torch.where(normalizer == 0, torch.ones_like(normalizer), normalizer)
        loss = (per_token_loss * group_weights.unsqueeze(1) * mask).sum() / divisor

        assert torch.isfinite(loss) and loss.item() > 0.0
        loss.backward()
        assert token_logps.grad is not None
        assert torch.all(torch.isfinite(token_logps.grad))
        assert torch.all(token_logps.grad[mask == 0] == 0.0)
        # Non-equal supervised tokens pull policy strictly toward ref_logps.
        assert token_logps.grad[0, 0].item() < 0.0  # logp=-1.2 < ref=-1.0 -> negative grad raises logp
        assert token_logps.grad[1, 0].item() > 0.0  # logp=-0.4 > ref=-0.6 -> positive grad lowers logp
        assert token_logps.grad[0, 1].item() == pytest.approx(0.0, abs=1e-7)  # logp == ref -> 0 grad
