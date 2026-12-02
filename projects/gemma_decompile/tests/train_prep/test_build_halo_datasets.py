"""End-to-end tests for Halo SFT, Offline GRPO, and Env GRPO dataset builders."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from scripts.eval_baseline.evaluate import load_jsonl_dataset
from scripts.train_prep.build_halo_datasets import build_halo_datasets


def _make_seed_task(
    *,
    func_id: str,
    symbol: str,
    category: str,
    opt_level: str,
    ref_c: str,
    const_offset: int,
) -> dict[str, Any]:
    harness = f"""\
#include <stdint.h>
#include "halo_harness.h"

extern uint32_t {symbol}(uint32_t x);

int main(int argc, char **argv) {{
    HALO_TEST_INIT(argc, argv);
    HALO_CHECK({symbol}(0U) == {const_offset}U);
    HALO_CHECK({symbol}(5U) == {5 + const_offset}U);
    HALO_CHECK({symbol}(10U) == {10 + const_offset}U);
    HALO_TEST_FINISH();
}}
"""
    return {
        "func_id": func_id,
        "symbol_name": symbol,
        "category": category,
        "opt_level": opt_level,
        "shared_header": "",
        "asm": f"{symbol}:\n  lea eax, [rdi + {const_offset}]\n  ret\n",
        "ghidra_pseudo_c": (
            f"undefined4 {symbol}(uint param_1) {{ return param_1 + {const_offset}; }}"
        ),
        "reference_c": ref_c,
        "test_harness": harness,
        "expected_tests": 3,
        "teacher_model": "google/gemma-4-31b-it",
    }


def _student_rollout(
    task: dict[str, Any],
    *,
    sample_index: int,
    reward: float,
    code_hint: str,
) -> dict[str, Any]:
    fenced = f"```c\n// sample {sample_index}\n{code_hint}\n```" if reward > 0 else ""
    return {
        "func_id": task["func_id"],
        "opt_level": task["opt_level"],
        "category": task["category"],
        "role": "student",
        "model": "google/gemma-4-E4B-it",
        "sample_index": sample_index,
        "reward": reward,
        "perfect_clean": reward == 1.0,
        "compiled": reward > 0.0,
        "warning_count": 0,
        "ghidra_artifacts": [],
        "safety_violations": [],
        "clean_fenced_c": fenced,
        "visible_fallback_text": "bad format output" if reward == 0.0 else "",
        "api_error": "",
    }


def _teacher_rollout(
    task: dict[str, Any],
    *,
    reward: float,
    clean_c: str,
) -> dict[str, Any]:
    return {
        "func_id": task["func_id"],
        "opt_level": task["opt_level"],
        "category": task["category"],
        "role": "teacher",
        "model": "google/gemma-4-31b-it",
        "sample_index": 0,
        "reward": reward,
        "perfect_clean": reward == 1.0,
        "compiled": reward > 0.0,
        "warning_count": 0,
        "ghidra_artifacts": [],
        "safety_violations": [],
        "clean_fenced_c": f"```c\n{clean_c.strip()}\n```" if clean_c.strip() else "",
        "visible_fallback_text": "",
        "api_error": "",
    }


def test_build_halo_datasets_refinements(tmp_path: Path) -> None:
    clean_c_1 = "#include <stdint.h>\nuint32_t tr_b_01(uint32_t x) {\n    return x + 11U;\n}"
    clean_c_2 = "#include <stdint.h>\nuint32_t tr_b_02(uint32_t x) {\n    return x + 22U;\n}"
    clean_c_3 = "#include <stdint.h>\nuint32_t tr_b_03(uint32_t x) {\n    return x + 33U;\n}"
    clean_c_4 = "#include <stdint.h>\nuint32_t tr_b_04(uint32_t x) {\n    return x + 44U;\n}"
    bad_long_ref_5 = (
        "#include <stdint.h>\n"
        "unsigned long tr_b_05(uint32_t x) {\n"
        "    return (unsigned long)(x + 55U);\n"
        "}"
    )

    t1 = _make_seed_task(
        func_id="f1", symbol="tr_b_01", category="train_struct_layout",
        opt_level="O3", ref_c=clean_c_1, const_offset=11,
    )
    t1_o1 = _make_seed_task(
        func_id="f1", symbol="tr_b_01", category="train_struct_layout",
        opt_level="O1", ref_c=clean_c_1, const_offset=11,
    )
    t2 = _make_seed_task(
        func_id="f2", symbol="tr_b_02", category="train_struct_layout",
        opt_level="O3", ref_c=clean_c_2, const_offset=22,
    )
    t3 = _make_seed_task(
        func_id="f3", symbol="tr_b_03", category="train_state_machine",
        opt_level="O3", ref_c=clean_c_3, const_offset=33,
    )
    t4 = _make_seed_task(
        func_id="f4", symbol="tr_b_04", category="train_state_machine",
        opt_level="O3", ref_c=clean_c_4, const_offset=44,
    )
    t5 = _make_seed_task(
        func_id="f5", symbol="tr_b_05", category="train_core_zero_warn",
        opt_level="O3", ref_c=bad_long_ref_5, const_offset=55,
    )

    tasks = [t1, t1_o1, t2, t3, t4, t5]
    tasks_path = tmp_path / "decompile_tasks.jsonl"
    tasks_path.write_text("\n".join(json.dumps(t) for t in tasks) + "\n", encoding="utf-8")

    # Teacher hits 1.0 on t1 and t2 only; misses on t3, t4, t5.
    teacher_rollouts = [
        _teacher_rollout(t1, reward=1.0, clean_c=clean_c_1),
        _teacher_rollout(t1_o1, reward=1.0, clean_c=clean_c_1),
        _teacher_rollout(t2, reward=1.0, clean_c=clean_c_2),
        _teacher_rollout(t3, reward=0.4, clean_c=clean_c_3),
        _teacher_rollout(t4, reward=0.4, clean_c=clean_c_4),
    ]
    teacher_path = tmp_path / "rollouts_teacher.jsonl"
    teacher_path.write_text(
        "\n".join(json.dumps(r) for r in teacher_rollouts) + "\n", encoding="utf-8"
    )

    # Student K=6 scenarios:
    # - t1 (O3): max < 1.0 [0.40, 0.40, 0.20, 0.0, 0.40, 0.20] + Teacher 1.0 -> replace index 3!
    # - t1_o1: tie lowest [0.40, 0.0, 0.40, 0.0, 0.40, 0.20] + Teacher 1.0 -> replace index 1!
    # - t2: all 1.0 (zero variance) -> DROPPED!
    # - t3: max < 1.0 AND Teacher < 1.0 -> DROPPED (never promote 0.40 without 1.0 anchor)!
    # - t4: natural contrast [1.0, 0.40, 0.20, 0.40, 0.0, 0.20] -> KEPT untouched!
    # - t5: only 4 student samples (< 6) -> DROPPED!
    student_rollouts: list[dict[str, Any]] = []
    for i, rw in enumerate([0.40, 0.40, 0.20, 0.0, 0.40, 0.20]):
        student_rollouts.append(
            _student_rollout(t1, sample_index=i, reward=rw, code_hint=clean_c_1)
        )
    for i, rw in enumerate([0.40, 0.0, 0.40, 0.0, 0.40, 0.20]):
        student_rollouts.append(
            _student_rollout(t1_o1, sample_index=i, reward=rw, code_hint=clean_c_1)
        )
    for i, rw in enumerate([1.0, 1.0, 1.0, 1.0, 1.0, 1.0]):
        student_rollouts.append(
            _student_rollout(t2, sample_index=i, reward=rw, code_hint=clean_c_2)
        )
    for i, rw in enumerate([0.40, 0.20, 0.0, 0.40, 0.20, 0.0]):
        student_rollouts.append(
            _student_rollout(t3, sample_index=i, reward=rw, code_hint=clean_c_3)
        )
    for i, rw in enumerate([1.0, 0.40, 0.20, 0.40, 0.0, 0.20]):
        student_rollouts.append(
            _student_rollout(t4, sample_index=i, reward=rw, code_hint=clean_c_4)
        )
    for i, rw in enumerate([1.0, 0.40, 0.20, 0.0]):
        student_rollouts.append(
            _student_rollout(t5, sample_index=i, reward=rw, code_hint=bad_long_ref_5)
        )

    student_path = tmp_path / "rollouts_student.jsonl"
    student_path.write_text(
        "\n".join(json.dumps(r) for r in student_rollouts) + "\n", encoding="utf-8"
    )

    # Pass 1: allow_reference_fallback=False
    out_strict = tmp_path / "out_strict"
    summary_strict = build_halo_datasets(
        tasks_path=tasks_path,
        output_dir=out_strict,
        teacher_rollouts_path=teacher_path,
        student_rollouts_path=student_path,
        val_ratio=0.40,
        seed=42,
        allow_reference_fallback=False,
        group_size=6,
        anchor_teacher=True,
        export_hf_datasets=False,
    )
    assert summary_strict["sft"]["teacher_count"] == 3
    assert summary_strict["sft"]["fallback_count"] == 0
    assert summary_strict["sft"]["fallback_ratio"] == 0.0
    assert summary_strict["sft"]["skipped_count"] == 3

    # Check Offline GRPO outcomes carefully
    off_rows = load_jsonl_dataset(out_strict / "offline_grpo_train.jsonl") + load_jsonl_dataset(
        out_strict / "offline_grpo_val.jsonl"
    )
    assert len(off_rows) == 3  # t1 (O3), t1_o1 (O1), t4 (O3)
    assert summary_strict["offline_grpo"]["anchored_groups"] == 2
    assert summary_strict["offline_grpo"]["dropped_zero_variance"] == 1
    assert summary_strict["offline_grpo"]["dropped_no_perfect_anchor"] == 1
    assert summary_strict["offline_grpo"]["dropped_insufficient_samples"] == 1

    by_key = {(r["func_id"], r["opt_level"]): r for r in off_rows}
    assert len(by_key[("f1", "O3")]["completions"]) == 6
    assert by_key[("f1", "O3")]["anchor_injected"] is True
    assert by_key[("f1", "O3")]["replaced_index"] == 3
    assert max(by_key[("f1", "O3")]["rewards"]) == 1.0

    assert by_key[("f1", "O1")]["anchor_injected"] is True
    assert by_key[("f1", "O1")]["replaced_index"] == 1  # deterministic lowest index on tie

    assert by_key[("f4", "O3")]["anchor_injected"] is False
    assert by_key[("f4", "O3")]["student_model"] == "google/gemma-4-E4B-it"
    assert by_key[("f1", "O3")]["teacher_model"] == "google/gemma-4-31b-it"

    # Train/val func_id disjointness across every dataset format
    for prefix in ("sft", "offline_grpo", "env_grpo"):
        tr = load_jsonl_dataset(out_strict / f"{prefix}_train.jsonl")
        va = load_jsonl_dataset(out_strict / f"{prefix}_val.jsonl")
        assert {r["func_id"] for r in tr}.isdisjoint({r["func_id"] for r in va})

    # Pass 2: allow_reference_fallback=True
    out_fb = tmp_path / "out_fallback"
    summary_fb = build_halo_datasets(
        tasks_path=tasks_path,
        output_dir=out_fb,
        teacher_rollouts_path=teacher_path,
        student_rollouts_path=student_path,
        val_ratio=0.40,
        seed=42,
        allow_reference_fallback=True,
        group_size=6,
        anchor_teacher=True,
        export_hf_datasets=False,
    )
    # t3 and t4 accept valid clean fallback (2), while t5 is REJECTED because of 'unsigned long' (1)
    assert summary_fb["sft"]["teacher_count"] == 3
    assert summary_fb["sft"]["fallback_count"] == 2
    assert summary_fb["sft"]["fallback_rejected_count"] == 1
    assert summary_fb["sft"]["total_rows"] == 5
    assert abs(summary_fb["sft"]["fallback_ratio"] - 0.4) < 1e-6

    sft_rows = load_jsonl_dataset(out_fb / "sft_train.jsonl") + load_jsonl_dataset(
        out_fb / "sft_val.jsonl"
    )
    fb_rows = [r for r in sft_rows if r["source"] == "reference_fallback"]
    assert {r["func_id"] for r in fb_rows} == {"f3", "f4"}
    for row in fb_rows:
        content = row["messages"][-1]["content"]
        assert content.startswith("```c\n") and content.endswith("\n```")
        assert row["teacher_model"] == "google/gemma-4-31b-it"
    assert (out_fb / "dataset_summary.json").is_file()
    assert (out_fb / "dataset_summary.md").is_file()
    assert (out_fb / "split_manifest.json").is_file()


def test_build_halo_datasets_multi_teacher_provenance_summary(tmp_path: Path) -> None:
    c1 = "#include <stdint.h>\nuint32_t tr_mp_01(uint32_t x) {\n    return x + 11U;\n}"
    c2 = "#include <stdint.h>\nuint32_t tr_mp_02(uint32_t x) {\n    return x + 22U;\n}"
    c3 = "#include <stdint.h>\nuint32_t tr_mp_03(uint32_t x) {\n    return x + 33U;\n}"
    t1 = _make_seed_task(
        func_id="mp1", symbol="tr_mp_01", category="train_struct_layout",
        opt_level="O3", ref_c=c1, const_offset=11,
    )
    t2 = _make_seed_task(
        func_id="mp2", symbol="tr_mp_02", category="train_state_machine",
        opt_level="O3", ref_c=c2, const_offset=22,
    )
    t2["teacher_model"] = "google/gemma-4-26b-a4b-it-maas"
    t3 = _make_seed_task(
        func_id="mp3", symbol="tr_mp_03", category="train_state_machine",
        opt_level="O3", ref_c=c3, const_offset=33,
    )
    t3["teacher_model"] = "google/gemma-4-26b-a4b-it-maas"

    tasks_path = tmp_path / "tasks.jsonl"
    tasks_path.write_text(
        "\n".join(json.dumps(t) for t in (t1, t2, t3)) + "\n",
        encoding="utf-8",
    )

    r1 = {
        **_teacher_rollout(t1, reward=1.0, clean_c=c1),
        "prompt_tokens": 100,
        "completion_tokens": 50,
    }
    r2 = {
        **_teacher_rollout(t2, reward=1.0, clean_c=c2),
        "model": "google/gemma-4-26b-a4b-it-maas",
        "prompt_tokens": 200,
        "completion_tokens": 80,
    }
    r3 = {
        **_teacher_rollout(t3, reward=0.4, clean_c=c3),
        "model": "google/gemma-4-26b-a4b-it-maas",
        "prompt_tokens": 210,
        "completion_tokens": 90,
    }
    r3_clean = {
        **_teacher_rollout(t3, reward=1.0, clean_c=c3),
        "sample_index": 1,
        "model": "google/gemma-4-26b-a4b-it-maas",
        "prompt_tokens": 220,
        "completion_tokens": 70,
    }
    teacher_path = tmp_path / "rollouts_teacher.jsonl"
    teacher_path.write_text(
        "\n".join(json.dumps(r) for r in (r1, r2, r3, r3_clean)) + "\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "out_multi"
    summary = build_halo_datasets(
        tasks_path=tasks_path,
        output_dir=out_dir,
        teacher_rollouts_path=teacher_path,
        val_ratio=0.33,
        seed=42,
        export_hf_datasets=False,
    )
    assert summary["teacher_model"] == "google/gemma-4-26b-a4b-it-maas"
    assert summary["teacher_models"] == [
        "google/gemma-4-26b-a4b-it-maas",
        "google/gemma-4-31b-it",
    ]
    assert summary["seed_teacher_counts"] == {
        "google/gemma-4-26b-a4b-it-maas": 2,
        "google/gemma-4-31b-it": 1,
    }
    assert summary["sft"]["by_teacher_model"] == {
        "google/gemma-4-26b-a4b-it-maas": 2,
        "google/gemma-4-31b-it": 1,
    }
    maas_stats = summary["teacher_rollout_breakdown"]["google/gemma-4-26b-a4b-it-maas"]
    assert maas_stats["attempts"] == 3
    assert maas_stats["unique_tasks"] == 2
    assert maas_stats["perfect_clean_tasks"] == 2
    assert maas_stats["sft_selected_rows"] == 2
    assert maas_stats["prompt_tokens"] == 630
    assert maas_stats["completion_tokens"] == 240
    assert summary["sft"]["by_category"]["train_state_machine"]["sft_rows"] == 2

    md = (out_dir / "dataset_summary.md").read_text(encoding="utf-8")
    assert "## Teacher Provenance Breakdown" in md
    assert "## Category Breakdown" in md
    assert "google/gemma-4-26b-a4b-it-maas" in md
    assert "google/gemma-4-31b-it" in md
