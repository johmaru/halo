"""Tests for open-weight model hygiene, C11 rules, category budget, and 96-func leak gate."""

from __future__ import annotations

import argparse
import json
import sys
import types
from pathlib import Path
from typing import Any

import pytest
from datasets import Dataset, DatasetDict
from prompts.decompile import SYSTEM_PROMPT
from scripts.eval_baseline.openai_client import ChatCompletionOutput, OpenAIChatConfig
from scripts.offline_prep.compile_elf import CompiledElfArtifact
from scripts.offline_prep.hard_holdout_seeds import HARD_HOLDOUT_FUNCTIONS
from scripts.offline_prep.holdout_seeds import EVAL_HOLDOUT_FUNCTIONS
from scripts.offline_prep.llvm_tools import resolve_llvm_toolchain
from scripts.train_prep.build_train_tasks import build_train_tasks
from scripts.train_prep.categories import (
    CATEGORY_BY_NAME,
    TRAIN_CATEGORIES,
    allocate_category_counts,
    check_category_elf_gate,
)
from scripts.train_prep.endpoint import (
    EndpointSpec,
    GcloudTokenProvider,
    add_endpoint_cli_args,
    endpoint_spec_from_args,
    resolve_api_key,
    validate_open_weight_model,
)
from scripts.train_prep.generate_rollouts import (
    _sample_single_rollout,
    build_rollout_messages,
    collect_student_rollouts,
)
from scripts.train_prep.leak_gate import (
    DEFAULT_HOLDOUT_MANIFESTS,
    HoldoutLeakGate,
    assert_no_holdout_leaks,
    validate_c11_prompt_compliance,
)
from scripts.train_prep.synthesize_seeds import build_synthesis_prompt, validate_candidate_seed
from scripts.train_prep.upload_hf_datasets import (
    VALID_TRAIN_CONFIGS,
    merge_frontmatter_and_body,
    render_eval_dataset_card,
    render_train_dataset_card,
    upload_train_datasets,
)
from scripts.train_prep.upload_hf_datasets import (
    build_parser as build_upload_parser,
)
from verifier.verifier import CVerifier


@pytest.mark.parametrize(
    "model_id",
    [
        "google/gemma-4-31b-it",
        "google/gemma-4-E4B-it",
        "google/gemma-4-26b-a4b-it-maas",
        "Gemma-4-31B-it-QAT-Q4_0-MTP",
        "nvidia/nemotron-3.5-lightning",
        "qwen/qwen3-32b",
    ],
)
def test_validate_open_weight_model_allows_permissive_models(model_id: str) -> None:
    validate_open_weight_model(model_id)


@pytest.mark.parametrize(
    "model_id",
    [
        "google/gemini-2.5-pro",
        "openai/gpt-4o",
        "anthropic/claude-3.7-sonnet",
        "o3-mini",
        "x-ai/grok-3",
    ],
)
def test_validate_open_weight_model_rejects_proprietary_models(model_id: str) -> None:
    with pytest.raises(ValueError, match="proprietary"):
        validate_open_weight_model(model_id)


def test_endpoint_api_key_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    assert resolve_api_key("http://127.0.0.1:8083/v1", "OPENROUTER_API_KEY") == "EMPTY"

    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        resolve_api_key("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY")

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-key")
    cfg = EndpointSpec(
        base_url="https://openrouter.ai/api/v1",
        model="google/gemma-4-31b-it",
        api_key_env="OPENROUTER_API_KEY",
    ).to_openai_config()
    assert cfg.api_key == "sk-or-test-key"
    assert cfg.model == "google/gemma-4-31b-it"


def test_endpoint_gcloud_streaming_reasoning_effort_and_top_k_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_provider = GcloudTokenProvider(ttl_seconds=60.0)
    calls = {"n": 0}

    def _fake_run(*_args: Any, **_kwargs: Any) -> Any:
        calls["n"] += 1

        class _Proc:
            stdout = "ya29.fake-test-token\n"

        return _Proc()

    monkeypatch.setattr("scripts.train_prep.endpoint._resolve_gcloud_executable", lambda: "gcloud")
    monkeypatch.setattr("scripts.train_prep.endpoint.subprocess.run", _fake_run)
    monkeypatch.setattr("scripts.train_prep.endpoint._GCLOUD_TOKEN_PROVIDER", fake_provider)

    parser = argparse.ArgumentParser()
    add_endpoint_cli_args(
        parser,
        "teacher",
        default_base_url="http://127.0.0.1:8083/v1",
        default_model="google/gemma-4-31b-it",
        default_api_key_env="OPENROUTER_API_KEY",
        default_temperature=0.7,
    )
    args = parser.parse_args(
        [
            "--teacher-base-url",
            "https://aiplatform.googleapis.com/v1/projects/demo/locations/global/endpoints/openapi",
            "--teacher-model",
            "google/gemma-4-26b-a4b-it-maas",
            "--teacher-api-key-env",
            "gcloud",
            "--teacher-top-k",
            "0",
            "--teacher-reasoning-effort",
            "medium",
            "--teacher-stream",
        ]
    )
    spec = endpoint_spec_from_args(args, "teacher")
    assert spec.top_k is None
    assert spec.reasoning_effort == "medium"
    assert spec.stream is True

    cfg = spec.to_openai_config()
    assert cfg.stream is True
    assert cfg.api_key == ""
    assert cfg.api_key_provider is fake_provider
    assert cfg.extra_body == {"top_p": 0.95, "reasoning_effort": "medium"}
    assert cfg.api_key_provider() == "ya29.fake-test-token"
    assert cfg.api_key_provider() == "ya29.fake-test-token"
    assert calls["n"] == 1
    fake_provider.invalidate()
    assert cfg.api_key_provider() == "ya29.fake-test-token"
    assert calls["n"] == 2


def test_c11_prompt_compliance_checks() -> None:
    clean_c = (
        "#include <stdint.h>\n"
        "#include <stddef.h>\n"
        "/* comment mentioning long and ssize_t and <stdio.h> should be ignored */\n"
        "int64_t demo_fn(const uint8_t *buf, size_t n) {\n"
        "    return (buf == NULL || n == 0U) ? 0 : (int64_t)buf[0];\n"
        "}\n"
    )
    assert validate_c11_prompt_compliance(clean_c) == []

    bad_long = validate_c11_prompt_compliance(
        "unsigned long f(long x) { return (unsigned long)x; }\n"
    )
    assert len(bad_long) == 1 and "long" in bad_long[0]

    bad_ssize = validate_c11_prompt_compliance(
        "#include <stddef.h>\nssize_t f(void) { return 0; }\n"
    )
    assert len(bad_ssize) == 1 and "ssize_t" in bad_ssize[0]

    bad_headers = validate_c11_prompt_compliance(
        "#include <unistd.h>\n#include <stdio.h>\nint f(void) { return 0; }\n"
    )
    assert len(bad_headers) == 2


def test_allocate_category_counts_matches_total_exactly() -> None:
    counts = allocate_category_counts(100)
    assert sum(counts.values()) == 100
    assert counts["train_struct_layout"] >= 20
    assert counts["train_state_machine"] >= 20
    assert counts["train_multi_func_tu"] >= 15


def test_leak_gate_covers_all_96_holdout_functions_and_renamed_copies() -> None:
    gate = HoldoutLeakGate(DEFAULT_HOLDOUT_MANIFESTS)
    assert gate.total_holdout_functions == 96

    std_seed = EVAL_HOLDOUT_FUNCTIONS[0]
    hard_seed = HARD_HOLDOUT_FUNCTIONS[0]

    novel_row = {
        "func_id": "tr_unique_demo_9999",
        "symbol_name": "tr_unique_demo",
        "reference_c": (
            "#include <stdint.h>\n"
            "uint32_t tr_unique_demo(uint32_t x) { return (x * 2654435761U) ^ (x >> 13); }\n"
        ),
    }
    assert gate.check_rows([novel_row]) == []

    # 1. Exact func_id collision (standard holdout)
    assert gate.check_rows([{**novel_row, "func_id": std_seed.func_id}])
    # 2. Exact symbol_name collision (hard holdout)
    assert gate.check_rows([{**novel_row, "symbol_name": hard_seed.symbol_name}])
    # 3. Comment/whitespace-normalized code collision
    tweaked = "/* tweaked comment */\n" + std_seed.reference_c.replace("\n", "  \n")
    assert gate.check_rows(
        [
            {
                "func_id": "tr_copy_001",
                "symbol_name": "tr_copy_001",
                "reference_c": tweaked,
            }
        ]
    )
    # 4. Renamed symbol clone caught by alpha_normalized_sha256
    renamed_code = hard_seed.reference_c.replace(hard_seed.symbol_name, "totally_new_train_name")
    findings = gate.check_rows(
        [
            {
                "func_id": "tr_renamed_clone_001",
                "symbol_name": "totally_new_train_name",
                "reference_c": renamed_code,
            }
        ]
    )
    assert any("alpha_hash" in msg for msg in findings)

    with pytest.raises(RuntimeError, match="Leak gate failed"):
        assert_no_holdout_leaks(
            [{"func_id": hard_seed.func_id, "symbol_name": "x", "reference_c": ""}]
        )


def test_leak_gate_catches_internal_duplicates(tmp_path: Path) -> None:
    row_a = {
        "func_id": "tr_dup_a",
        "symbol_name": "tr_dup_sym",
        "reference_c": "#include <stdint.h>\nuint32_t tr_dup_sym(uint32_t x) { return x + 7U; }\n",
    }
    row_b = {
        "func_id": "tr_dup_b",
        "symbol_name": "tr_dup_sym_clone",
        "reference_c": (
            "#include <stdint.h>\nuint32_t tr_dup_sym_clone(uint32_t x) { return x + 7U; }\n"
        ),
    }
    gate = HoldoutLeakGate(DEFAULT_HOLDOUT_MANIFESTS)
    findings = gate.check_rows([row_a, row_b], check_internal_dups=True)
    assert any("internal" in f for f in findings)

    jsonl = tmp_path / "tasks.jsonl"
    jsonl.write_text(json.dumps(row_a) + "\n", encoding="utf-8")
    assert gate.check_rows([row_a]) == []


def test_motif_pool_size_across_all_categories() -> None:
    assert sum(spec.weight for spec in TRAIN_CATEGORIES) == pytest.approx(1.0, abs=1e-9)
    min_by_cat = {
        "train_state_machine": 48,
        "train_struct_layout": 48,
        "train_multi_func_tu": 36,
        "train_simd_vectorized": 32,
        "train_core_zero_warn": 30,
        "train_array_pointer": 26,
    }
    all_motifs: list[str] = []
    for spec in TRAIN_CATEGORIES:
        unique_cat = set(spec.motifs)
        assert len(unique_cat) == len(spec.motifs), f"duplicate motifs inside {spec.name}"
        assert len(unique_cat) >= min_by_cat[spec.name], f"{spec.name} too few motifs"
        all_motifs.extend(spec.motifs)
    assert len(set(all_motifs)) >= 220
    assert len(set(all_motifs)) == len(all_motifs)


def test_synthesis_prompt_variation_axis_on_second_cycle() -> None:
    spec = CATEGORY_BY_NAME["train_state_machine"]
    first = build_synthesis_prompt(
        spec,
        motif=spec.motifs[0],
        slot_index=1,
        avoid_symbols=(),
    )
    second = build_synthesis_prompt(
        spec,
        motif=spec.motifs[0],
        slot_index=len(spec.motifs) + 1,
        avoid_symbols=("tr_stat_001_demo",),
    )
    assert "Variation requirement" not in first[1]["content"]
    assert "Variation requirement (cycle #2)" in second[1]["content"]


def test_validate_candidate_seed_freestanding_and_autocalibrate() -> None:
    toolchain = resolve_llvm_toolchain()
    verifier = CVerifier()
    hosted_obj = {
        "symbol_name": "tr_demo_hosted",
        "signature": "uint32_t tr_demo_hosted(uint32_t x)",
        "shared_header": "",
        "reference_c": (
            "#include <string.h>\n#include <stdint.h>\n"
            "uint32_t tr_demo_hosted(uint32_t x) { return x + 1U; }"
        ),
        "test_harness": (
            '#include "halo_harness.h"\nint main(int c, char **v) { '
            "HALO_TEST_INIT(c, v); HALO_CHECK(1); HALO_CHECK(1); HALO_CHECK(1); "
            "HALO_CHECK(1); HALO_CHECK(1); HALO_CHECK(1); HALO_TEST_FINISH(); }"
        ),
        "expected_tests": 6,
    }
    seed_bad, err_bad = validate_candidate_seed(
        hosted_obj,
        category="train_core_zero_warn",
        verifier=verifier,
        toolchain=toolchain,
    )
    assert seed_bad is None and "-ffreestanding" in err_bad

    off_by_one_obj = {
        "symbol_name": "tr_demo_cal",
        "signature": "uint32_t tr_demo_cal(uint32_t x)",
        "shared_header": "",
        "reference_c": (
            "#include <stdint.h>\n"
            "uint32_t tr_demo_cal(uint32_t x) {\n    return (x ^ 0x5AU) + 3U;\n}"
        ),
        "test_harness": (
            '#include <stdint.h>\n#include "halo_harness.h"\n'
            "extern uint32_t tr_demo_cal(uint32_t x);\n"
            "int main(int argc, char **argv) {\n"
            "    HALO_TEST_INIT(argc, argv);\n"
            "    HALO_CHECK(tr_demo_cal(0U) == (0x5AU + 3U));\n"
            "    HALO_CHECK(tr_demo_cal(1U) == ((1U ^ 0x5AU) + 3U));\n"
            "    HALO_CHECK(tr_demo_cal(2U) == ((2U ^ 0x5AU) + 3U));\n"
            "    HALO_CHECK(tr_demo_cal(3U) == ((3U ^ 0x5AU) + 3U));\n"
            "    HALO_CHECK(tr_demo_cal(4U) == ((4U ^ 0x5AU) + 3U));\n"
            "    HALO_CHECK(tr_demo_cal(5U) == ((5U ^ 0x5AU) + 3U));\n"
            "    HALO_CHECK(tr_demo_cal(6U) == ((6U ^ 0x5AU) + 3U));\n"
            "    HALO_TEST_FINISH();\n"
            "}"
        ),
        # Deliberately off-by-one (6 vs 7 actual checks) -> zero-token auto-calibration fixes to 7.
        "expected_tests": 6,
    }
    seed_ok, err_ok = validate_candidate_seed(
        off_by_one_obj,
        category="train_core_zero_warn",
        verifier=verifier,
        toolchain=toolchain,
    )
    assert seed_ok is not None, err_ok
    assert seed_ok.expected_tests == 7


def test_build_train_tasks_resume_incremental(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seeds_path = tmp_path / "seeds.jsonl"
    s1 = {
        "func_id": "tr_inc_1",
        "symbol_name": "tr_inc_one",
        "category": "train_core_zero_warn",
        "signature": "uint32_t tr_inc_one(uint32_t x)",
        "shared_header": "",
        "reference_c": "#include <stdint.h>\nuint32_t tr_inc_one(uint32_t x) { return x + 1U; }\n",
        "test_harness": "#include \"halo_harness.h\"\nint main(void){return 0;}",
        "expected_tests": 6,
        "teacher_model": "Gemma-4-31B-it-QAT-Q4_0-MTP",
    }
    s2 = {
        "func_id": "tr_inc_2",
        "symbol_name": "tr_inc_two",
        "category": "train_core_zero_warn",
        "signature": "uint32_t tr_inc_two(uint32_t x)",
        "shared_header": "",
        "reference_c": "#include <stdint.h>\nuint32_t tr_inc_two(uint32_t x) { return x + 2U; }\n",
        "test_harness": "#include \"halo_harness.h\"\nint main(void){return 0;}",
        "expected_tests": 6,
        "teacher_model": "Gemma-4-31B-it-QAT-Q4_0-MTP",
    }
    out_path = tmp_path / "tasks.jsonl"
    out_path.write_text(
        json.dumps(
            {
                **s1,
                "opt_level": "O3",
                "asm": "tr_inc_one:\n  ret\n",
                "ghidra_pseudo_c": "uint tr_inc_one(uint x) { return x + 1; }",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    seeds_path.write_text(json.dumps(s1) + "\n" + json.dumps(s2) + "\n", encoding="utf-8")

    built_calls: list[list[str]] = []

    def _fake_build(out_file: Path, *, opt_levels: tuple[str, ...], seeds: list[Any], **_: Any):
        built_calls.append([f"{s.func_id}:{o}" for s in seeds for o in opt_levels])
        rows = [
            {
                "func_id": s.func_id,
                "symbol_name": s.symbol_name,
                "category": s.category,
                "opt_level": o,
                "shared_header": "",
                "asm": f"{s.symbol_name}:\n  ret\n",
                "ghidra_pseudo_c": f"uint {s.symbol_name}(uint x) {{ return x; }}",
                "reference_c": s.reference_c,
                "test_harness": s.test_harness,
                "expected_tests": s.expected_tests,
            }
            for s in seeds
            for o in opt_levels
        ]
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        return rows

    monkeypatch.setattr("scripts.train_prep.build_train_tasks.build_seed_dataset", _fake_build)
    records, stats = build_train_tasks(seeds_path, out_path, opt_levels=("O3",), resume=True)
    assert built_calls == [["tr_inc_2:O3"]]
    assert len(records) == 2
    assert stats["newly_extracted_tasks"] == 1
    assert stats["ghidra_jumptable_warnings"] == 0


def test_state_machine_allows_indirect_jmp_at_elf_gate_and_filters_post_ghidra(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dummy = tmp_path / "dummy.elf"
    for asm in (
        "201000: mov rax, qword ptr [rcx*8 + 0x200100]\n201007: jmp rax\n",
        "201000: jmp qword ptr [rax*8 + 0x200100]\n",
    ):
        art = CompiledElfArtifact(
            func_id="tr_stat_indirect",
            symbol_name="tr_stat_indirect",
            opt_level="O3",
            unstripped_elf=dummy,
            stripped_elf=dummy,
            start_addr=0x201000,
            size=16,
            asm=asm,
        )
        assert check_category_elf_gate("train_state_machine", art) == []

    # Keep recoverable indirect-jump switches while pruning only broken Ghidra ones.
    seeds_path = tmp_path / "seeds_verified.jsonl"
    manifest_path = tmp_path / "manifest.json"
    rejected_path = tmp_path / "rejected_jumptable_seeds.jsonl"
    tasks_path = tmp_path / "decompile_tasks.jsonl"

    s_good = {
        "func_id": "tr_stat_good_01",
        "symbol_name": "tr_stat_good_one",
        "category": "train_state_machine",
        "signature": "uint32_t tr_stat_good_one(uint32_t x)",
        "shared_header": "",
        "reference_c": (
            "#include <stdint.h>\nuint32_t tr_stat_good_one(uint32_t x) { return x + 1U; }\n"
        ),
        "test_harness": '#include "halo_harness.h"\nint main(void){return 0;}',
        "expected_tests": 6,
        "teacher_model": "google/gemma-4-26b-a4b-it-maas",
    }
    s_bad = {
        "func_id": "tr_stat_bad_02",
        "symbol_name": "tr_stat_bad_two",
        "category": "train_state_machine",
        "signature": "uint32_t tr_stat_bad_two(uint32_t x)",
        "shared_header": "",
        "reference_c": (
            "#include <stdint.h>\nuint32_t tr_stat_bad_two(uint32_t x) { return x + 2U; }\n"
        ),
        "test_harness": '#include "halo_harness.h"\nint main(void){return 0;}',
        "expected_tests": 6,
        "teacher_model": "google/gemma-4-26b-a4b-it-maas",
    }
    seeds_path.write_text(
        json.dumps(s_good) + "\n" + json.dumps(s_bad) + "\n",
        encoding="utf-8",
    )
    manifest_path.write_text(
        json.dumps({"opt_levels": ["O3"], "teacher_model": "google/gemma-4-26b-a4b-it-maas"}),
        encoding="utf-8",
    )

    def _fake_build(out_file: Path, *, opt_levels: tuple[str, ...], seeds: list[Any], **_: Any):
        rows = []
        for s in seeds:
            for opt in opt_levels:
                pseudo = (
                    "uint tr_stat_good_one(uint x) { switch(x) { case 0: return 1; } }"
                    if s.func_id == "tr_stat_good_01"
                    else "/* WARNING: Could not recover jumptable at 0x201007 */\nuint f(){}"
                )
                rows.append(
                    {
                        "func_id": s.func_id,
                        "symbol_name": s.symbol_name,
                        "category": s.category,
                        "opt_level": opt,
                        "shared_header": "",
                        "asm": f"{s.symbol_name}:\n  jmp rax\n",
                        "ghidra_pseudo_c": pseudo,
                        "reference_c": s.reference_c,
                        "test_harness": s.test_harness,
                        "expected_tests": s.expected_tests,
                    }
                )
        out_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        return rows

    monkeypatch.setattr("scripts.train_prep.build_train_tasks.build_seed_dataset", _fake_build)
    records, stats = build_train_tasks(
        seeds_path,
        tasks_path,
        opt_levels=("O3",),
        drop_unrecoverable_jumptables=True,
        prune_seeds=True,
        rejected_output_path=rejected_path,
    )
    assert [r["func_id"] for r in records] == ["tr_stat_good_01"]
    assert stats["indirect_jmp_tasks_kept"] == 1
    assert stats["ghidra_jumptable_warnings"] == 0
    assert stats["dropped_unrecoverable_jumptable_func_ids"] == ["tr_stat_bad_02"]

    kept_seed_lines = [
        json.loads(line) for line in seeds_path.read_text(encoding="utf-8").splitlines()
    ]
    rej_lines = [
        json.loads(line) for line in rejected_path.read_text(encoding="utf-8").splitlines()
    ]
    assert [r["func_id"] for r in kept_seed_lines] == ["tr_stat_good_01"]
    assert [r["func_id"] for r in rej_lines] == ["tr_stat_bad_02"]
    updated_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert updated_manifest["num_functions"] == 1
    assert updated_manifest["teacher_model"] == "google/gemma-4-26b-a4b-it-maas"


def test_upload_hf_dataset_cards_and_frontmatter_merge() -> None:
    train_card = render_train_dataset_card(
        repo_id="johmaru/gemma-decompile-halo",
        config_stats={"sft": {"train": 572, "test": 76}, "env_grpo": {"train": 828, "test": 93}},
    )
    assert "White Circle Halo Competition" in train_card
    assert "`ft-gemma`" in train_card
    assert "`572`" in train_card and "`828`" in train_card
    assert "96 holdout functions" in train_card

    eval_card = render_eval_dataset_card(
        repo_id="johmaru/gemma-decompile-eval",
        eval_stats={
            "standard": {"rows": 216, "unique_funcs": 72, "opt_levels": ["O1", "O2", "O3"]},
            "hard": {"rows": 24, "unique_funcs": 24, "opt_levels": ["O3"]},
        },
    )
    assert "White Circle Halo Competition" in eval_card
    assert "`216`" in eval_card and "`24`" in eval_card

    existing = "---\nconfigs:\n- config_name: sft\n---\n\n# Old body\n"
    merged = merge_frontmatter_and_body(existing, train_card)
    assert merged.startswith("---\nconfigs:\n- config_name: sft\n---\n\n# johmaru/gemma-decompile-halo")
    assert "# Old body" not in merged


def test_upload_train_datasets_v2_preserves_all_four_configs_and_private_true(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert VALID_TRAIN_CONFIGS == (
        "sft",
        "sft_star_e4b",
        "env_grpo",
        "offline_grpo",
        "offline_grpo_v2",
        "offline_grpo_v3",
        "offline_grpo_thinking_on_v4",
        "offline_grpo_thinking_on_v4_5",
        "offline_grpo_thinking_on_v4_6",
        "offline_grpo_thinking_on_v5",
        "offline_grpo_26b_v2",
        "rft_26b",
    )

    v2_dir = tmp_path / "train" / "offline_grpo_v2_dataset"
    ds = DatasetDict(
        {
            "train": Dataset.from_list([{"func_id": "f1"}, {"func_id": "f2"}]),
            "test": Dataset.from_list([{"func_id": "f3"}]),
        }
    )
    ds.save_to_disk(str(v2_dir))

    push_calls: list[dict[str, Any]] = []
    api_calls: dict[str, Any] = {}

    def _fake_push_to_hub(self: Any, **kwargs: Any) -> None:
        push_calls.append(kwargs)

    class _FakeHfApi:
        def create_repo(self, **kwargs: Any) -> None:
            api_calls["create_repo"] = kwargs

        def upload_file(self, **kwargs: Any) -> None:
            api_calls["upload_file"] = kwargs

    existing_readme = (
        "---\n"
        "dataset_info:\n"
        "- config_name: sft\n"
        "  splits:\n"
        "  - name: train\n"
        "    num_examples: 572\n"
        "  - name: test\n"
        "    num_examples: 76\n"
        "- config_name: env_grpo\n"
        "  splits:\n"
        "  - name: train\n"
        "    num_examples: 828\n"
        "  - name: test\n"
        "    num_examples: 93\n"
        "- config_name: offline_grpo\n"
        "  splits:\n"
        "  - name: train\n"
        "    num_examples: 458\n"
        "  - name: test\n"
        "    num_examples: 49\n"
        "configs:\n"
        "- config_name: sft\n"
        "- config_name: env_grpo\n"
        "- config_name: offline_grpo\n"
        "- config_name: offline_grpo_v2\n"
        "---\n\n"
        "# Old body\n"
    )

    monkeypatch.setattr(DatasetDict, "push_to_hub", _fake_push_to_hub)
    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(HfApi=_FakeHfApi))
    monkeypatch.setattr(
        "scripts.train_prep.upload_hf_datasets._download_existing_readme",
        lambda _repo_id: existing_readme,
    )

    stats = upload_train_datasets(
        data_root=tmp_path,
        repo_id="johmaru/gemma-decompile-halo",
        configs=["offline_grpo_v2"],
        private=True,
        dry_run=False,
    )
    assert stats == {"offline_grpo_v2": {"train": 2, "test": 1}}
    assert api_calls["create_repo"] == {
        "repo_id": "johmaru/gemma-decompile-halo",
        "repo_type": "dataset",
        "private": True,
        "exist_ok": True,
    }
    assert len(push_calls) == 1
    assert push_calls[0]["repo_id"] == "johmaru/gemma-decompile-halo"
    assert push_calls[0]["config_name"] == "offline_grpo_v2"
    assert push_calls[0]["private"] is True

    uploaded_readme = api_calls["upload_file"]["path_or_fileobj"].decode("utf-8")
    assert uploaded_readme.startswith("---\ndataset_info:\n")
    assert "| `sft` | `572` | `76` | `648` |" in uploaded_readme
    assert "| `env_grpo` | `828` | `93` | `921` |" in uploaded_readme
    assert "| `offline_grpo` | `458` | `49` | `507` |" in uploaded_readme
    assert "| `offline_grpo_v2` | `2` | `1` | `3` |" in uploaded_readme
    assert "dataset: johmaru/gemma-decompile-halo:offline_grpo_v2" in uploaded_readme


def test_upload_train_datasets_26b_v2_preserves_all_four_e4b_configs_and_private_true(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parsed = build_upload_parser().parse_args(
        [
            "--data-root",
            str(tmp_path),
            "--train-configs",
            "offline_grpo_26b_v2",
            "--offline-grpo-26b-v2-dir",
            str(tmp_path / "custom_26b_v2"),
            "--skip-eval",
            "--dry-run",
        ]
    )
    assert parsed.train_configs == ["offline_grpo_26b_v2"]
    assert parsed.offline_grpo_26b_v2_dir == tmp_path / "custom_26b_v2"

    v2_26b_dir = tmp_path / "train" / "offline_grpo_26b_v2_dataset"
    ds = DatasetDict(
        {
            "train": Dataset.from_list([{"func_id": "f10"}, {"func_id": "f11"}, {"func_id": "f12"}]),
            "test": Dataset.from_list([{"func_id": "f13"}]),
        }
    )
    ds.save_to_disk(str(v2_26b_dir))

    push_calls: list[dict[str, Any]] = []
    api_calls: dict[str, Any] = {}

    def _fake_push_to_hub(self: Any, **kwargs: Any) -> None:
        push_calls.append(kwargs)

    class _FakeHfApi:
        def create_repo(self, **kwargs: Any) -> None:
            api_calls["create_repo"] = kwargs

        def upload_file(self, **kwargs: Any) -> None:
            api_calls["upload_file"] = kwargs

    existing_readme = (
        "---\n"
        "dataset_info:\n"
        "- config_name: sft\n"
        "  splits:\n"
        "  - name: train\n"
        "    num_examples: 572\n"
        "  - name: test\n"
        "    num_examples: 76\n"
        "- config_name: env_grpo\n"
        "  splits:\n"
        "  - name: train\n"
        "    num_examples: 828\n"
        "  - name: test\n"
        "    num_examples: 93\n"
        "- config_name: offline_grpo\n"
        "  splits:\n"
        "  - name: train\n"
        "    num_examples: 458\n"
        "  - name: test\n"
        "    num_examples: 49\n"
        "- config_name: offline_grpo_v2\n"
        "  splits:\n"
        "  - name: train\n"
        "    num_examples: 370\n"
        "  - name: test\n"
        "    num_examples: 40\n"
        "configs:\n"
        "- config_name: sft\n"
        "- config_name: env_grpo\n"
        "- config_name: offline_grpo\n"
        "- config_name: offline_grpo_v2\n"
        "- config_name: offline_grpo_26b_v2\n"
        "---\n\n"
        "# Old body\n"
    )

    monkeypatch.setattr(DatasetDict, "push_to_hub", _fake_push_to_hub)
    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(HfApi=_FakeHfApi))
    monkeypatch.setattr(
        "scripts.train_prep.upload_hf_datasets._download_existing_readme",
        lambda _repo_id: existing_readme,
    )

    stats = upload_train_datasets(
        data_root=tmp_path,
        repo_id="johmaru/gemma-decompile-halo",
        configs=["offline_grpo_26b_v2"],
        private=True,
        dry_run=False,
    )
    assert stats == {"offline_grpo_26b_v2": {"train": 3, "test": 1}}
    assert len(push_calls) == 1
    assert push_calls[0]["config_name"] == "offline_grpo_26b_v2"
    assert push_calls[0]["private"] is True

    uploaded_readme = api_calls["upload_file"]["path_or_fileobj"].decode("utf-8")
    assert "| `sft` | `572` | `76` | `648` |" in uploaded_readme
    assert "| `env_grpo` | `828` | `93` | `921` |" in uploaded_readme
    assert "| `offline_grpo` | `458` | `49` | `507` |" in uploaded_readme
    assert "| `offline_grpo_v2` | `370` | `40` | `410` |" in uploaded_readme
    assert "| `offline_grpo_26b_v2` | `3` | `1` | `4` |" in uploaded_readme
    assert "dataset: johmaru/gemma-decompile-halo:offline_grpo_26b_v2" in uploaded_readme


def test_generate_rollouts_prepends_system_prompt_for_env_grpo_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # env_grpo rows store prompt=[{"role": "user", ...}] without SYSTEM_PROMPT.
    env_grpo_row: dict[str, Any] = {
        "func_id": "tr_demo_01",
        "symbol_name": "tr_demo_fn",
        "opt_level": "O2",
        "category": "train_bitwise",
        "prompt": [{"role": "user", "content": "Decompile tr_demo_fn"}],
        "test_harness": '#include "halo_harness.h"\nint main(void){return 0;}',
        "expected_tests": 1,
    }
    msgs = build_rollout_messages(env_grpo_row)
    assert len(msgs) == 2
    assert msgs[0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert msgs[1] == {"role": "user", "content": "Decompile tr_demo_fn"}
    # Original row["prompt"] must not be mutated in place.
    assert len(env_grpo_row["prompt"]) == 1

    # Rows that already include a system message must not get a duplicate.
    with_sys_row = {
        **env_grpo_row,
        "prompt": [
            {"role": "system", "content": "Custom system"},
            {"role": "user", "content": "Decompile tr_demo_fn"},
        ],
    }
    msgs_existing = build_rollout_messages(with_sys_row)
    assert len(msgs_existing) == 2
    assert msgs_existing[0]["content"] == "Custom system"

    # End-to-end check through _sample_single_rollout.
    captured_messages: list[list[dict[str, str]]] = []

    def _fake_chat(
        messages: list[dict[str, str]],
        _config: OpenAIChatConfig,
    ) -> ChatCompletionOutput:
        captured_messages.append(messages)
        return ChatCompletionOutput(
            raw_response_text="```c\n#include <stdint.h>\nint32_t tr_demo_fn(void) { return 0; }\n```",
            prompt_tokens=100,
            completion_tokens=20,
        )

    monkeypatch.setattr("scripts.train_prep.generate_rollouts.call_chat_completion", _fake_chat)
    rec = _sample_single_rollout(
        env_grpo_row,
        role="student",
        sample_index=0,
        chat_config=OpenAIChatConfig(base_url="http://127.0.0.1:8000/v1", model="gemma-4-e4b"),
        verifier=CVerifier(),
    )
    assert rec["api_error"] == ""
    assert rec["finish_reason"] is None
    assert rec["truncated"] is False
    assert len(captured_messages) == 1
    assert captured_messages[0][0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert captured_messages[0][1] == {"role": "user", "content": "Decompile tr_demo_fn"}


def test_generate_rollouts_finish_reason_and_truncation_reward_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    passing_harness = (
        '#include <stdint.h>\n#include "halo_harness.h"\n'
        "extern uint32_t tr_trunc_fn(uint32_t x);\n"
        "int main(int argc, char **argv) {\n"
        "    HALO_TEST_INIT(argc, argv);\n"
        "    HALO_CHECK(tr_trunc_fn(0U) == 7U);\n"
        "    HALO_CHECK(tr_trunc_fn(5U) == 12U);\n"
        "    HALO_TEST_FINISH();\n"
        "}\n"
    )
    row: dict[str, Any] = {
        "func_id": "tr_trunc_01",
        "symbol_name": "tr_trunc_fn",
        "opt_level": "O2",
        "category": "train_core_zero_warn",
        "prompt": [{"role": "user", "content": "Decompile tr_trunc_fn"}],
        "test_harness": passing_harness,
        "expected_tests": 2,
    }
    valid_reply = (
        "Let's analyze the assembly step by step.\n\n"
        "```c\n"
        "#include <stdint.h>\n"
        "uint32_t tr_trunc_fn(uint32_t x) {\n"
        "    return x + 7U;\n"
        "}\n"
        "```\n"
        "Additional commentary cut off at max_tokens..."
    )
    cfg = OpenAIChatConfig(base_url="http://127.0.0.1:8000/v1", model="google/gemma-4-E4B-it")
    verifier = CVerifier()

    # 1. Normal completion ("stop"): scores full 1.0 and persists finish_reason.
    monkeypatch.setattr(
        "scripts.train_prep.generate_rollouts.call_chat_completion",
        lambda _m, _c: ChatCompletionOutput(
            raw_response_text=valid_reply,
            prompt_tokens=120,
            completion_tokens=45,
            finish_reason="stop",
        ),
    )
    rec_stop = _sample_single_rollout(
        row, role="student", sample_index=0, chat_config=cfg, verifier=verifier
    )
    assert rec_stop["finish_reason"] == "stop"
    assert rec_stop["truncated"] is False
    assert rec_stop["reward"] == 1.0
    assert rec_stop["perfect_clean"] is True

    # 2. Truncated completion ("length"): MUST force reward == 0.0 and perfect_clean == False
    # even though extractor found the valid closed ```c ... ``` block earlier in the output.
    monkeypatch.setattr(
        "scripts.train_prep.generate_rollouts.call_chat_completion",
        lambda _m, _c: ChatCompletionOutput(
            raw_response_text=valid_reply,
            prompt_tokens=120,
            completion_tokens=8192,
            finish_reason="length",
        ),
    )
    rec_trunc = _sample_single_rollout(
        row, role="student", sample_index=1, chat_config=cfg, verifier=verifier
    )
    assert rec_trunc["finish_reason"] == "length"
    assert rec_trunc["truncated"] is True
    assert rec_trunc["compiled"] is True
    assert rec_trunc["passed_cases"] == 2
    assert rec_trunc["reward"] == 0.0
    assert rec_trunc["perfect_clean"] is False

    # 3. API error: finish_reason persists as None without crashing.
    def _raise_err(_m: list[dict[str, str]], _c: OpenAIChatConfig) -> ChatCompletionOutput:
        raise RuntimeError("simulated timeout")

    monkeypatch.setattr("scripts.train_prep.generate_rollouts.call_chat_completion", _raise_err)
    rec_err = _sample_single_rollout(
        row, role="student", sample_index=2, chat_config=cfg, verifier=verifier
    )
    assert rec_err["api_error"] == "simulated timeout"
    assert rec_err["finish_reason"] is None
    assert rec_err["truncated"] is False
    assert rec_err["reward"] == 0.0
    assert rec_err["perfect_clean"] is False


def test_generate_rollouts_harness_error_scores_cleanly_without_crashing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Simulate a _Bool ABI mismatch emitting malformed `CASE <nonce> 1 254` to the harness file.
    bad_harness = (
        '#include <stdint.h>\n#include "halo_harness.h"\n'
        "extern uint32_t tr_abi_fn(uint32_t x);\n"
        "int main(int argc, char **argv) {\n"
        "    HALO_TEST_INIT(argc, argv);\n"
        "    uint32_t v = tr_abi_fn(1U);\n"
        '    fprintf(_halo_out, "CASE %s 1 %u\\n", _halo_nonce, (unsigned)v);\n'
        "    HALO_TEST_FINISH();\n"
        "}\n"
    )
    task_row: dict[str, Any] = {
        "func_id": "tr_abi_err_01",
        "symbol_name": "tr_abi_fn",
        "opt_level": "O3",
        "category": "train_state_machine",
        "prompt": [{"role": "user", "content": "Decompile tr_abi_fn"}],
        "test_harness": bad_harness,
        "expected_tests": 1,
    }

    monkeypatch.setattr(
        "scripts.train_prep.generate_rollouts.call_chat_completion",
        lambda _m, _c: ChatCompletionOutput(
            raw_response_text=(
                "Analysis before code.\n"
                "```c\n#include <stdint.h>\n"
                "uint32_t tr_abi_fn(uint32_t x) { return x + 253U; }\n```"
            ),
            prompt_tokens=90,
            completion_tokens=30,
            finish_reason="stop",
        ),
    )
    out_path = tmp_path / "rollouts_student.jsonl"
    recs = collect_student_rollouts(
        [task_row],
        endpoint_spec=EndpointSpec(
            base_url="http://127.0.0.1:8000/v1",
            model="google/gemma-4-E4B-it",
        ),
        output_path=out_path,
        n_samples=2,
        concurrency=2,
        verifier=CVerifier(),
    )
    assert len(recs) == 2
    persisted = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines()]
    assert len(persisted) == 2
    for rec in persisted:
        assert rec["api_error"] == ""
        assert rec["finish_reason"] == "stop"
        assert rec["truncated"] is False
        assert rec["status"] == "harness_error"
        assert rec["compiled"] is True
        assert rec["passed_cases"] == 0
        assert rec["reward"] == pytest.approx(0.40)
        assert rec["perfect_clean"] is False
