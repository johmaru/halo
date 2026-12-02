"""Unit tests for shared decompilation prompts and holdout leak-check manifest."""

from __future__ import annotations

from pathlib import Path

from prompts.decompile import SYSTEM_PROMPT, build_decompile_messages, build_user_prompt
from scripts.offline_prep.compile_elf import ELF_TARGET
from scripts.offline_prep.holdout_seeds import EVAL_HOLDOUT_FUNCTIONS
from scripts.offline_prep.manifest import (
    build_manifest,
    check_holdout_contamination,
    check_holdout_contamination_many,
    load_manifest,
    normalize_c_for_hash,
    write_manifest,
)


def test_system_prompt_enforces_portable_fixed_width_c11_rules() -> None:
    for required in (
        "Never use `long`, `unsigned long`, or `ssize_t`",
        "int64_t",
        "uint64_t",
        "ptrdiff_t",
        "uintptr_t",
        "<sys/types.h>",
        "<unistd.h>",
        "`static` helper functions",
    ):
        assert required in SYSTEM_PROMPT


def test_build_decompile_messages_exposes_only_symbol_asm_and_ghidra() -> None:
    msgs = build_decompile_messages(
        symbol_name="bw_rotl32_mix",
        asm="201120: rol edi, cl\n201122: ret",
        ghidra_pseudo_c="undefined4 FUN_00201120(uint param_1) { return param_1; }",
    )
    assert len(msgs) == 2
    assert msgs[0] == {"role": "system", "content": SYSTEM_PROMPT}
    user_text = msgs[1]["content"]
    assert "bw_rotl32_mix" in user_text
    assert "rol edi, cl" in user_text
    assert "FUN_00201120" in user_text
    assert "uint32_t bw_rotl32_mix" not in user_text


def test_build_user_prompt_rejects_blank_symbol() -> None:
    try:
        build_user_prompt(symbol_name="  ", asm="ret", ghidra_pseudo_c="void f(void){}")
    except ValueError as exc:
        assert "symbol_name" in str(exc)
    else:
        raise AssertionError("Expected ValueError for blank symbol_name")


def test_manifest_serialization_and_leak_detection(tmp_path: Path) -> None:
    manifest = build_manifest(
        EVAL_HOLDOUT_FUNCTIONS,
        opt_levels=("O1", "O2", "O3"),
        target=ELF_TARGET,
    )
    assert manifest["num_functions"] == 72
    assert manifest["num_samples"] == 216

    manifest_path = tmp_path / "manifest.json"
    write_manifest(manifest, manifest_path)
    loaded = load_manifest(manifest_path)
    assert loaded == manifest

    sample_seed = EVAL_HOLDOUT_FUNCTIONS[0]
    commented_clone = "// copied with different spacing\n" + sample_seed.reference_c.replace(
        "    ", "  "
    )
    assert normalize_c_for_hash(commented_clone) == normalize_c_for_hash(
        sample_seed.reference_c
    )

    leaks = check_holdout_contamination(
        [
            {
                "func_id": sample_seed.func_id,
                "symbol_name": "safe_other_sym",
                "reference_c": "int safe_other_sym(void) { return 1; }",
            },
            {
                "func_id": "train_001",
                "symbol_name": sample_seed.symbol_name,
                "reference_c": "int train_001(void) { return 2; }",
            },
            {
                "func_id": "train_002",
                "symbol_name": "train_002",
                "reference_c": commented_clone,
            },
            {
                "func_id": "train_clean",
                "symbol_name": "train_clean",
                "reference_c": "int train_clean(int a, int b) { return a * 3 + b; }",
            },
        ],
        loaded,
    )
    assert len(leaks) == 3
    assert any("func_id=" in item for item in leaks)
    assert any("symbol_name=" in item for item in leaks)
    assert any("normalized reference_c hash" in item for item in leaks)

    # Multi-manifest leak checking works across standard + hard manifests without mutation.
    many_leaks = check_holdout_contamination_many(
        (
            {
                "func_id": "train_clean_only",
                "symbol_name": "train_clean_only",
                "reference_c": commented_clone,
            },
        ),
        [loaded, {**loaded, "split": "eval_holdout_hard"}],
    )
    assert len(many_leaks) == 2
    assert any(item.startswith("[eval_holdout]") for item in many_leaks)
    assert any(item.startswith("[eval_holdout_hard]") for item in many_leaks)
