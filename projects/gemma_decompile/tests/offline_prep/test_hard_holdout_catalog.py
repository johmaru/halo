"""Validation tests and mechanical difficulty gates for the 24-function hard holdout set."""

from __future__ import annotations

import re
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scripts.offline_prep.compile_elf import ELF_TARGET, compile_seed_to_stripped_elf
from scripts.offline_prep.hard_holdout_seeds import HARD_HOLDOUT_FUNCTIONS
from scripts.offline_prep.holdout_seeds import EVAL_HOLDOUT_FUNCTIONS
from scripts.offline_prep.llvm_tools import resolve_llvm_toolchain
from scripts.offline_prep.manifest import build_manifest, check_holdout_contamination_many
from verifier.models import VerificationTask
from verifier.verifier import CVerifier

_XMM_RE = re.compile(r"\bxmm\d+\b")
_CALL_RE = re.compile(r"\bcall\b")
_INDIRECT_JMP_RE = re.compile(r"\bjmp\s+(?:qword ptr|r[a-z0-9]+)\b")
_FORBIDDEN_C_TYPES_RE = re.compile(r"\b(?:long|ssize_t|__attribute__)\b")


def test_hard_holdout_catalog_structure_and_disjointness() -> None:
    assert len(HARD_HOLDOUT_FUNCTIONS) == 24
    counts = Counter(seed.category for seed in HARD_HOLDOUT_FUNCTIONS)
    assert counts == {
        "hard_struct_layout": 6,
        "hard_simd_vectorized": 6,
        "hard_multi_func_tu": 6,
        "hard_jumptable_fsm": 6,
    }
    assert len({s.func_id for s in HARD_HOLDOUT_FUNCTIONS}) == 24
    assert len({s.symbol_name for s in HARD_HOLDOUT_FUNCTIONS}) == 24

    for seed in HARD_HOLDOUT_FUNCTIONS:
        assert seed.expected_tests >= 6
        assert seed.shared_header == ""
        assert not _FORBIDDEN_C_TYPES_RE.search(seed.reference_c), (
            f"{seed.func_id} uses forbidden long/ssize_t/__attribute__"
        )

    std_manifest = build_manifest(
        EVAL_HOLDOUT_FUNCTIONS, opt_levels=("O1", "O2", "O3"), target=ELF_TARGET
    )
    hard_rows = [
        {
            "func_id": s.func_id,
            "symbol_name": s.symbol_name,
            "reference_c": s.reference_c,
        }
        for s in HARD_HOLDOUT_FUNCTIONS
    ]
    assert check_holdout_contamination_many(hard_rows, [std_manifest]) == []


def test_hard_holdout_all_24_reference_c_score_one() -> None:
    verifier = CVerifier()
    pairs = [
        (
            seed.reference_c,
            VerificationTask(
                func_id=seed.func_id,
                test_harness=seed.test_harness,
                expected_tests=seed.expected_tests,
                shared_header=seed.shared_header,
                opt_level="O2",
            ),
        )
        for seed in HARD_HOLDOUT_FUNCTIONS
    ]
    results = verifier.verify_batch(pairs)
    for res in results:
        assert res.status == "ok", f"{res.func_id}: {res.error_detail}\n{res.compile_stderr}"
        assert res.warning_count == 0, f"{res.func_id} warnings: {res.warnings}"
        assert res.passed_cases == res.total_cases
        assert res.reward == 1.0, f"{res.func_id} reward={res.reward}"


def test_hard_holdout_o3_elfs_and_mechanical_difficulty_gates(tmp_path: Path) -> None:
    toolchain = resolve_llvm_toolchain()
    with ThreadPoolExecutor(max_workers=8) as pool:
        artifacts = list(
            pool.map(
                lambda seed: compile_seed_to_stripped_elf(seed, "O3", tmp_path, toolchain),
                HARD_HOLDOUT_FUNCTIONS,
            )
        )

    assert len(artifacts) == 24
    by_id = {art.func_id: art for art in artifacts}

    for seed in HARD_HOLDOUT_FUNCTIONS:
        art = by_id[seed.func_id]
        assert art.stripped_elf.is_file()
        assert art.start_addr > 0
        assert art.size > 0
        assert art.asm.strip()

        if seed.category == "hard_simd_vectorized":
            assert _XMM_RE.search(art.asm), (
                f"{seed.func_id} did not emit SSE2 xmm instructions at -O3"
            )
        elif seed.category == "hard_multi_func_tu":
            assert len(art.extra_func_addrs) >= 1, (
                f"{seed.func_id} inlined every static helper; expected >=1 surviving helper"
            )
            assert _CALL_RE.search(art.asm), f"{seed.func_id} missing call instruction"
            assert "; Sub-function FUN_" in art.asm
        elif seed.category == "hard_jumptable_fsm":
            assert _INDIRECT_JMP_RE.search(art.asm), (
                f"{seed.func_id} did not emit an indirect jump table jump at -O3:\n"
                f"{art.asm[:1200]}"
            )

    nm_out = subprocess.run(
        [toolchain.nm, str(artifacts[0].stripped_elf)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert artifacts[0].symbol_name not in nm_out.stdout
    assert "_start" not in nm_out.stdout
