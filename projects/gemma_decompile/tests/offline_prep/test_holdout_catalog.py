"""Validation tests for the 72-function holdout evaluation catalog and ELF compilation."""

from __future__ import annotations

import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scripts.offline_prep.compile_elf import compile_seed_to_stripped_elf
from scripts.offline_prep.holdout_seeds import EVAL_HOLDOUT_FUNCTIONS
from scripts.offline_prep.llvm_tools import resolve_llvm_toolchain
from verifier.models import VerificationTask
from verifier.verifier import CVerifier


def test_holdout_catalog_structure() -> None:
    assert len(EVAL_HOLDOUT_FUNCTIONS) == 72
    counts = Counter(seed.category for seed in EVAL_HOLDOUT_FUNCTIONS)
    assert counts == {
        "bitwise": 12,
        "hash_checksum": 12,
        "array_pointer": 12,
        "struct_layout": 12,
        "state_machine": 12,
        "control_arithmetic": 12,
    }
    assert len({s.func_id for s in EVAL_HOLDOUT_FUNCTIONS}) == 72
    assert len({s.symbol_name for s in EVAL_HOLDOUT_FUNCTIONS}) == 72
    for seed in EVAL_HOLDOUT_FUNCTIONS:
        assert seed.expected_tests >= 5
        if seed.category == "struct_layout":
            assert seed.shared_header == ""


def test_holdout_all_216_elfs_compile_and_strip_cleanly(tmp_path: Path) -> None:
    toolchain = resolve_llvm_toolchain()
    jobs = [(seed, opt) for seed in EVAL_HOLDOUT_FUNCTIONS for opt in ("O1", "O2", "O3")]

    with ThreadPoolExecutor(max_workers=8) as pool:
        artifacts = list(
            pool.map(
                lambda pair: compile_seed_to_stripped_elf(
                    pair[0], pair[1], tmp_path, toolchain
                ),
                jobs,
            )
        )

    assert len(artifacts) == 216
    for art in artifacts:
        assert art.stripped_elf.is_file()
        assert art.start_addr > 0
        assert art.size > 0
        assert art.asm.strip()
        assert "file format" not in art.asm

    # Spot-check stripped symbol absence across categories.
    for art in artifacts[::17]:
        nm_out = subprocess.run(
            [toolchain.nm, str(art.stripped_elf)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert art.symbol_name not in nm_out.stdout
        assert "_start" not in nm_out.stdout


def test_holdout_all_72_reference_c_score_one() -> None:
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
        for seed in EVAL_HOLDOUT_FUNCTIONS
    ]
    results = verifier.verify_batch(pairs)
    for res in results:
        assert res.status == "ok", f"{res.func_id}: {res.error_detail}\n{res.compile_stderr}"
        assert res.warning_count == 0, f"{res.func_id} warnings: {res.warnings}"
        assert res.passed_cases == res.total_cases
        assert res.reward == 1.0, f"{res.func_id} reward={res.reward}"
