"""Unit and integration tests for individual x86_64 ELF compilation, stripping, and objdump."""

from __future__ import annotations

import subprocess
from pathlib import Path

from scripts.offline_prep.compile_elf import compile_seed_to_stripped_elf
from scripts.offline_prep.llvm_tools import resolve_llvm_toolchain
from scripts.offline_prep.seed_catalog import SEED_FUNCTIONS
from verifier.models import VerificationTask
from verifier.verifier import CVerifier


def test_compile_all_seeds_to_individual_stripped_elfs(tmp_path: Path) -> None:
    toolchain = resolve_llvm_toolchain()
    assert len(SEED_FUNCTIONS) == 8

    artifacts = []
    for seed in SEED_FUNCTIONS:
        for opt in ("O1", "O2", "O3"):
            art = compile_seed_to_stripped_elf(seed, opt, tmp_path, toolchain)
            artifacts.append(art)

            assert art.unstripped_elf.is_file()
            assert art.stripped_elf.is_file()
            assert art.start_addr > 0
            assert art.size > 0
            assert art.asm.strip()
            assert "file format" not in art.asm
            assert str(tmp_path) not in art.asm
            assert "Disassembly of section .text:" in art.asm

            # Verify stripped ELF no longer contains any symbol table entry for the function.
            nm_stripped = subprocess.run(
                [toolchain.nm, str(art.stripped_elf)],
                capture_output=True,
                text=True,
                check=False,
            )
            assert seed.symbol_name not in nm_stripped.stdout
            assert "_start" not in nm_stripped.stdout

    assert len(artifacts) == 24


def test_all_seed_references_pass_verifier(tmp_path: Path) -> None:
    del tmp_path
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
        for seed in SEED_FUNCTIONS
    ]
    results = verifier.verify_batch(pairs)
    for res in results:
        assert res.status == "ok", f"{res.func_id}: {res.error_detail}"
        assert res.warning_count == 0, f"{res.func_id} warnings: {res.warnings}"
        assert res.reward == 1.0, f"{res.func_id} reward={res.reward}"
