"""End-to-end offline prep test: ELF -> strip -> objdump + PyGhidra -> CVerifier."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from scripts.offline_prep.build_dataset import build_seed_dataset
from scripts.offline_prep.seed_catalog import SEED_FUNCTIONS
from verifier.models import VerificationTask
from verifier.verifier import CVerifier

_REQUIRED_KEYS = {
    "func_id",
    "symbol_name",
    "category",
    "opt_level",
    "target",
    "address",
    "size",
    "signature",
    "shared_header",
    "asm",
    "ghidra_pseudo_c",
    "reference_c",
    "test_harness",
    "expected_tests",
}


def test_offline_prep_end_to_end_with_verifier(tmp_path: Path) -> None:
    if not os.environ.get("GHIDRA_INSTALL_DIR"):
        pytest.skip("GHIDRA_INSTALL_DIR is not set")

    out_jsonl = tmp_path / "seed_dataset.jsonl"
    records = build_seed_dataset(
        out_jsonl,
        opt_levels=("O1", "O2", "O3"),
    )

    expected_count = len(SEED_FUNCTIONS) * 3
    assert len(records) == expected_count
    assert out_jsonl.is_file()

    loaded_rows = [
        json.loads(line)
        for line in out_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(loaded_rows) == expected_count

    ref_pairs: list[tuple[str, VerificationTask]] = []
    ghidra_pairs: list[tuple[str, VerificationTask]] = []

    for row in loaded_rows:
        assert _REQUIRED_KEYS.issubset(row.keys())
        assert row["target"] == "x86_64-unknown-linux-gnu"
        assert row["asm"].strip()
        assert row["ghidra_pseudo_c"].strip()
        assert row["symbol_name"] not in row["ghidra_pseudo_c"]
        assert "FUN_" in row["ghidra_pseudo_c"]

        task = VerificationTask(
            func_id=row["func_id"],
            test_harness=row["test_harness"],
            expected_tests=int(row["expected_tests"]),
            shared_header=row["shared_header"],
            opt_level=row["opt_level"],
        )
        ref_pairs.append((row["reference_c"], task))
        ghidra_pairs.append((row["ghidra_pseudo_c"], task))

    verifier = CVerifier()
    ref_results = verifier.verify_batch(ref_pairs)
    for row, res in zip(loaded_rows, ref_results, strict=True):
        assert res.status == "ok", f"{row['func_id']} ({row['opt_level']}): {res.error_detail}"
        assert res.warning_count == 0
        assert res.passed_cases == res.total_cases
        assert res.reward == 1.0

    ghidra_results = verifier.verify_batch(ghidra_pairs)
    for _row, res in zip(loaded_rows, ghidra_results, strict=True):
        if res.compiled:
            assert len(res.ghidra_artifacts) > 0
            assert res.reward < 1.0
        else:
            assert res.reward == 0.0
