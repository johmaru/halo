"""Holdout manifest generation and dataset contamination checks."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from verifier.extractor import strip_c_comments

from .seed_catalog import SeedFunction

_WHITESPACE_RE = re.compile(r"\s+")


def normalize_c_for_hash(code: str) -> str:
    """Strip C comments and collapse whitespace for duplicate-code leak detection."""
    stripped, _ = strip_c_comments(code, blank_string_literals=False)
    return _WHITESPACE_RE.sub(" ", stripped).strip()


def sha256_text(text: str) -> str:
    """Return lowercase hexadecimal SHA-256 digest of UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_manifest(
    seeds: Sequence[SeedFunction],
    *,
    opt_levels: Sequence[str],
    target: str,
    split: str = "eval_holdout",
) -> dict[str, Any]:
    """Build a deterministic leak-check manifest describing all holdout seed functions."""
    entries: list[dict[str, str]] = []
    for seed in sorted(seeds, key=lambda s: s.func_id):
        entries.append(
            {
                "func_id": seed.func_id,
                "symbol_name": seed.symbol_name,
                "category": seed.category,
                "raw_sha256": sha256_text(seed.reference_c),
                "normalized_sha256": sha256_text(normalize_c_for_hash(seed.reference_c)),
            }
        )
    return {
        "version": 1,
        "split": split,
        "target": target,
        "opt_levels": list(opt_levels),
        "num_functions": len(entries),
        "num_samples": len(entries) * len(opt_levels),
        "entries": entries,
    }


def write_manifest(manifest: Mapping[str, Any], path: Path) -> None:
    """Atomically write the manifest JSON file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def load_manifest(path: Path) -> dict[str, Any]:
    """Load a JSON holdout manifest from disk."""
    return json.loads(path.read_text(encoding="utf-8"))


def check_holdout_contamination(
    candidate_rows: Iterable[Mapping[str, Any]],
    manifest: Mapping[str, Any],
) -> list[str]:
    """Detect any ID, symbol, or reference-code overlap against a holdout manifest."""
    entries = manifest.get("entries", [])
    holdout_ids = {e["func_id"] for e in entries}
    holdout_symbols = {e["symbol_name"] for e in entries}
    holdout_raw_hashes = {e["raw_sha256"] for e in entries}
    holdout_norm_hashes = {e["normalized_sha256"] for e in entries}

    findings: list[str] = []
    for idx, row in enumerate(candidate_rows):
        func_id = row.get("func_id")
        symbol = row.get("symbol_name")
        code = row.get("reference_c") or row.get("code") or ""

        if isinstance(func_id, str) and func_id in holdout_ids:
            findings.append(f"row[{idx}]: func_id={func_id!r} collides with holdout")
        if isinstance(symbol, str) and symbol in holdout_symbols:
            findings.append(f"row[{idx}]: symbol_name={symbol!r} collides with holdout")
        if isinstance(code, str) and code.strip():
            raw_h = sha256_text(code)
            norm_h = sha256_text(normalize_c_for_hash(code))
            if raw_h in holdout_raw_hashes:
                findings.append(f"row[{idx}]: exact reference_c hash matches holdout")
            elif norm_h in holdout_norm_hashes:
                findings.append(
                    f"row[{idx}]: normalized reference_c hash matches holdout"
                )
    return findings


def check_holdout_contamination_many(
    candidate_rows: Iterable[Mapping[str, Any]],
    manifests: Sequence[Mapping[str, Any]],
) -> list[str]:
    """Detect holdout overlaps across multiple manifests (e.g. standard + hard splits)."""
    rows_snapshot = list(candidate_rows)
    all_findings: list[str] = []
    for manifest in manifests:
        split = str(manifest.get("split", "holdout"))
        for item in check_holdout_contamination(rows_snapshot, manifest):
            all_findings.append(f"[{split}] {item}")
    return all_findings
