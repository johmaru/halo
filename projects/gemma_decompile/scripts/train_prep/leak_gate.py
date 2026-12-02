"""Holdout contamination leak gate (96 functions) and frozen C11 prompt compliance checks."""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from verifier.extractor import strip_c_comments

from scripts.offline_prep.manifest import (
    check_holdout_contamination_many,
    load_manifest,
    normalize_c_for_hash,
    sha256_text,
)

_PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_HOLDOUT_MANIFESTS: tuple[Path, ...] = (
    _PROJECT_ROOT / "reports" / "eval_holdout" / "manifest.json",
    _PROJECT_ROOT / "reports" / "eval_holdout_hard" / "manifest.json",
)

FROZEN_C11_HEADERS: frozenset[str] = frozenset(
    {
        "stdint.h",
        "stddef.h",
        "stdbool.h",
        "limits.h",
        "stdlib.h",
        "string.h",
        "math.h",
    }
)

_WHITESPACE_RE = re.compile(r"\s+")
_FORBIDDEN_LONG_RE = re.compile(r"\blong\b")
_FORBIDDEN_SSIZE_T_RE = re.compile(r"\bssize_t\b")
_SYSTEM_INCLUDE_RE = re.compile(r'^\s*#\s*include\s*<([^>\r\n]+)>', re.MULTILINE)


def alpha_normalize_c(code: str, symbol_name: str | None = None) -> str:
    """Strip comments, canonicalize target function name if given, and collapse whitespace."""
    norm = normalize_c_for_hash(code)
    if symbol_name and symbol_name.strip():
        pattern = re.compile(rf"\b{re.escape(symbol_name.strip())}\b")
        norm = pattern.sub("__TARGET_FUNC__", norm)
    return _WHITESPACE_RE.sub(" ", norm).strip()


def validate_c11_prompt_compliance(code: str) -> list[str]:
    """Validate compliance with the frozen prompt ABI & header rules.

    Checks outside comments and string literals that:
      - ``long``, ``unsigned long``, and ``ssize_t`` do not appear, and
      - every angle-bracket ``#include <...>`` header is in ``FROZEN_C11_HEADERS``.
    """
    violations: list[str] = []
    if not code or not code.strip():
        return ["empty C source"]
    scrubbed, has_unclosed = strip_c_comments(code, blank_string_literals=True)
    if has_unclosed:
        violations.append("unclosed block comment")
    if _FORBIDDEN_LONG_RE.search(scrubbed):
        violations.append("forbidden width-ambiguous type 'long' (use int64_t/uint64_t)")
    if _FORBIDDEN_SSIZE_T_RE.search(scrubbed):
        violations.append("forbidden POSIX type 'ssize_t' (use ptrdiff_t/int64_t)")
    for header in _SYSTEM_INCLUDE_RE.findall(scrubbed):
        clean_header = header.strip().replace("\\", "/")
        if clean_header not in FROZEN_C11_HEADERS:
            violations.append(
                f"disallowed header <{clean_header}> (allowed: {sorted(FROZEN_C11_HEADERS)})"
            )
    return violations


def _load_holdout_alpha_hashes() -> set[str]:
    """Compute alpha-normalized hashes across all 72 standard + 24 hard holdout seeds."""
    alpha_hashes: set[str] = set()
    try:
        from scripts.offline_prep.hard_holdout_seeds import HARD_HOLDOUT_FUNCTIONS  # noqa: PLC0415
        from scripts.offline_prep.holdout_seeds import EVAL_HOLDOUT_FUNCTIONS  # noqa: PLC0415
    except ImportError:
        return alpha_hashes

    for seed in (*EVAL_HOLDOUT_FUNCTIONS, *HARD_HOLDOUT_FUNCTIONS):
        alpha_hashes.add(sha256_text(alpha_normalize_c(seed.reference_c, seed.symbol_name)))
    return alpha_hashes


class HoldoutLeakGate:
    """Enforce zero overlap against standard (72) and hard (24) holdout benchmarks."""

    def __init__(
        self,
        manifest_paths: Sequence[Path] = DEFAULT_HOLDOUT_MANIFESTS,
        *,
        include_catalog_alpha_hashes: bool = True,
    ) -> None:
        self.manifest_paths = tuple(manifest_paths)
        self.manifests: list[dict[str, Any]] = []
        for path in self.manifest_paths:
            if not path.is_file():
                raise FileNotFoundError(f"Holdout manifest not found: {path}")
            self.manifests.append(load_manifest(path))
        self.total_holdout_functions = sum(len(m.get("entries", [])) for m in self.manifests)
        self.holdout_alpha_hashes: set[str] = (
            _load_holdout_alpha_hashes() if include_catalog_alpha_hashes else set()
        )

    def check_rows(
        self,
        candidate_rows: Iterable[Mapping[str, Any]],
        *,
        check_internal_dups: bool = True,
    ) -> list[str]:
        """Return all holdout contamination or internal duplicate findings (empty == clean)."""
        rows = list(candidate_rows)
        findings = check_holdout_contamination_many(rows, self.manifests)

        seen_ids: set[str] = set()
        seen_symbols: set[str] = set()
        seen_norm: set[str] = set()
        seen_alpha: set[str] = set()

        for idx, row in enumerate(rows):
            func_id = row.get("func_id")
            symbol = row.get("symbol_name")
            code = row.get("reference_c") or row.get("code") or ""

            if isinstance(code, str) and code.strip():
                alpha_h = sha256_text(
                    alpha_normalize_c(code, symbol if isinstance(symbol, str) else None)
                )
                if alpha_h in self.holdout_alpha_hashes:
                    findings.append(
                        f"[alpha_hash] row[{idx}]: renamed/alpha-normalized code matches holdout"
                    )
                if check_internal_dups:
                    norm_h = sha256_text(normalize_c_for_hash(code))
                    if norm_h in seen_norm:
                        findings.append(f"[internal] row[{idx}]: duplicate normalized reference_c")
                    if alpha_h in seen_alpha:
                        findings.append(f"[internal] row[{idx}]: duplicate alpha-normalized code")
                    seen_norm.add(norm_h)
                    seen_alpha.add(alpha_h)

            if check_internal_dups:
                if isinstance(func_id, str) and func_id:
                    if func_id in seen_ids:
                        findings.append(f"[internal] row[{idx}]: duplicate func_id={func_id!r}")
                    seen_ids.add(func_id)
                if isinstance(symbol, str) and symbol:
                    if symbol in seen_symbols:
                        findings.append(f"[internal] row[{idx}]: duplicate symbol_name={symbol!r}")
                    seen_symbols.add(symbol)

        return findings


def assert_no_holdout_leaks(
    candidate_rows: Iterable[Mapping[str, Any]],
    manifest_paths: Sequence[Path] = DEFAULT_HOLDOUT_MANIFESTS,
    *,
    check_internal_dups: bool = True,
) -> HoldoutLeakGate:
    """Validate rows against holdout manifests and raise ``RuntimeError`` on any match."""
    gate = HoldoutLeakGate(manifest_paths)
    findings = gate.check_rows(candidate_rows, check_internal_dups=check_internal_dups)
    if findings:
        preview = "\n  ".join(findings[:20])
        suffix = f"\n  ... (+{len(findings) - 20} more)" if len(findings) > 20 else ""
        raise RuntimeError(
            f"Leak gate failed with {len(findings)} finding(s) across "
            f"{gate.total_holdout_functions} holdout functions:\n  {preview}{suffix}"
        )
    return gate


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for standalone JSONL leak auditing."""
    parser = argparse.ArgumentParser(
        prog="train_prep.leak_gate",
        description="Audit candidate training seeds or tasks against the 96 holdout functions.",
    )
    parser.add_argument("--input", type=Path, required=True, help="Input JSONL file to check.")
    parser.add_argument(
        "--manifests",
        type=Path,
        nargs="+",
        default=list(DEFAULT_HOLDOUT_MANIFESTS),
        help="Holdout manifest paths to audit against.",
    )
    parser.add_argument(
        "--allow-internal-dups",
        action="store_true",
        help="Allow repeated func_id/symbol rows (e.g. O1/O2/O3 expansions in task JSONLs).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for holdout leak verification."""
    args = build_parser().parse_args(argv)
    rows: list[dict[str, Any]] = []
    with args.input.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    gate = assert_no_holdout_leaks(
        rows,
        manifest_paths=args.manifests,
        check_internal_dups=not args.allow_internal_dups,
    )
    print(  # noqa: T201
        f"Leak gate PASSED: {len(rows)} rows clean against "
        f"{gate.total_holdout_functions} holdout functions."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
