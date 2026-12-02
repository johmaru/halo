"""Compile verified training seeds to O1/O2/O3 ELFs and extract asm + PyGhidra pseudo-C."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from prompts.decompile import build_user_prompt

from scripts.eval_baseline.evaluate import load_jsonl_dataset
from scripts.offline_prep.build_dataset import build_seed_dataset
from scripts.offline_prep.compile_elf import ELF_TARGET
from scripts.offline_prep.manifest import build_manifest, write_manifest
from scripts.offline_prep.seed_catalog import SeedFunction

from .categories import INDIRECT_JMP_RE
from .leak_gate import DEFAULT_HOLDOUT_MANIFESTS, assert_no_holdout_leaks

_JUMPTABLE_WARNING = "Could not recover jumptable"


def _atomic_write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    os.replace(tmp, path)


def _prune_rejected_seeds_and_manifest(
    *,
    seeds_path: Path,
    raw_rows: Sequence[dict[str, Any]],
    dropped_fids: set[str],
    rejected_output_path: Path | None,
    opt_levels: tuple[str, ...],
) -> None:
    """Remove unrecoverable jump-table seeds from ``seeds_path`` and archive them."""
    kept_rows = [r for r in raw_rows if str(r["func_id"]) not in dropped_fids]
    dropped_rows = [r for r in raw_rows if str(r["func_id"]) in dropped_fids]
    _atomic_write_jsonl(seeds_path, kept_rows)

    if rejected_output_path is not None and dropped_rows:
        existing_rej: dict[str, dict[str, Any]] = {}
        if rejected_output_path.is_file():
            for rec in load_jsonl_dataset(rejected_output_path):
                existing_rej[str(rec["func_id"])] = rec
        for rec in dropped_rows:
            existing_rej[str(rec["func_id"])] = rec
        merged_rej = [existing_rej[k] for k in sorted(existing_rej)]
        _atomic_write_jsonl(rejected_output_path, merged_rej)

    manifest_path = seeds_path.parent / "manifest.json"
    if manifest_path.is_file():
        prev_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest_opts = tuple(prev_manifest.get("opt_levels") or opt_levels)
        seed_objs = [
            SeedFunction(
                func_id=str(r["func_id"]),
                symbol_name=str(r["symbol_name"]),
                category=str(r["category"]),
                signature=str(r["signature"]),
                reference_c=str(r["reference_c"]),
                test_harness=str(r["test_harness"]),
                expected_tests=int(r["expected_tests"]),
                shared_header=str(r.get("shared_header") or ""),
            )
            for r in kept_rows
        ]
        manifest = build_manifest(
            seed_objs,
            opt_levels=manifest_opts,
            target=ELF_TARGET,
            split="train",
        )
        if prev_manifest.get("teacher_model"):
            manifest["teacher_model"] = prev_manifest["teacher_model"]
        write_manifest(manifest, manifest_path)


def load_verified_seeds(seeds_path: Path) -> tuple[list[SeedFunction], list[dict[str, Any]]]:
    """Load verified ``SeedFunction`` objects and raw metadata rows from JSONL."""
    seeds: list[SeedFunction] = []
    raw_rows: list[dict[str, Any]] = []
    with seeds_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            raw_rows.append(row)
            seeds.append(
                SeedFunction(
                    func_id=str(row["func_id"]),
                    symbol_name=str(row["symbol_name"]),
                    category=str(row["category"]),
                    signature=str(row["signature"]),
                    reference_c=str(row["reference_c"]),
                    test_harness=str(row["test_harness"]),
                    expected_tests=int(row["expected_tests"]),
                    shared_header=str(row.get("shared_header") or ""),
                )
            )
    if not seeds:
        raise ValueError(f"No verified seeds found in {seeds_path}")
    return seeds, raw_rows


def summarize_prompt_lengths(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Report character length distribution and rough token estimates across extracted tasks."""
    char_lens: list[int] = []
    for row in records:
        user_text = build_user_prompt(
            symbol_name=str(row["symbol_name"]),
            asm=str(row["asm"]),
            ghidra_pseudo_c=str(row["ghidra_pseudo_c"]),
        )
        char_lens.append(len(user_text))
    char_lens.sort()
    n = len(char_lens)
    max_chars = char_lens[-1] if n else 0
    p95_chars = char_lens[min(n - 1, int(0.95 * n))] if n else 0
    return {
        "num_tasks": n,
        "max_user_chars": max_chars,
        "p95_user_chars": p95_chars,
        # Rough conservative upper-bound estimate (~3 chars/token + ~260 system tokens).
        "estimated_max_prompt_tokens": (max_chars // 3) + 260,
    }


def build_train_tasks(
    seeds_path: Path,
    output_path: Path,
    *,
    opt_levels: Sequence[str] = ("O1", "O2", "O3"),
    manifest_paths: Sequence[Path] = DEFAULT_HOLDOUT_MANIFESTS,
    ghidra_install_dir: str | Path | None = None,
    llvm_bin: str | Path | None = None,
    keep_binaries_dir: Path | None = None,
    decompile_timeout_s: int = 30,
    resume: bool = False,
    drop_unrecoverable_jumptables: bool = False,
    prune_seeds: bool = False,
    rejected_output_path: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Leak-check seeds and extract ``(asm, ghidra_pseudo_c)`` decompilation tasks."""
    if prune_seeds and not drop_unrecoverable_jumptables:
        raise ValueError("prune_seeds=True requires drop_unrecoverable_jumptables=True")
    seeds, raw_rows = load_verified_seeds(seeds_path)
    gate = assert_no_holdout_leaks(
        raw_rows,
        manifest_paths=manifest_paths,
        check_internal_dups=True,
    )
    teacher_by_id = {
        str(row["func_id"]): str(row.get("teacher_model", ""))
        for row in raw_rows
        if row.get("teacher_model")
    }

    existing_records: list[dict[str, Any]] = []
    if resume and output_path.is_file():
        existing_records = load_jsonl_dataset(output_path)

    existing_by_key: dict[tuple[str, str], dict[str, Any]] = {
        (str(r["func_id"]), str(r.get("opt_level", ""))): r for r in existing_records
    }
    needed_opts = tuple(str(o) for o in opt_levels)
    missing_by_opt: dict[str, list[SeedFunction]] = {}
    for opt in needed_opts:
        missing_seeds = [s for s in seeds if (s.func_id, opt) not in existing_by_key]
        if missing_seeds:
            missing_by_opt[opt] = missing_seeds

    new_records: list[dict[str, Any]] = []
    if not existing_by_key:
        new_records = build_seed_dataset(
            output_path,
            opt_levels=needed_opts,
            seeds=seeds,
            ghidra_install_dir=ghidra_install_dir,
            llvm_bin=llvm_bin,
            keep_binaries_dir=keep_binaries_dir,
            decompile_timeout_s=decompile_timeout_s,
        )
    elif missing_by_opt:
        with tempfile.TemporaryDirectory(prefix="halo_train_tasks_inc_") as tmp:
            tmp_dir = Path(tmp)
            for idx, (opt, sub_seeds) in enumerate(missing_by_opt.items()):
                part_path = tmp_dir / f"part_{idx}_{opt}.jsonl"
                part = build_seed_dataset(
                    part_path,
                    opt_levels=(opt,),
                    seeds=sub_seeds,
                    ghidra_install_dir=ghidra_install_dir,
                    llvm_bin=llvm_bin,
                    keep_binaries_dir=keep_binaries_dir,
                    decompile_timeout_s=decompile_timeout_s,
                )
                new_records.extend(part)

    merged_map = dict(existing_by_key)
    for row in new_records:
        merged_map[(str(row["func_id"]), str(row.get("opt_level", "")))] = row

    seed_id_set = {s.func_id for s in seeds}
    opt_set = set(needed_opts)
    records = [
        row
        for (fid, opt), row in merged_map.items()
        if fid in seed_id_set and opt in opt_set
    ]
    for row in records:
        model = teacher_by_id.get(str(row["func_id"]))
        if model:
            row["teacher_model"] = model

    broken_fids = sorted(
        {
            str(r["func_id"])
            for r in records
            if _JUMPTABLE_WARNING in str(r.get("ghidra_pseudo_c", ""))
        }
    )
    dropped_fids: list[str] = []
    if drop_unrecoverable_jumptables and broken_fids:
        broken_set = set(broken_fids)
        dropped_fids = broken_fids
        records = [r for r in records if str(r["func_id"]) not in broken_set]
        if prune_seeds:
            _prune_rejected_seeds_and_manifest(
                seeds_path=seeds_path,
                raw_rows=raw_rows,
                dropped_fids=broken_set,
                rejected_output_path=rejected_output_path,
                opt_levels=needed_opts,
            )

    records.sort(key=lambda r: (str(r["func_id"]), str(r.get("opt_level", ""))))
    _atomic_write_jsonl(output_path, records)

    stats = summarize_prompt_lengths(records)
    stats["holdout_functions_checked"] = gate.total_holdout_functions
    stats["newly_extracted_tasks"] = len(new_records)
    stats["dropped_unrecoverable_jumptable_func_ids"] = dropped_fids
    stats["indirect_jmp_tasks_kept"] = sum(
        1 for r in records if INDIRECT_JMP_RE.search(str(r.get("asm", "")))
    )
    stats["ghidra_jumptable_warnings"] = sum(
        1 for r in records if _JUMPTABLE_WARNING in str(r.get("ghidra_pseudo_c", ""))
    )
    return records, stats


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for training task extraction."""
    parser = argparse.ArgumentParser(
        prog="train_prep.build_train_tasks",
        description=(
            "Audit verified training seeds against the 96 holdout functions and extract "
            "O1/O2/O3 objdump + PyGhidra decompilation tasks."
        ),
    )
    parser.add_argument(
        "--seeds",
        type=Path,
        default=Path("data/train/seeds_verified.jsonl"),
        help="Input verified seeds JSONL (default: data/train/seeds_verified.jsonl).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/train/decompile_tasks.jsonl"),
        help="Destination decompile tasks JSONL (default: data/train/decompile_tasks.jsonl).",
    )
    parser.add_argument(
        "--opt-levels",
        nargs="+",
        default=["O1", "O2", "O3"],
        choices=("O1", "O2", "O3"),
        help="Optimization levels to extract (default: O1 O2 O3).",
    )
    parser.add_argument(
        "--manifests",
        type=Path,
        nargs="+",
        default=list(DEFAULT_HOLDOUT_MANIFESTS),
        help="Holdout manifests to verify zero leakage against.",
    )
    parser.add_argument(
        "--ghidra-dir",
        type=Path,
        default=None,
        help="Ghidra installation directory (defaults to GHIDRA_INSTALL_DIR).",
    )
    parser.add_argument(
        "--llvm-bin",
        type=Path,
        default=None,
        help="Optional directory containing LLVM tools.",
    )
    parser.add_argument(
        "--keep-binaries-dir",
        type=Path,
        default=None,
        help="Optional directory to retain compiled unstripped and stripped ELFs.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=30,
        help="Per-function Ghidra decompile timeout in seconds (default: 30).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse already extracted (func_id, opt_level) rows in --output.",
    )
    parser.add_argument(
        "--drop-unrecoverable-jumptables",
        action="store_true",
        help=(
            "Drop functions whose Ghidra output contains 'Could not recover jumptable' "
            "while retaining recoverable indirect-jump switches."
        ),
    )
    parser.add_argument(
        "--prune-seeds",
        action="store_true",
        help="When dropping unrecoverable jumptables, prune those func_ids from --seeds/manifest.",
    )
    parser.add_argument(
        "--rejected-output",
        type=Path,
        default=None,
        help="Optional JSONL to archive pruned unrecoverable jumptable seeds.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for training task extraction."""
    args = build_parser().parse_args(argv)
    records, stats = build_train_tasks(
        seeds_path=args.seeds,
        output_path=args.output,
        opt_levels=args.opt_levels,
        manifest_paths=args.manifests,
        ghidra_install_dir=args.ghidra_dir,
        llvm_bin=args.llvm_bin,
        keep_binaries_dir=args.keep_binaries_dir,
        decompile_timeout_s=args.timeout,
        resume=args.resume,
        drop_unrecoverable_jumptables=args.drop_unrecoverable_jumptables,
        prune_seeds=args.prune_seeds,
        rejected_output_path=args.rejected_output,
    )
    dropped = len(stats["dropped_unrecoverable_jumptable_func_ids"])
    print(  # noqa: T201
        f"Wrote {len(records)} training tasks to {args.output} "
        f"(holdout checked={stats['holdout_functions_checked']}, "
        f"est_max_prompt_tokens={stats['estimated_max_prompt_tokens']}, "
        f"indirect_jmp_kept={stats['indirect_jmp_tasks_kept']}, "
        f"dropped_jumptable_funcs={dropped}, "
        f"ghidra_jumptable_warnings={stats['ghidra_jumptable_warnings']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
