"""Build the holdout evaluation JSONL dataset and leak-check manifest."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .build_dataset import build_seed_dataset
from .compile_elf import ELF_TARGET
from .holdout_seeds import EVAL_HOLDOUT_FUNCTIONS
from .manifest import build_manifest, write_manifest


def build_eval_holdout(
    output_path: Path = Path("data/eval_holdout/eval_holdout.jsonl"),
    manifest_path: Path = Path("data/eval_holdout/manifest.json"),
    *,
    opt_levels: Sequence[str] = ("O1", "O2", "O3"),
    ghidra_install_dir: str | Path | None = None,
    llvm_bin: str | Path | None = None,
    keep_binaries_dir: Path | None = None,
    decompile_timeout_s: int = 30,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Compile, strip, disassemble, decompile, and manifest the holdout eval set."""
    records = build_seed_dataset(
        output_path,
        opt_levels=opt_levels,
        seeds=EVAL_HOLDOUT_FUNCTIONS,
        ghidra_install_dir=ghidra_install_dir,
        llvm_bin=llvm_bin,
        keep_binaries_dir=keep_binaries_dir,
        decompile_timeout_s=decompile_timeout_s,
    )
    manifest = build_manifest(
        EVAL_HOLDOUT_FUNCTIONS,
        opt_levels=opt_levels,
        target=ELF_TARGET,
    )
    write_manifest(manifest, manifest_path)
    return records, manifest


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for holdout evaluation set creation."""
    parser = argparse.ArgumentParser(
        prog="offline_prep.build_eval_holdout",
        description="Build the 72-function holdout evaluation JSONL and leak-check manifest.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/eval_holdout/eval_holdout.jsonl"),
        help="Destination JSONL path (default: data/eval_holdout/eval_holdout.jsonl).",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/eval_holdout/manifest.json"),
        help="Destination manifest JSON path (default: data/eval_holdout/manifest.json).",
    )
    parser.add_argument(
        "--opt-levels",
        nargs="+",
        default=["O1", "O2", "O3"],
        choices=("O1", "O2", "O3"),
        help="Optimization levels to build (default: O1 O2 O3).",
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
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for holdout evaluation set generation."""
    args = build_parser().parse_args(argv)
    records, manifest = build_eval_holdout(
        output_path=args.output,
        manifest_path=args.manifest,
        opt_levels=args.opt_levels,
        ghidra_install_dir=args.ghidra_dir,
        llvm_bin=args.llvm_bin,
        keep_binaries_dir=args.keep_binaries_dir,
        decompile_timeout_s=args.timeout,
    )
    print(  # noqa: T201
        f"Wrote {len(records)} holdout records to {args.output} "
        f"and manifest ({manifest['num_functions']} functions) to {args.manifest}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
