"""Build the 24-function hard holdout evaluation JSONL dataset and manifest."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .build_dataset import build_seed_dataset
from .compile_elf import ELF_TARGET
from .hard_holdout_seeds import HARD_HOLDOUT_FUNCTIONS
from .manifest import build_manifest, write_manifest


def build_hard_holdout(
    output_path: Path = Path("data/eval_holdout_hard/eval_holdout_hard.jsonl"),
    manifest_path: Path = Path("data/eval_holdout_hard/manifest.json"),
    *,
    opt_levels: Sequence[str] = ("O3",),
    ghidra_install_dir: str | Path | None = None,
    llvm_bin: str | Path | None = None,
    keep_binaries_dir: Path | None = None,
    decompile_timeout_s: int = 30,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Compile, strip, disassemble, decompile, and manifest the hard holdout eval set."""
    records = build_seed_dataset(
        output_path,
        opt_levels=opt_levels,
        seeds=HARD_HOLDOUT_FUNCTIONS,
        ghidra_install_dir=ghidra_install_dir,
        llvm_bin=llvm_bin,
        keep_binaries_dir=keep_binaries_dir,
        decompile_timeout_s=decompile_timeout_s,
    )
    manifest = build_manifest(
        HARD_HOLDOUT_FUNCTIONS,
        opt_levels=opt_levels,
        target=ELF_TARGET,
        split="eval_holdout_hard",
    )
    write_manifest(manifest, manifest_path)
    return records, manifest


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for hard holdout evaluation set creation."""
    parser = argparse.ArgumentParser(
        prog="offline_prep.build_hard_holdout",
        description="Build the 24-function hard holdout JSONL dataset and manifest.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/eval_holdout_hard/eval_holdout_hard.jsonl"),
        help="Destination JSONL path (default: data/eval_holdout_hard/eval_holdout_hard.jsonl).",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/eval_holdout_hard/manifest.json"),
        help="Destination manifest JSON path (default: data/eval_holdout_hard/manifest.json).",
    )
    parser.add_argument(
        "--opt-levels",
        nargs="+",
        default=["O3"],
        choices=("O1", "O2", "O3"),
        help="Optimization levels to build (default: O3).",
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
    """CLI entrypoint for hard holdout evaluation set generation."""
    args = build_parser().parse_args(argv)
    records, manifest = build_hard_holdout(
        output_path=args.output,
        manifest_path=args.manifest,
        opt_levels=args.opt_levels,
        ghidra_install_dir=args.ghidra_dir,
        llvm_bin=args.llvm_bin,
        keep_binaries_dir=args.keep_binaries_dir,
        decompile_timeout_s=args.timeout,
    )
    print(  # noqa: T201
        f"Wrote {len(records)} hard holdout records to {args.output} "
        f"and manifest ({manifest['num_functions']} functions) to {args.manifest}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
