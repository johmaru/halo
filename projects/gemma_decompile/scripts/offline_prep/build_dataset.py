"""Build a verified hybrid decompilation JSONL dataset from self-contained C seeds."""

from __future__ import annotations

import argparse
import json
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .compile_elf import ELF_TARGET, CompiledElfArtifact, compile_seed_to_stripped_elf
from .ghidra_extract import DecompileTarget, decompile_elf_batch
from .llvm_tools import resolve_llvm_toolchain
from .seed_catalog import SEED_FUNCTIONS, SeedFunction


def build_seed_dataset(
    output_path: Path,
    *,
    opt_levels: Sequence[str] = ("O1", "O2", "O3"),
    seeds: Sequence[SeedFunction] = SEED_FUNCTIONS,
    ghidra_install_dir: str | Path | None = None,
    llvm_bin: str | Path | None = None,
    keep_binaries_dir: Path | None = None,
    decompile_timeout_s: int = 30,
) -> list[dict[str, Any]]:
    """Compile each ``(seed, opt_level)`` to an isolated ELF and emit a JSONL dataset."""
    toolchain = resolve_llvm_toolchain(llvm_bin)

    def _run_with_bin_dir(bin_root: Path) -> list[dict[str, Any]]:
        compiled_items: list[tuple[SeedFunction, CompiledElfArtifact]] = []
        decomp_targets: list[DecompileTarget] = []

        for seed in seeds:
            for opt in opt_levels:
                artifact = compile_seed_to_stripped_elf(seed, opt, bin_root, toolchain)
                key = f"{seed.func_id}::{opt}"
                compiled_items.append((seed, artifact))
                decomp_targets.append(
                    DecompileTarget(
                        key=key,
                        elf_path=artifact.stripped_elf,
                        start_addr=artifact.start_addr,
                        size=artifact.size,
                        extra_addrs=tuple(addr for addr, _ in artifact.extra_func_addrs),
                    )
                )

        pseudo_c_map = decompile_elf_batch(
            decomp_targets,
            ghidra_install_dir=ghidra_install_dir,
            timeout_s=decompile_timeout_s,
        )

        records: list[dict[str, Any]] = []
        for seed, artifact in compiled_items:
            key = f"{seed.func_id}::{artifact.opt_level}"
            records.append(
                {
                    "func_id": seed.func_id,
                    "symbol_name": seed.symbol_name,
                    "category": seed.category,
                    "opt_level": artifact.opt_level,
                    "target": ELF_TARGET,
                    "address": f"0x{artifact.start_addr:x}",
                    "size": artifact.size,
                    "num_functions": 1 + len(artifact.extra_func_addrs),
                    "signature": seed.signature,
                    "shared_header": seed.shared_header,
                    "asm": artifact.asm,
                    "ghidra_pseudo_c": pseudo_c_map[key],
                    "reference_c": seed.reference_c,
                    "test_harness": seed.test_harness,
                    "expected_tests": seed.expected_tests,
                }
            )

        records.sort(key=lambda r: (r["func_id"], r["opt_level"]))
        output_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_out = output_path.with_suffix(output_path.suffix + ".tmp")
        with tmp_out.open("w", encoding="utf-8") as fh:
            for row in records:
                fh.write(json.dumps(row) + "\n")
        tmp_out.replace(output_path)
        return records

    if keep_binaries_dir is not None:
        keep_binaries_dir.mkdir(parents=True, exist_ok=True)
        return _run_with_bin_dir(keep_binaries_dir)

    with tempfile.TemporaryDirectory(prefix="halo_elf_build_") as tmp:
        return _run_with_bin_dir(Path(tmp))


def build_parser() -> argparse.ArgumentParser:
    """Build CLI parser for offline dataset preparation."""
    parser = argparse.ArgumentParser(
        prog="offline_prep.build_dataset",
        description=(
            "Cross-compile seed C functions to stripped x86_64 ELFs and extract "
            "objdump assembly + PyGhidra pseudo-C pairs into a JSONL dataset."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/seed_dataset.jsonl"),
        help="Destination JSONL path (default: data/seed_dataset.jsonl).",
    )
    parser.add_argument(
        "--opt-levels",
        nargs="+",
        default=["O1", "O2", "O3"],
        choices=("O1", "O2", "O3"),
        help="Optimization levels to compile (default: O1 O2 O3).",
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
        help="Optional directory containing clang, ld.lld, llvm-nm, llvm-strip, llvm-objdump.",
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
        help="Ghidra decompiler per-function timeout in seconds (default: 30).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for offline seed dataset generation."""
    args = build_parser().parse_args(argv)
    records = build_seed_dataset(
        args.output,
        opt_levels=args.opt_levels,
        ghidra_install_dir=args.ghidra_dir,
        llvm_bin=args.llvm_bin,
        keep_binaries_dir=args.keep_binaries_dir,
        decompile_timeout_s=args.timeout,
    )
    print(f"Wrote {len(records)} records to {args.output}")  # noqa: T201
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
