"""Offline dataset preparation pipeline (ELF cross-compile, strip, objdump, PyGhidra)."""

from __future__ import annotations

from .build_dataset import build_seed_dataset
from .compile_elf import CompiledElfArtifact, compile_seed_to_stripped_elf
from .ghidra_extract import DecompileTarget, decompile_elf_batch, resolve_ghidra_install_dir
from .llvm_tools import LlvmToolchain, resolve_llvm_toolchain
from .seed_catalog import SEED_FUNCTIONS, SeedFunction

__all__ = [
    "CompiledElfArtifact",
    "DecompileTarget",
    "LlvmToolchain",
    "SEED_FUNCTIONS",
    "SeedFunction",
    "build_seed_dataset",
    "compile_seed_to_stripped_elf",
    "decompile_elf_batch",
    "resolve_ghidra_install_dir",
    "resolve_llvm_toolchain",
]
