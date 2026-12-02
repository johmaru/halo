"""Portable resolution of LLVM CLI tools (clang, ld.lld, llvm-nm, llvm-strip, llvm-objdump)."""

from __future__ import annotations

import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class LlvmToolchain:
    """Resolved paths to required LLVM compilation and binary inspection tools."""

    clang: str
    lld: str
    nm: str
    strip: str
    objdump: str


def _find_tool(name: str, explicit_dir: Path | None) -> str:
    """Locate a single executable in an explicit dir, HALO_LLVM_BIN, PATH, or Windows LLVM."""
    exe_name = f"{name}.exe" if sys.platform == "win32" else name

    if explicit_dir is not None:
        candidate = explicit_dir / exe_name
        if candidate.is_file():
            return str(candidate)
        raise FileNotFoundError(f"Tool '{exe_name}' not found in '{explicit_dir}'")

    env_bin = os.environ.get("HALO_LLVM_BIN")
    if env_bin:
        candidate = Path(env_bin) / exe_name
        if candidate.is_file():
            return str(candidate)
        raise FileNotFoundError(
            f"Tool '{exe_name}' not found in HALO_LLVM_BIN='{env_bin}'"
        )

    found = shutil.which(name)
    if found:
        return found

    if sys.platform == "win32":
        for env_key in ("ProgramFiles", "ProgramFiles(x86)"):
            base = os.environ.get(env_key)
            if not base:
                continue
            candidate = Path(base) / "LLVM" / "bin" / exe_name
            if candidate.is_file():
                return str(candidate)

    raise FileNotFoundError(
        f"Could not locate '{name}'. Install LLVM or set HALO_LLVM_BIN."
    )


def resolve_llvm_toolchain(llvm_bin: str | Path | None = None) -> LlvmToolchain:
    """Resolve all LLVM tools needed for cross-compiling and stripping ELF binaries."""
    explicit_dir = Path(llvm_bin) if llvm_bin is not None else None
    return LlvmToolchain(
        clang=_find_tool("clang", explicit_dir),
        lld=_find_tool("ld.lld", explicit_dir),
        nm=_find_tool("llvm-nm", explicit_dir),
        strip=_find_tool("llvm-strip", explicit_dir),
        objdump=_find_tool("llvm-objdump", explicit_dir),
    )
