"""Cross-compile seeds into individual linked x86_64 ELF binaries, strip, and disassemble."""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .llvm_tools import LlvmToolchain
from .seed_catalog import SeedFunction

ELF_TARGET = "x86_64-unknown-linux-gnu"
_VALID_OPT_LEVELS: frozenset[str] = frozenset({"O1", "O2", "O3"})
_STUB_C = "void _start(void) {\n    for (;;) {\n    }\n}\n"
_FILE_FORMAT_BANNER_RE = re.compile(r"^.*:\s+file format\s+\S+\s*$")


@dataclass(frozen=True)
class CompiledElfArtifact:
    """Linked and stripped ELF metadata plus extracted x86_64 Intel assembly."""

    func_id: str
    symbol_name: str
    opt_level: str
    unstripped_elf: Path
    stripped_elf: Path
    start_addr: int
    size: int
    asm: str
    extra_func_addrs: tuple[tuple[int, int], ...] = ()


def _run_checked(cmd: list[str], *, cwd: Path | None = None) -> str:
    """Execute a toolchain command and raise a descriptive error on non-zero exit."""
    proc = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd is not None else None,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed (exit={proc.returncode}): {' '.join(cmd)}\n"
            f"stderr:\n{proc.stderr.strip()}"
        )
    return proc.stdout


def parse_nm_all_text_symbols(nm_output: str) -> list[tuple[str, int, int]]:
    """Parse ``llvm-nm -S --numeric-sort`` output for all user text symbols.

    Returns ``(name, start_addr, size)`` sorted by ``start_addr``, excluding ``_start``.
    """
    symbols: list[tuple[str, int, int]] = []
    for raw_line in nm_output.splitlines():
        parts = raw_line.strip().split()
        if len(parts) < 4:
            continue
        addr_hex, size_hex, sym_type, name = parts[0], parts[1], parts[2], parts[3]
        if sym_type.upper() != "T" or name == "_start":
            continue
        start_addr = int(addr_hex, 16)
        size = int(size_hex, 16)
        if size > 0:
            symbols.append((name, start_addr, size))
    symbols.sort(key=lambda item: item[1])
    return symbols


def parse_nm_symbol_range(nm_output: str, symbol_name: str) -> tuple[int, int]:
    """Parse ``llvm-nm -S --numeric-sort`` output for ``(start_addr, size)``."""
    for raw_line in nm_output.splitlines():
        parts = raw_line.strip().split()
        if len(parts) < 4:
            continue
        addr_hex, size_hex, sym_type, name = parts[0], parts[1], parts[2], parts[3]
        if name == symbol_name and sym_type.upper() == "T":
            start_addr = int(addr_hex, 16)
            size = int(size_hex, 16)
            if size <= 0:
                raise ValueError(
                    f"Symbol '{symbol_name}' has non-positive size ({size}) in nm output"
                )
            return start_addr, size
    raise KeyError(f"Function symbol '{symbol_name}' not found in llvm-nm output:\n{nm_output}")


def _disassemble_range(
    toolchain: LlvmToolchain,
    stripped_elf: Path,
    start_addr: int,
    size: int,
) -> str:
    """Disassemble a contiguous virtual address range from a stripped ELF."""
    stop_addr = start_addr + size
    raw_asm = _run_checked(
        [
            toolchain.objdump,
            "-d",
            "-M",
            "intel",
            "--no-show-raw-insn",
            f"--start-address=0x{start_addr:x}",
            f"--stop-address=0x{stop_addr:x}",
            str(stripped_elf),
        ]
    )
    return clean_objdump_output(raw_asm)


def clean_objdump_output(raw_output: str) -> str:
    """Remove host path banners from ``llvm-objdump`` output while keeping disassembly."""
    lines: list[str] = []
    for line in raw_output.splitlines():
        if _FILE_FORMAT_BANNER_RE.match(line.strip()):
            continue
        lines.append(line.rstrip())
    while lines and not lines[0]:
        lines.pop(0)
    while lines and not lines[-1]:
        lines.pop()
    return "\n".join(lines) + ("\n" if lines else "")


def compile_seed_to_stripped_elf(
    seed: SeedFunction,
    opt_level: str,
    out_dir: Path,
    toolchain: LlvmToolchain,
) -> CompiledElfArtifact:
    """Compile and link one ``(seed, opt_level)`` into an isolated stripped ELF64 binary."""
    if opt_level not in _VALID_OPT_LEVELS:
        raise ValueError(
            f"opt_level must be one of {sorted(_VALID_OPT_LEVELS)}, got {opt_level!r}"
        )

    item_dir = out_dir / f"{seed.func_id}_{opt_level}"
    item_dir.mkdir(parents=True, exist_ok=True)

    stub_path = item_dir / "stub.c"
    seed_path = item_dir / "seed.c"
    unstripped_elf = item_dir / f"{seed.func_id}_{opt_level}.elf"
    stripped_elf = item_dir / f"{seed.func_id}_{opt_level}.stripped.elf"

    stub_path.write_text(_STUB_C, encoding="utf-8")
    if seed.shared_header.strip():
        (item_dir / "task_types.h").write_text(seed.shared_header, encoding="utf-8")
    seed_path.write_text(seed.reference_c, encoding="utf-8")

    # Link into a non-PIE static ELF so .rodata and relative branches have fixed virtual
    # addresses before stripping symbols.
    compile_cmd = [
        toolchain.clang,
        f"--target={ELF_TARGET}",
        "-std=c11",
        f"-{opt_level}",
        "-no-pie",
        "-ffreestanding",
        "-fno-builtin",
        "-fno-asynchronous-unwind-tables",
        "-fuse-ld=lld",
        "-nostdlib",
        "-Wl,-e,_start",
        "-I",
        str(item_dir),
        str(stub_path),
        str(seed_path),
        "-o",
        str(unstripped_elf),
    ]
    _run_checked(compile_cmd, cwd=item_dir)

    nm_output = _run_checked(
        [toolchain.nm, "-S", "--numeric-sort", str(unstripped_elf)]
    )
    start_addr, size = parse_nm_symbol_range(nm_output, seed.symbol_name)
    all_text = parse_nm_all_text_symbols(nm_output)
    extra_func_addrs = tuple(
        (addr, sz) for name, addr, sz in all_text if name != seed.symbol_name
    )

    _run_checked(
        [toolchain.strip, "--strip-all", str(unstripped_elf), "-o", str(stripped_elf)]
    )

    entry_asm = _disassemble_range(toolchain, stripped_elf, start_addr, size)
    if not entry_asm.strip():
        raise RuntimeError(
            f"Empty disassembly for {seed.func_id} ({opt_level}) at "
            f"0x{start_addr:x}..0x{start_addr + size:x}"
        )

    if not extra_func_addrs:
        asm = entry_asm
    else:
        parts = [f"; Entry function @ 0x{start_addr:x}\n{entry_asm.rstrip()}\n"]
        for extra_addr, extra_size in extra_func_addrs:
            sub_asm = _disassemble_range(toolchain, stripped_elf, extra_addr, extra_size)
            if not sub_asm.strip():
                raise RuntimeError(
                    f"Empty helper disassembly for {seed.func_id} ({opt_level}) at "
                    f"0x{extra_addr:x}..0x{extra_addr + extra_size:x}"
                )
            parts.append(
                f"\n; Sub-function FUN_{extra_addr:08x} @ 0x{extra_addr:x}\n"
                f"{sub_asm.rstrip()}\n"
            )
        asm = "".join(parts)

    return CompiledElfArtifact(
        func_id=seed.func_id,
        symbol_name=seed.symbol_name,
        opt_level=opt_level,
        unstripped_elf=unstripped_elf,
        stripped_elf=stripped_elf,
        start_addr=start_addr,
        size=size,
        asm=asm,
        extra_func_addrs=extra_func_addrs,
    )
