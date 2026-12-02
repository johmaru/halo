"""Single-JVM batch PyGhidra decompilation for stripped x86_64 ELF binaries."""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

_DEFAULT_LANGUAGE_ID = "x86:LE:64:default"
_DEFAULT_COMPILER_ID = "gcc"


@dataclass(frozen=True)
class DecompileTarget:
    """Stripped ELF binary and exact target function entry point(s) to decompile."""

    key: str
    elf_path: Path
    start_addr: int
    size: int
    extra_addrs: tuple[int, ...] = ()


def resolve_ghidra_install_dir(configured: str | Path | None = None) -> Path:
    """Resolve and validate ``GHIDRA_INSTALL_DIR`` without hardcoded paths."""
    raw = str(configured) if configured is not None else os.environ.get("GHIDRA_INSTALL_DIR", "")
    if not raw.strip():
        raise FileNotFoundError(
            "GHIDRA_INSTALL_DIR is not set. Set GHIDRA_INSTALL_DIR or pass ghidra_install_dir."
        )
    install_dir = Path(raw)
    props = install_dir / "Ghidra" / "application.properties"
    if not props.is_file():
        raise FileNotFoundError(
            f"Invalid Ghidra installation directory '{install_dir}': missing '{props}'."
        )
    return install_dir


def _ensure_java_home() -> None:
    """Populate JAVA_HOME if neither java on PATH nor JAVA_HOME is configured."""
    if os.environ.get("JAVA_HOME") or shutil.which("java"):
        return

    if sys.platform == "win32":
        candidates: list[Path] = []
        for env_key in ("ProgramFiles", "ProgramFiles(x86)"):
            base_str = os.environ.get(env_key)
            if not base_str:
                continue
            base = Path(base_str)
            for vendor in (
                "Eclipse Adoptium",
                "Java",
                "Microsoft",
                "Amazon Corretto",
                "Zulu",
                "BellSoft",
            ):
                vendor_dir = base / vendor
                if vendor_dir.is_dir():
                    candidates.extend(sorted(vendor_dir.glob("jdk*"), reverse=True))
        for jdk in candidates:
            if (jdk / "bin" / "java.exe").is_file():
                os.environ["JAVA_HOME"] = str(jdk)
                return


def _has_dot_segment(path: Path) -> bool:
    """Return True if any path component begins with '.' (disallowed by Ghidra projects)."""
    return any(part.startswith(".") for part in path.resolve().parts)


def _pick_ghidra_temp_root() -> Path | None:
    """Pick a temp parent directory without '.'-prefixed path components for GhidraProject."""
    candidates: list[Path] = [Path(tempfile.gettempdir())]
    if sys.platform == "win32":
        for env_key in ("LOCALAPPDATA", "SystemRoot"):
            val = os.environ.get(env_key)
            if val:
                candidates.append(Path(val) / "Temp")
    else:
        candidates.extend([Path("/tmp"), Path("/var/tmp")])

    for cand in candidates:
        if cand.is_dir() and not _has_dot_segment(cand):
            return cand
    return None


def _resolve_target_address(program: object, start_addr: int) -> object:
    """Resolve ``start_addr`` in Ghidra's default address space, checking memory bounds."""
    space = program.getAddressFactory().getDefaultAddressSpace()  # type: ignore[attr-defined]
    addr = space.getAddress(start_addr)
    memory = program.getMemory()  # type: ignore[attr-defined]
    if memory.contains(addr):
        return addr
    rebased = program.getImageBase().add(start_addr)  # type: ignore[attr-defined]
    if memory.contains(rebased):
        return rebased
    raise RuntimeError(f"Address 0x{start_addr:x} is outside loaded program memory")


def _decompile_single_function(
    decomp: object,
    program: object,
    flat_api: object,
    pyghidra_mod: object,
    task_monitor: object,
    addr: object,
    raw_addr: int,
    key: str,
    elf_abs: Path,
    timeout_s: int,
) -> str:
    """Resolve and decompile a single function entry address within an opened program."""
    func = program.getFunctionManager().getFunctionAt(addr)  # type: ignore[attr-defined]
    if func is None:
        with pyghidra_mod.transaction(program, "Ensure function"):  # type: ignore[attr-defined]
            flat_api.disassemble(addr)  # type: ignore[attr-defined]
            func = flat_api.createFunction(addr, None)  # type: ignore[attr-defined]
    if func is None:
        raise RuntimeError(f"Failed to resolve function at 0x{raw_addr:x} in '{elf_abs}'")
    decomp_res = decomp.decompileFunction(  # type: ignore[attr-defined]
        func, timeout_s, task_monitor
    )
    if not decomp_res.decompileCompleted():
        raise RuntimeError(
            f"Decompilation failed for {key} @ 0x{raw_addr:x}: "
            f"{decomp_res.getErrorMessage()}"
        )
    decompiled_fn = decomp_res.getDecompiledFunction()
    if decompiled_fn is None:
        raise RuntimeError(f"No decompiled output returned for {key} @ 0x{raw_addr:x}")
    c_text = str(decompiled_fn.getC()).strip()
    if not c_text:
        raise RuntimeError(f"Empty decompiled C output for {key} @ 0x{raw_addr:x}")
    return c_text


def decompile_elf_batch(
    targets: Sequence[DecompileTarget],
    *,
    ghidra_install_dir: str | Path | None = None,
    timeout_s: int = 30,
) -> dict[str, str]:
    """Decompile multiple stripped ELFs inside a single PyGhidra JVM and DecompInterface.

    Returns a mapping ``{target.key: ghidra_pseudo_c}`` preserving every requested key.
    """
    if not targets:
        return {}

    install_dir = resolve_ghidra_install_dir(ghidra_install_dir)
    _ensure_java_home()

    # Import pyghidra lazily so verifier and ELF compilation remain completely JVM-free.
    import pyghidra  # type: ignore[import-not-found]  # noqa: PLC0415

    if not pyghidra.started():
        pyghidra.start(install_dir=install_dir)

    from ghidra.app.decompiler import DecompInterface  # type: ignore[import-not-found]  # noqa: PLC0415
    from ghidra.base.project import GhidraProject  # type: ignore[import-not-found]  # noqa: PLC0415
    from ghidra.program.flatapi import FlatProgramAPI  # type: ignore[import-not-found]  # noqa: PLC0415
    from ghidra.program.model.lang import (  # type: ignore[import-not-found]  # noqa: PLC0415
        CompilerSpecID,
        LanguageID,
    )
    from ghidra.program.util import DefaultLanguageService  # type: ignore[import-not-found]  # noqa: PLC0415
    from ghidra.util.task import TaskMonitor  # type: ignore[import-not-found]  # noqa: PLC0415
    from java.io import File  # type: ignore[import-not-found]  # noqa: PLC0415

    lang_service = DefaultLanguageService.getLanguageService()
    language = lang_service.getLanguage(LanguageID(_DEFAULT_LANGUAGE_ID))
    compiler_spec = language.getCompilerSpecByID(CompilerSpecID(_DEFAULT_COMPILER_ID))

    results: dict[str, str] = {}
    temp_root = _pick_ghidra_temp_root()
    tmp_dir_obj = tempfile.TemporaryDirectory(
        prefix="halo_pyghidra_",
        dir=str(temp_root) if temp_root is not None else None,
    )
    proj_root = Path(tmp_dir_obj.name)
    project = GhidraProject.createProject(str(proj_root), "halo_prep", False)
    project.setDeleteOnClose(True)
    decomp = DecompInterface()

    try:
        for target in targets:
            elf_abs = target.elf_path.resolve()
            if not elf_abs.is_file():
                raise FileNotFoundError(f"Stripped ELF not found: {elf_abs}")

            program = project.importProgram(File(str(elf_abs)), language, compiler_spec)
            if program is None:
                raise RuntimeError(f"Ghidra failed to import ELF '{elf_abs}'")

            try:
                entry_addr = _resolve_target_address(program, target.start_addr)
                extra_pairs = [
                    (raw_addr, _resolve_target_address(program, raw_addr))
                    for raw_addr in target.extra_addrs
                ]
                flat_api = FlatProgramAPI(program)

                with pyghidra.transaction(program, "Register target entry"):
                    for addr in [entry_addr, *(gh_addr for _, gh_addr in extra_pairs)]:
                        flat_api.disassemble(addr)
                        if program.getFunctionManager().getFunctionAt(addr) is None:
                            flat_api.createFunction(addr, None)

                if hasattr(pyghidra, "analyze"):
                    pyghidra.analyze(program)
                else:
                    with pyghidra.transaction(program, "Analyze program"):
                        flat_api.analyzeAll(program)

                if not decomp.openProgram(program):
                    raise RuntimeError(
                        f"DecompInterface.openProgram failed for '{elf_abs}': "
                        f"{decomp.getLastMessage()}"
                    )
                try:
                    entry_c = _decompile_single_function(
                        decomp,
                        program,
                        flat_api,
                        pyghidra,
                        TaskMonitor.DUMMY,
                        entry_addr,
                        target.start_addr,
                        target.key,
                        elf_abs,
                        timeout_s,
                    )
                    if not extra_pairs:
                        results[target.key] = entry_c + "\n"
                    else:
                        blocks = [f"/* Entry function */\n{entry_c}"]
                        for raw_addr, gh_addr in extra_pairs:
                            sub_c = _decompile_single_function(
                                decomp,
                                program,
                                flat_api,
                                pyghidra,
                                TaskMonitor.DUMMY,
                                gh_addr,
                                raw_addr,
                                target.key,
                                elf_abs,
                                timeout_s,
                            )
                            blocks.append(f"/* Helper function at 0x{raw_addr:x} */\n{sub_c}")
                        results[target.key] = "\n\n".join(blocks) + "\n"
                finally:
                    decomp.closeProgram()
            finally:
                project.close(program)
    finally:
        decomp.dispose()
        project.close()
        shutil.rmtree(proj_root, ignore_errors=True)

    return results
