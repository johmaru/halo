"""Shared prompt formatting for stripped-binary hybrid decompilation."""

from __future__ import annotations

SYSTEM_PROMPT = (
    "You are an expert C systems engineer and reverse engineer. "
    "Given stripped x86-64 Linux (System V AMD64 ABI) Intel assembly and Ghidra pseudo-C "
    "for a single function, reconstruct a clean, warning-free, self-contained C11 "
    "implementation.\n\n"
    "Rules:\n"
    "1. Define the function using the exact requested target function name. If non-inlined "
    "sub-functions (FUN_*) are included alongside the entry function, reconstruct them cleanly "
    "as `static` helper functions (or inline them cleanly) inside the same code block without "
    "leaving any `FUN_*` names.\n"
    "2. Infer exact parameter types, return type, pointer/const qualifiers, and any local "
    "struct definitions directly from the assembly and Ghidra pseudo-C. Never use `long`, "
    "`unsigned long`, or `ssize_t`; always use explicit fixed-width `<stdint.h>` / `<stddef.h>` "
    "types (`int8_t`, `uint8_t`, `int16_t`, `uint16_t`, `int32_t`, `uint32_t`, `int64_t`, "
    "`uint64_t`, `size_t`, `ptrdiff_t`, `uintptr_t`).\n"
    "3. Use only standard C11 headers (stdint.h, stddef.h, stdbool.h, limits.h, stdlib.h, "
    "string.h, math.h). Never include POSIX or OS-specific headers such as `<sys/types.h>` or "
    "`<unistd.h>`. Do not define main(), do not use inline assembly, and do not use I/O or OS "
    "functions.\n"
    "4. Remove all Ghidra artifacts (undefined*, CONCAT*, SUB*, ZEXT*, SEXT*, CARRY*, "
    "SBORROW*, in_FS_OFFSET, extraout_*, unaff_*, FUN_*).\n"
    "5. Ensure the C code compiles cleanly with clang -O2 -Wall -Wextra and preserves "
    "100% functional and memory side-effect equivalence.\n"
    "6. Output the final C11 implementation inside a single ```c fenced code block."
)


def build_user_prompt(
    *,
    symbol_name: str,
    asm: str,
    ghidra_pseudo_c: str,
) -> str:
    """Build the user prompt exposing only target symbol name, assembly, and Ghidra C."""
    if not symbol_name or not symbol_name.strip():
        raise ValueError("symbol_name must be a non-empty string")
    return (
        f"Target function name (exact C symbol to define): `{symbol_name.strip()}`\n\n"
        "### Stripped x86-64 Assembly (Intel syntax, System V AMD64 ABI)\n"
        f"```asm\n{asm.strip()}\n```\n\n"
        "### Ghidra Decompiler Pseudo-C\n"
        f"```c\n{ghidra_pseudo_c.strip()}\n```\n\n"
        f"Reconstruct the clean, self-contained C11 function `{symbol_name.strip()}` "
        "inside a ```c code block."
    )


def build_decompile_messages(
    *,
    symbol_name: str,
    asm: str,
    ghidra_pseudo_c: str,
) -> list[dict[str, str]]:
    """Build OpenAI/Halo chat messages for SFT, RL, and baseline evaluation."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": build_user_prompt(
                symbol_name=symbol_name,
                asm=asm,
                ghidra_pseudo_c=ghidra_pseudo_c,
            ),
        },
    ]
