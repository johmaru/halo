"""Synthesize leak-checked, ELF-gated C11 training seeds using an open-weight teacher model."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import tempfile
import threading
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from scripts.eval_baseline.openai_client import OpenAIChatConfig, call_chat_completion
from scripts.offline_prep.compile_elf import ELF_TARGET, compile_seed_to_stripped_elf
from scripts.offline_prep.llvm_tools import LlvmToolchain, resolve_llvm_toolchain
from scripts.offline_prep.manifest import (
    build_manifest,
    normalize_c_for_hash,
    sha256_text,
    write_manifest,
)
from scripts.offline_prep.seed_catalog import SeedFunction
from verifier.extractor import strip_thinking_blocks
from verifier.models import VerificationTask, VerifierConfig
from verifier.verifier import CVerifier

from .categories import (
    CATEGORY_BY_NAME,
    TrainCategorySpec,
    allocate_category_counts,
    check_category_elf_gate,
)
from .endpoint import EndpointSpec, add_endpoint_cli_args, endpoint_spec_from_args
from .leak_gate import (
    DEFAULT_HOLDOUT_MANIFESTS,
    HoldoutLeakGate,
    alpha_normalize_c,
    validate_c11_prompt_compliance,
)

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*\r?\n(.*?)```", re.DOTALL | re.IGNORECASE)
_C_IDENT_RE = re.compile(r"^[a-z][a-z0-9_]{2,63}$")
_FREESTANDING_HEADERS: frozenset[str] = frozenset(
    {"stdint.h", "stddef.h", "stdbool.h", "limits.h"}
)
_REF_INCLUDE_RE = re.compile(r"^\s*#\s*include\s*<([^>\r\n]+)>", re.MULTILINE)
_HALO_CHECK_CALL_RE = re.compile(r"\bHALO_CHECK\s*\(")
_REQUIRED_SEED_FIELDS: tuple[str, ...] = (
    "symbol_name",
    "signature",
    "reference_c",
    "test_harness",
    "expected_tests",
)

_SYNTH_SYSTEM_PROMPT = (
    "You are an expert C11 systems programmer creating clean, self-contained training benchmarks "
    "for binary decompilation. Output a single valid JSON object and nothing else.\n\n"
    "Strict C11 rules:\n"
    "1. `reference_c` is compiled with `-ffreestanding -fno-builtin -nostdlib`: use ONLY "
    "freestanding headers `<stdint.h>`, `<stddef.h>`, `<stdbool.h>`, `<limits.h>` and pure "
    "loops/arithmetic inside `reference_c`. NEVER include `<stdlib.h>`, `<string.h>`, `<math.h>`, "
    "or POSIX/stdio headers, NEVER call libc functions (`memcpy`, `memset`, `memmove`, `memcmp`, "
    "`malloc`, `free`, `abs`, `qsort`) in `reference_c`, NEVER use `__attribute__`, `asm`, or "
    "`#pragma`, and NEVER use `long`, `unsigned long`, or `ssize_t` — always use fixed-width "
    "types (`int8_t`..`uint64_t`, `size_t`, `ptrdiff_t`, `uintptr_t`).\n"
    "2. Same-line opening braces `{` in C code. Zero warnings under `clang -O2 -Wall -Wextra`.\n"
    "3. `reference_c` must NEVER define `main()` and must define the exact requested symbol "
    "name.\n"
    "4. `test_harness` runs hosted and must `#include \"halo_harness.h\"`, declare "
    "`extern <signature>;`, start `main(int argc, char **argv)` with "
    "`HALO_TEST_INIT(argc, argv);`, write 8 to 12 flat top-level `HALO_CHECK(cond);` statements "
    "(do NOT wrap `HALO_CHECK` inside `for`/`while` loops and do NOT use early `return` before "
    "`HALO_TEST_FINISH()`), and end cleanly with `HALO_TEST_FINISH();`. `expected_tests` MUST "
    "equal the exact count of `HALO_CHECK(` calls.\n"
    "5. Leave `shared_header` as empty string `\"\"` (any helper struct/typedef belongs in "
    "`reference_c` locally and mirrored inside `test_harness` if part of the signature)."
)


_VARIATION_AXES: tuple[str, ...] = (
    "use a distinct integer bit-width (e.g., int16_t/uint64_t instead of uint32_t) and distinct "
    "return encoding",
    "implement the inverse/verification pass or streaming stateful variant with explicit reset",
    "include multi-code validation error returns and strict wraparound/bounds edge guards",
    "operate on a two-buffer or strided multi-record representation with clean offset handling",
)


def parse_seed_json_response(raw_text: str) -> dict[str, Any]:
    """Strip thinking tags/markdown fences and parse a candidate seed JSON object."""
    visible, unclosed = strip_thinking_blocks(raw_text)
    if unclosed:
        raise ValueError("Model response ended inside an unclosed thinking block")
    text = visible.strip()
    if not text:
        raise ValueError("Model response is empty after stripping thinking blocks")

    matches = _JSON_BLOCK_RE.findall(text)
    candidates = [m.strip() for m in matches if m.strip()] if matches else []
    if not candidates:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            candidates.append(text[start : end + 1])

    for cand in candidates:
        try:
            obj = json.loads(cand)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    raise ValueError("Could not parse a JSON object from model response")


def build_synthesis_prompt(
    spec: TrainCategorySpec,
    *,
    motif: str,
    slot_index: int,
    avoid_symbols: Sequence[str],
    retry_feedback: str = "",
) -> list[dict[str, str]]:
    """Build prompts asking the teacher model for one novel self-contained C11 seed."""
    avoid_preview = ", ".join(avoid_symbols[-60:]) if avoid_symbols else "(none)"
    prefix_hint = f"tr_{spec.name.replace('train_', '')[:4]}_{slot_index:03d}"
    variation_line = ""
    if spec.motifs and slot_index > len(spec.motifs):
        cycle = (slot_index - 1) // len(spec.motifs)
        axis = _VARIATION_AXES[(cycle - 1) % len(_VARIATION_AXES)]
        variation_line = (
            f"Variation requirement (cycle #{cycle + 1}): {axis}; make the logic and "
            "symbol_name genuinely distinct from earlier seeds.\n"
        )
    user_msg = (
        f"Create one novel, deterministic C11 seed for category `{spec.name}`.\n"
        f"Category requirement: {spec.description}\n"
        f"Implementation guidance: {spec.prompt_guidance}\n"
        f"Algorithmic motif to implement: {motif} (seed variation #{slot_index}).\n"
        f"{variation_line}"
        f"Choose a fresh snake_case `symbol_name` starting with `{prefix_hint}_` and NOT "
        f"matching any of: {avoid_preview}.\n"
        "Set `expected_tests` >= 8 matching exact dynamic HALO_CHECK calls.\n\n"
        "Return a single JSON object with keys:\n"
        '- "symbol_name": string\n'
        '- "signature": string (exact C prototype, no trailing semicolon needed)\n'
        '- "shared_header": ""\n'
        '- "reference_c": string\n'
        '- "test_harness": string\n'
        '- "expected_tests": integer (>= 8)\n'
    )
    if retry_feedback:
        user_msg += (
            f"\nPrevious attempt failed validation: {retry_feedback}\nFix all issues cleanly."
        )
    return [
        {"role": "system", "content": _SYNTH_SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]


class SeedRegistry:
    """Thread-safe tracker enforcing zero leaks vs holdout and zero duplicates across seeds."""

    def __init__(
        self,
        leak_gate: HoldoutLeakGate,
        existing_rows: Sequence[dict[str, Any]] = (),
        excluded_rows: Sequence[dict[str, Any]] = (),
    ) -> None:
        self._lock = threading.Lock()
        self._leak_gate = leak_gate
        self._func_ids: set[str] = set()
        self._symbols: set[str] = set()
        self._symbols_by_cat: dict[str, list[str]] = {}
        self._norm_hashes: set[str] = set()
        self._alpha_hashes: set[str] = set()
        for row in existing_rows:
            self._record_unlocked(row)
        for row in excluded_rows:
            self._record_unlocked(row)

    def _record_unlocked(self, row: dict[str, Any]) -> None:
        fid = str(row["func_id"])
        sym = str(row["symbol_name"])
        cat = str(row.get("category") or "")
        ref_c = str(row["reference_c"])
        self._func_ids.add(fid)
        self._symbols.add(sym)
        self._symbols_by_cat.setdefault(cat, []).append(sym)
        self._norm_hashes.add(sha256_text(normalize_c_for_hash(ref_c)))
        self._alpha_hashes.add(sha256_text(alpha_normalize_c(ref_c, sym)))

    def snapshot_symbols(self, category: str | None = None, *, limit: int = 60) -> list[str]:
        """Return existing symbols, prioritizing the active category first."""
        with self._lock:
            if not category:
                return sorted(self._symbols)[-limit:]
            same_cat = list(self._symbols_by_cat.get(category, []))
            same_set = set(same_cat)
            others = sorted(s for s in self._symbols if s not in same_set)
            combined = others + same_cat
            return combined[-limit:]

    def check_and_register(self, row: dict[str, Any]) -> str | None:
        """Return None and register if completely unique and leak-free; else error reason."""
        fid = str(row["func_id"])
        sym = str(row["symbol_name"])
        cat = str(row.get("category") or "")
        ref_c = str(row["reference_c"])
        norm_h = sha256_text(normalize_c_for_hash(ref_c))
        alpha_h = sha256_text(alpha_normalize_c(ref_c, sym))

        with self._lock:
            holdout_findings = self._leak_gate.check_rows([row], check_internal_dups=False)
            if holdout_findings:
                return "; ".join(holdout_findings)
            if fid in self._func_ids:
                return f"duplicate func_id={fid!r}"
            if sym in self._symbols:
                return f"duplicate symbol_name={sym!r}"
            if norm_h in self._norm_hashes or alpha_h in self._alpha_hashes:
                return "duplicate normalized C body vs previously accepted training seed"
            self._func_ids.add(fid)
            self._symbols.add(sym)
            self._symbols_by_cat.setdefault(cat, []).append(sym)
            self._norm_hashes.add(norm_h)
            self._alpha_hashes.add(alpha_h)
        return None


def validate_candidate_seed(
    raw_obj: dict[str, Any],
    *,
    category: str,
    verifier: CVerifier,
    toolchain: LlvmToolchain,
    opt_level: str = "O3",
) -> tuple[SeedFunction | None, str]:
    """Run static C11 rules, CVerifier 1.0 check, and stripped ELF category gate."""
    for key in _REQUIRED_SEED_FIELDS:
        if key not in raw_obj:
            return None, f"missing field '{key}'"

    sym = str(raw_obj["symbol_name"]).strip()
    if not _C_IDENT_RE.match(sym):
        return None, f"invalid C identifier symbol_name={sym!r}"
    ref_c = str(raw_obj["reference_c"]).strip() + "\n"
    harness = str(raw_obj["test_harness"]).strip() + "\n"
    signature = str(raw_obj["signature"]).strip().rstrip(";")
    shared_header = str(raw_obj.get("shared_header") or "").strip()
    if shared_header:
        return None, "shared_header must be empty for self-contained decompilation seeds"
    try:
        expected_tests = int(raw_obj["expected_tests"])
    except (TypeError, ValueError):
        return None, f"invalid expected_tests={raw_obj['expected_tests']!r}"
    if expected_tests < 6:
        return None, f"expected_tests must be >= 6, got {expected_tests}"
    if re.search(r"\bint\s+main\s*\(", ref_c):
        return None, "reference_c must not define main()"
    if sym not in ref_c:
        return None, f"symbol_name '{sym}' not found inside reference_c"

    compliance_errors = validate_c11_prompt_compliance(ref_c)
    if compliance_errors:
        return None, "; ".join(compliance_errors)

    for header in _REF_INCLUDE_RE.findall(ref_c):
        clean_hdr = header.strip().replace("\\", "/")
        if clean_hdr not in _FREESTANDING_HEADERS:
            return (
                None,
                f"reference_c uses hosted header <{clean_hdr}> incompatible with "
                "-ffreestanding -nostdlib; use only <stdint.h>, <stddef.h>, "
                "<stdbool.h>, <limits.h> and pure loops (no libc calls).",
            )

    short_hash = hashlib.sha256(f"{category}:{sym}".encode()).hexdigest()[:6]
    func_id = str(raw_obj.get("func_id") or f"{sym}_{short_hash}").strip()
    seed = SeedFunction(
        func_id=func_id,
        symbol_name=sym,
        category=category,
        signature=signature,
        reference_c=ref_c,
        test_harness=harness,
        expected_tests=expected_tests,
        shared_header="",
    )

    task = VerificationTask(
        func_id=seed.func_id,
        test_harness=seed.test_harness,
        expected_tests=seed.expected_tests,
        shared_header="",
        opt_level=opt_level,
    )
    res = verifier.verify(f"```c\n{seed.reference_c}```", task)
    if res.status == "harness_error":
        lit_checks = len(_HALO_CHECK_CALL_RE.findall(harness))
        if lit_checks >= 6 and lit_checks != expected_tests:
            cal_task = VerificationTask(
                func_id=seed.func_id,
                test_harness=seed.test_harness,
                expected_tests=lit_checks,
                shared_header="",
                opt_level=opt_level,
            )
            cal_res = verifier.verify(f"```c\n{seed.reference_c}```", cal_task)
            is_clean_cal = (
                cal_res.reward == 1.0
                and cal_res.compiled
                and cal_res.warning_count == 0
                and not cal_res.ghidra_artifacts
                and cal_res.passed_cases == cal_res.total_cases == lit_checks
            )
            if is_clean_cal:
                res = cal_res
                seed = SeedFunction(
                    func_id=seed.func_id,
                    symbol_name=seed.symbol_name,
                    category=seed.category,
                    signature=seed.signature,
                    reference_c=seed.reference_c,
                    test_harness=seed.test_harness,
                    expected_tests=lit_checks,
                    shared_header="",
                )

    if res.reward != 1.0 or not res.compiled or res.warning_count > 0 or res.ghidra_artifacts:
        extra_hint = ""
        if res.status == "harness_error":
            lit_checks = len(_HALO_CHECK_CALL_RE.findall(harness))
            extra_hint = (
                f" [hint: literal HALO_CHECK count={lit_checks} vs "
                f"expected_tests={seed.expected_tests}; write flat HALO_CHECK statements without "
                "loops or early returns before HALO_TEST_FINISH()]"
            )
        return (
            None,
            f"CVerifier failed: status={res.status} reward={res.reward:.2f} "
            f"warnings={res.warning_count} artifacts={res.ghidra_artifacts} "
            f"passed={res.passed_cases}/{res.total_cases} err={res.error_detail}"
            f"{extra_hint} stderr={res.compile_stderr[:250]}",
        )

    try:
        with tempfile.TemporaryDirectory(prefix="halo_synth_elf_") as tmp:
            artifact = compile_seed_to_stripped_elf(seed, opt_level, Path(tmp), toolchain)
            gate_errors = check_category_elf_gate(category, artifact)
            if gate_errors:
                return None, "; ".join(gate_errors)
    except Exception as exc:
        msg = str(exc)
        if "stderr:\n" in msg:
            stderr_part = msg.split("stderr:\n", 1)[1].strip()
            return None, f"ELF freestanding compile/link failed: {stderr_part[:280]}"
        return None, f"ELF compile/category gate failed: {msg[:280]}"

    return seed, ""


def _synthesize_one_slot(
    *,
    category: str,
    motif: str,
    slot_index: int,
    chat_config: OpenAIChatConfig,
    registry: SeedRegistry,
    verifier: CVerifier,
    toolchain: LlvmToolchain,
    opt_level: str,
    max_attempts: int,
) -> dict[str, Any] | None:
    feedback = ""
    for _attempt in range(1, max_attempts + 1):
        messages = build_synthesis_prompt(
            CATEGORY_BY_NAME[category],
            motif=motif,
            slot_index=slot_index,
            avoid_symbols=registry.snapshot_symbols(category),
            retry_feedback=feedback,
        )
        try:
            out = call_chat_completion(messages, chat_config)
            raw_obj = parse_seed_json_response(out.raw_response_text)
            seed, val_err = validate_candidate_seed(
                raw_obj,
                category=category,
                verifier=verifier,
                toolchain=toolchain,
                opt_level=opt_level,
            )
            if seed is None:
                feedback = val_err
                print(
                    f"  [retry {category} slot={slot_index} "
                    f"attempt={_attempt}/{max_attempts}] {feedback[:180]}",
                    file=sys.stderr,
                    flush=True,
                )
                continue
            row = {
                "func_id": seed.func_id,
                "symbol_name": seed.symbol_name,
                "category": seed.category,
                "signature": seed.signature,
                "shared_header": "",
                "reference_c": seed.reference_c,
                "test_harness": seed.test_harness,
                "expected_tests": seed.expected_tests,
                "teacher_model": chat_config.model,
            }
            reg_err = registry.check_and_register(row)
            if reg_err is not None:
                feedback = reg_err
                print(
                    f"  [retry {category} slot={slot_index} "
                    f"attempt={_attempt}/{max_attempts}] {feedback[:180]}",
                    file=sys.stderr,
                    flush=True,
                )
                continue
            return row
        except Exception as exc:
            feedback = str(exc)[:300]
            print(
                f"  [retry {category} slot={slot_index} "
                f"attempt={_attempt}/{max_attempts}] {feedback[:180]}",
                file=sys.stderr,
                flush=True,
            )
    return None


def _atomic_write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    os.replace(tmp, path)


def _load_jsonl_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.is_file():
        return rows
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


def synthesize_seed_dataset(
    *,
    endpoint_spec: EndpointSpec,
    total_functions: int,
    output_path: Path,
    manifest_output_path: Path,
    manifest_paths: list[Path],
    exclude_symbols_paths: Sequence[Path] = (),
    concurrency: int = 1,
    resume: bool = False,
    max_attempts_per_seed: int = 4,
    seed_rng: int = 42,
    llvm_bin: Path | None = None,
    opt_level: str = "O3",
) -> list[dict[str, Any]]:
    """Synthesize and validate a leak-free training seed JSONL + manifest."""
    chat_config = endpoint_spec.to_openai_config()
    leak_gate = HoldoutLeakGate(manifest_paths)
    toolchain = resolve_llvm_toolchain(llvm_bin)
    verifier = CVerifier(
        VerifierConfig(compiler=toolchain.clang, compile_timeout_s=15.0, run_timeout_s=5.0)
    )

    existing_rows: list[dict[str, Any]] = _load_jsonl_rows(output_path) if resume else []
    excluded_rows: list[dict[str, Any]] = []
    for excl_path in exclude_symbols_paths:
        excluded_rows.extend(_load_jsonl_rows(excl_path))

    registry = SeedRegistry(leak_gate, existing_rows, excluded_rows=excluded_rows)
    target_counts = allocate_category_counts(total_functions)
    existing_by_cat: dict[str, int] = {k: 0 for k in target_counts}
    for row in existing_rows:
        cat = str(row.get("category", ""))
        if cat in existing_by_cat:
            existing_by_cat[cat] += 1

    rng = random.Random(seed_rng)
    work_items: list[tuple[str, str, int]] = []
    for cat_name, target_cnt in target_counts.items():
        spec = CATEGORY_BY_NAME[cat_name]
        needed = max(0, target_cnt - existing_by_cat.get(cat_name, 0))
        for i in range(needed):
            motif = spec.motifs[(existing_by_cat[cat_name] + i) % len(spec.motifs)]
            slot_idx = existing_by_cat[cat_name] + i + 1
            work_items.append((cat_name, motif, slot_idx))
    rng.shuffle(work_items)

    accepted_rows = list(existing_rows)
    file_lock = threading.Lock()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    completed = 0
    failed = 0
    started = time.perf_counter()
    is_resume = resume and output_path.is_file()

    with output_path.open("a" if is_resume else "w", encoding="utf-8") as append_fh:
        with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
            futures = {
                pool.submit(
                    _synthesize_one_slot,
                    category=cat,
                    motif=motif,
                    slot_index=slot_idx,
                    chat_config=chat_config,
                    registry=registry,
                    verifier=verifier,
                    toolchain=toolchain,
                    opt_level=opt_level,
                    max_attempts=max_attempts_per_seed,
                ): (cat, slot_idx)
                for cat, motif, slot_idx in work_items
            }
            for fut in as_completed(futures):
                cat, slot_idx = futures[fut]
                row = fut.result()
                completed += 1
                if row is not None:
                    with file_lock:
                        accepted_rows.append(row)
                        append_fh.write(json.dumps(row) + "\n")
                        append_fh.flush()
                else:
                    failed += 1
                elapsed = time.perf_counter() - started
                print(
                    f"[synth {completed}/{len(work_items)}] cat={cat} slot={slot_idx} "
                    f"accepted={len(accepted_rows)} failed={failed} elapsed={elapsed:.1f}s",
                    flush=True,
                )

    accepted_rows.sort(key=lambda r: str(r["func_id"]))
    _atomic_write_jsonl(output_path, accepted_rows)

    seed_objs = [
        SeedFunction(
            func_id=str(r["func_id"]),
            symbol_name=str(r["symbol_name"]),
            category=str(r["category"]),
            signature=str(r["signature"]),
            reference_c=str(r["reference_c"]),
            test_harness=str(r["test_harness"]),
            expected_tests=int(r["expected_tests"]),
            shared_header="",
        )
        for r in accepted_rows
    ]
    manifest = build_manifest(
        seed_objs,
        opt_levels=("O1", "O2", "O3"),
        target=ELF_TARGET,
        split="train",
    )
    manifest["teacher_model"] = endpoint_spec.model
    write_manifest(manifest, manifest_output_path)
    return accepted_rows


def build_parser() -> argparse.ArgumentParser:
    """Create CLI parser for C11 seed synthesis."""
    parser = argparse.ArgumentParser(
        prog="train_prep.synthesize_seeds",
        description="Synthesize leak-free C11 training seeds using a permissive open-weight model.",
    )
    add_endpoint_cli_args(
        parser,
        "teacher",
        default_base_url="http://127.0.0.1:8083/v1",
        default_model="google/gemma-4-31b-it",
        default_api_key_env="OPENROUTER_API_KEY",
        default_temperature=0.7,
        default_max_tokens=8192,
        default_timeout=300.0,
    )
    parser.add_argument(
        "--concurrency", type=int, default=1, help="Parallel API workers (default: 1)."
    )
    parser.add_argument(
        "--total-functions",
        type=int,
        default=60,
        help="Target number of verified C11 seed functions (default: 60).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/train/seeds_verified.jsonl"),
        help="Destination JSONL path (default: data/train/seeds_verified.jsonl).",
    )
    parser.add_argument(
        "--manifest-output",
        type=Path,
        default=Path("data/train/manifest.json"),
        help="Destination train manifest JSON (default: data/train/manifest.json).",
    )
    parser.add_argument(
        "--manifests",
        type=Path,
        nargs="+",
        default=list(DEFAULT_HOLDOUT_MANIFESTS),
        help="Holdout manifests enforced by the leak gate.",
    )
    parser.add_argument(
        "--exclude-symbols-jsonl",
        action="append",
        type=Path,
        default=None,
        help="Optional JSONL of rejected/excluded seeds whose names & code hashes to avoid.",
    )
    parser.add_argument("--resume", action="store_true", help="Resume from existing output JSONL.")
    parser.add_argument(
        "--max-attempts-per-seed",
        type=int,
        default=4,
        help="Retries per slot (default: 4).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="RNG seed for slot scheduling (default: 42).",
    )
    parser.add_argument(
        "--llvm-bin",
        type=Path,
        default=None,
        help="Optional LLVM binary directory.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for training seed synthesis."""
    args = build_parser().parse_args(argv)
    spec = endpoint_spec_from_args(args, "teacher")
    rows = synthesize_seed_dataset(
        endpoint_spec=spec,
        total_functions=args.total_functions,
        output_path=args.output,
        manifest_output_path=args.manifest_output,
        manifest_paths=args.manifests,
        exclude_symbols_paths=args.exclude_symbols_jsonl or (),
        concurrency=args.concurrency,
        resume=args.resume,
        max_attempts_per_seed=args.max_attempts_per_seed,
        seed_rng=args.seed,
        llvm_bin=args.llvm_bin,
    )
    print(f"Saved {len(rows)} verified training seeds to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
