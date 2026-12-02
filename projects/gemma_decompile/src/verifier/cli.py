"""Command-line batch verifier for JSONL decompilation evaluation and scoring."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .models import OptLevel, SanitizerMode, VerificationTask, VerifierConfig
from .verifier import CVerifier


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for ``halo-verify``."""
    parser = argparse.ArgumentParser(
        prog="halo-verify",
        description=(
            "Verify C decompilation candidates from a JSONL file and compute staged rewards."
        ),
    )
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Input JSONL file containing response, func_id, test_harness, and expected_tests.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output JSONL path for verification results (defaults to stdout summary).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Number of parallel verification worker threads.",
    )
    parser.add_argument(
        "--opt-level",
        choices=("O0", "O1", "O2", "O3"),
        default="O2",
        help="Clang optimization level for candidate compilation (default: O2).",
    )
    parser.add_argument(
        "--sanitizers",
        choices=("none", "asan", "asan_ubsan"),
        default="none",
        help="Sanitizer mode for compiled test binaries (default: none).",
    )
    parser.add_argument(
        "--require-fence",
        action="store_true",
        help="Require Markdown code fences when extracting candidate C code.",
    )
    parser.add_argument(
        "--compiler",
        type=str,
        default=None,
        help="Explicit path or name of the clang compiler executable.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run JSONL batch verification and write results / aggregate metrics."""
    parser = build_parser()
    args = parser.parse_args(argv)

    opt_level: OptLevel = args.opt_level
    sanitizers: SanitizerMode = args.sanitizers
    config = VerifierConfig(
        compiler=args.compiler,
        opt_level=opt_level,
        sanitizers=sanitizers,
        require_code_fence=args.require_fence,
    )
    verifier = CVerifier(config=config)

    pairs: list[tuple[str, VerificationTask]] = []
    with args.input.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            response = row.get("response") or row.get("candidate_c") or ""
            task = VerificationTask(
                func_id=str(row["func_id"]),
                test_harness=str(row["test_harness"]),
                expected_tests=int(row["expected_tests"]),
                shared_header=str(row.get("shared_header", "")),
                opt_level=str(row.get("opt_level", "")),
            )
            if not isinstance(response, str):
                raise ValueError(f"Line {line_no}: 'response' must be a string")
            pairs.append((response, task))

    results = verifier.verify_batch(pairs, max_workers=args.workers)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as out_fh:
            for res in results:
                out_fh.write(json.dumps(res.to_dict()) + "\n")

    total = len(results)
    mean_reward = (sum(r.reward for r in results) / total) if total else 0.0
    compiled = sum(1 for r in results if r.compiled)
    full_pass = sum(1 for r in results if r.reward == 1.0)
    summary = {
        "total": total,
        "compiled": compiled,
        "full_pass": full_pass,
        "mean_reward": round(mean_reward, 6),
    }
    sys.stdout.write(json.dumps(summary) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
