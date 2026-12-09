#!/usr/bin/env python
"""Merge Stage-1 SFT LoRA adapters into the base model before GRPO or vLLM serving.

Wraps Halo's ``scripts/after_training/merge_peft_adapters.py`` without modifying Halo core
and validates the standalone merged checkpoint.

Example:
    python projects/gemma_decompile/scripts/train/merge_sft_lora.py \\
        --adapter-dir checkpoints/sft-gemma4-e4b-lora \\
        --output-dir checkpoints/sft-gemma4-e4b-merged
"""

from __future__ import annotations

import argparse
import contextlib
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

try:
    from .fold_lora_local import prepare_scaled_adapter, validate_alpha_scale
except ImportError:  # pragma: no cover - direct script execution
    from fold_lora_local import prepare_scaled_adapter, validate_alpha_scale

_VALID_DTYPES: tuple[str, ...] = ("bfloat16", "float16", "float32")
_DEFAULT_HALO_DIR: Path = Path(__file__).resolve().parents[4]
_CHECKPOINT_DIR_RE = re.compile(r"^checkpoint-(\d+)$")


def resolve_adapter_dir(adapter_dir: Path) -> Path:
    """Resolve ``adapter_dir`` or its latest ``checkpoint-<N>`` subdir with ``adapter_config.json``."""
    if not adapter_dir.is_dir():
        raise FileNotFoundError(f"Adapter directory not found: {adapter_dir}")
    if (adapter_dir / "adapter_config.json").is_file():
        return adapter_dir

    candidates: list[tuple[int, Path]] = []
    for entry in adapter_dir.iterdir():
        if not entry.is_dir():
            continue
        match = _CHECKPOINT_DIR_RE.fullmatch(entry.name)
        if match and (entry / "adapter_config.json").is_file():
            candidates.append((int(match.group(1)), entry))

    if not candidates:
        raise FileNotFoundError(
            f"No adapter_config.json found in {adapter_dir} or any checkpoint-<N> subdirectory."
        )
    candidates.sort(key=lambda item: item[0])
    return candidates[-1][1]


def build_merge_command(
    *,
    adapter_dir: Path,
    output_dir: Path,
    halo_dir: Path = _DEFAULT_HALO_DIR,
    dtype: str = "bfloat16",
    device_map: str | None = None,
    streaming: bool = False,
    fp32_norms: bool = False,
    python_executable: str = sys.executable,
) -> tuple[list[str], dict[str, str]]:
    """Build the subprocess command and PYTHONPATH env for Halo's PEFT merge tool."""
    merge_script = halo_dir / "scripts" / "after_training" / "merge_peft_adapters.py"
    if not merge_script.is_file():
        raise FileNotFoundError(f"Halo merge script not found: {merge_script}")
    if dtype not in _VALID_DTYPES:
        raise ValueError(f"Unsupported dtype {dtype!r}; choose from {_VALID_DTYPES}")
    if streaming and (device_map or fp32_norms):
        raise ValueError("--streaming cannot be combined with --device-map or --fp32-norms")

    cmd = [
        python_executable,
        str(merge_script),
        "--adapter_dir",
        str(adapter_dir),
        "--output_dir",
        str(output_dir),
        "--dtype",
        dtype,
    ]
    if device_map:
        cmd.extend(["--device_map", device_map])
    if streaming:
        cmd.append("--streaming")
    if fp32_norms:
        cmd.append("--fp32_norms")

    env = dict(os.environ)
    halo_abs = str(halo_dir.resolve())
    prev_py_path = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{halo_abs}{os.pathsep}{prev_py_path}" if prev_py_path else halo_abs
    return cmd, env


def verify_merged_checkpoint(output_dir: Path) -> None:
    """Validate that ``output_dir`` is a standalone merged HF checkpoint with no PEFT adapter."""
    if not output_dir.is_dir():
        raise FileNotFoundError(f"Merged checkpoint directory does not exist: {output_dir}")
    if not (output_dir / "config.json").is_file():
        raise RuntimeError(f"Merged checkpoint is missing config.json: {output_dir}")
    if (output_dir / "adapter_model.safetensors").exists() or (
        output_dir / "adapter_config.json"
    ).exists():
        raise RuntimeError(
            f"Merged output directory still contains unmerged PEFT adapter artifacts: {output_dir}"
        )
    has_weights = (output_dir / "model.safetensors.index.json").is_file() or any(
        output_dir.glob("model*.safetensors")
    )
    if not has_weights:
        raise RuntimeError(f"Merged checkpoint has no model*.safetensors files: {output_dir}")
    has_tokenizer = any(
        (output_dir / name).is_file()
        for name in ("tokenizer.json", "tokenizer.model", "tokenizer_config.json")
    )
    if not has_tokenizer:
        raise RuntimeError(f"Merged checkpoint is missing tokenizer files: {output_dir}")


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for Stage-1 SFT LoRA merging."""
    parser = argparse.ArgumentParser(
        prog="projects/gemma_decompile/scripts/train/merge_sft_lora.py",
        description="Merge Stage-1 SFT PEFT LoRA weights into a standalone checkpoint via Halo.",
    )
    parser.add_argument(
        "--adapter-dir",
        type=Path,
        default=Path("checkpoints/sft-gemma4-e4b-lora"),
        help="Input Stage-1 PEFT adapter directory (default: checkpoints/sft-gemma4-e4b-lora).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("checkpoints/sft-gemma4-e4b-merged"),
        help="Output standalone checkpoint directory (default: checkpoints/sft-gemma4-e4b-merged).",
    )
    parser.add_argument(
        "--halo-dir",
        type=Path,
        default=_DEFAULT_HALO_DIR,
        help="Path to whitecircle/halo repository root (default: auto-detected).",
    )
    parser.add_argument(
        "--dtype",
        choices=_VALID_DTYPES,
        default="bfloat16",
        help="Target merged tensor dtype (default: bfloat16).",
    )
    parser.add_argument(
        "--device-map",
        default=None,
        help="Optional HuggingFace device_map (e.g. 'auto' or 'cpu').",
    )
    parser.add_argument(
        "--streaming",
        action="store_true",
        help="Fold weights shard-by-shard using Halo streaming merge.",
    )
    parser.add_argument(
        "--fp32-norms",
        action="store_true",
        help="Keep normalization parameters in fp32.",
    )
    parser.add_argument(
        "--lora-alpha-scale",
        type=float,
        default=1.0,
        help=(
            "Optional multiplicative scale applied to adapter_config.json lora_alpha in a "
            "temporary staged copy before calling Halo merge_peft_adapters.py (default: 1.0)."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print resolved Halo merge command and exit without running.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for merging SFT LoRA adapters before GRPO training or vLLM serving."""
    args = build_parser().parse_args(argv)
    alpha_scale = validate_alpha_scale(args.lora_alpha_scale)
    resolved_adapter_dir = args.adapter_dir
    if not args.dry_run:
        resolved_adapter_dir = resolve_adapter_dir(args.adapter_dir)
    elif args.adapter_dir.is_dir():
        try:
            resolved_adapter_dir = resolve_adapter_dir(args.adapter_dir)
        except FileNotFoundError:
            resolved_adapter_dir = args.adapter_dir

    with contextlib.ExitStack() as stack:
        merge_adapter_dir = resolved_adapter_dir
        if alpha_scale != 1.0:
            if args.dry_run:
                print(  # noqa: T201
                    f"DRY-RUN note: would stage scaled adapter copy (lora_alpha_scale={alpha_scale}) "
                    f"from {resolved_adapter_dir}"
                )
            else:
                tmp_root = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="scaled_lora_")))
                staged_dir = tmp_root / "adapter"
                meta = prepare_scaled_adapter(
                    adapter_dir=resolved_adapter_dir,
                    output_dir=staged_dir,
                    alpha_scale=alpha_scale,
                )
                print(  # noqa: T201
                    f"Staged scaled adapter at {staged_dir}: "
                    f"lora_alpha {meta['original_lora_alpha']} -> {meta['lora_alpha']} "
                    f"(r={meta['r']}, scale={alpha_scale})"
                )
                merge_adapter_dir = staged_dir

        cmd, env = build_merge_command(
            adapter_dir=merge_adapter_dir,
            output_dir=args.output_dir,
            halo_dir=args.halo_dir,
            dtype=args.dtype,
            device_map=args.device_map,
            streaming=args.streaming,
            fp32_norms=args.fp32_norms,
        )
        if args.dry_run:
            print("DRY-RUN command:", " ".join(cmd))  # noqa: T201
            return 0

        subprocess.run(cmd, env=env, check=True)
    verify_merged_checkpoint(args.output_dir)
    print(f"Verified standalone merged checkpoint at: {args.output_dir}")  # noqa: T201
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
