#!/usr/bin/env python
"""Self-contained local LoRA alpha-scaling and shard-by-shard BF16 fold helper.

Designed to run with zero Halo core imports (e.g. inside ``halo:vllm-0.32.0-1.3.0`` or local CPU
environments) using only ``torch``, ``safetensors``, and optionally ``huggingface_hub``.

Supports two operations:
1. ``--prepare-scaled-adapter``: stage a copy of a PEFT adapter directory with ``lora_alpha``
   (and any ``alpha_pattern`` entries) scaled by ``--alpha-scale``, preserving ``r`` and keeping
   ``adapter_config.json`` strictly PEFT-valid while recording scaling metadata in
   ``lora_scale_meta.json``.
2. ``--fold-to-merged``: fold a linear PEFT LoRA adapter shard-by-shard into a base HF
   safetensors checkpoint (``W_new = (W_base.float() + scaling * (B @ A)).to(W_base.dtype)``),
   running the matmul on CUDA when available (else CPU), and copy config/tokenizer/template/
   processor files into a clean standalone HF checkpoint directory.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import math
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

_CHECKPOINT_DIR_RE = re.compile(r"^checkpoint-(\d+)$")
_LORA_WEIGHT_KEY_RE = re.compile(
    r"^(?P<module>.+)\.lora_(?P<half>[AB])(?:\.[^.]+)?\.(?P<param>weight|bias)$"
)
_PEFT_BASE_MODEL_PREFIX = "base_model.model."
_ADAPTER_WEIGHT_CANDIDATES: tuple[str, ...] = (
    "adapter_model.safetensors",
    "adapter_model.bin",
)
_IGNORE_PATTERNS: tuple[str, ...] = (
    ".tmp*",
    "*.tmp",
    ".fuse_hidden*",
    ".git",
    "__pycache__",
)
_SKIP_ADAPTER_TRAIN_FILES: frozenset[str] = frozenset(
    {
        "optimizer.pt",
        "scheduler.pt",
        "trainer_state.json",
        "training_args.bin",
        "rng_state.pth",
    }
)
_MERGED_SKIP_ADAPTER_FILES: frozenset[str] = (
    _SKIP_ADAPTER_TRAIN_FILES
    | frozenset(
        {
            "adapter_config.json",
            "adapter_model.safetensors",
            "adapter_model.bin",
            "lora_scale_meta.json",
            "README.md",
        }
    )
)
_BASE_WEIGHT_SUFFIXES: tuple[str, ...] = (
    ".safetensors",
    ".bin",
    ".pt",
    ".pth",
    ".ckpt",
)


@dataclass
class _LinearAdapterTensors:
    """In-memory FP32 LoRA adapter tensors for a single linear module."""

    a: torch.Tensor | None = None
    b: torch.Tensor | None = None
    b_bias: torch.Tensor | None = None


def validate_alpha_scale(alpha_scale: float) -> float:
    """Validate that ``alpha_scale`` is a finite strictly positive float."""
    if not isinstance(alpha_scale, (int, float)) or isinstance(alpha_scale, bool):
        raise ValueError(f"alpha_scale must be numeric, got {alpha_scale!r}")
    val = float(alpha_scale)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"alpha_scale must be finite and > 0, got {alpha_scale!r}")
    return val


def scale_alpha_value(original_alpha: int | float, alpha_scale: float) -> int | float:
    """Scale ``original_alpha`` by ``alpha_scale``, preserving exact integer JSON form when integral."""
    scaled = float(original_alpha) * validate_alpha_scale(alpha_scale)
    rounded_int = round(scaled)
    if abs(scaled - rounded_int) < 1e-9:
        return int(rounded_int)
    return round(scaled, 6)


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


def _should_ignore_name(name: str) -> bool:
    return any(fnmatch.fnmatch(name, pat) for pat in _IGNORE_PATTERNS)


def _match_pattern_key(pattern_map: dict[str, Any], module_name: str) -> str | None:
    """Match PEFT's ``alpha_pattern`` / ``rank_pattern`` lookup (exact suffix or regex match)."""
    if not pattern_map:
        return None
    if module_name in pattern_map:
        return module_name
    for key in pattern_map:
        if module_name.endswith(f".{key}") or module_name == key:
            return key
    for key in pattern_map:
        if re.fullmatch(key, module_name) or re.search(key, module_name):
            return key
    return None


def _compute_scaling(
    config: dict[str, Any],
    module_name: str,
    rank: int,
    *,
    extra_alpha_scale: float = 1.0,
) -> float:
    """Compute effective LoRA scaling factor ``(alpha * extra_alpha_scale) / denom``."""
    alpha_pattern = config.get("alpha_pattern") or {}
    matched = _match_pattern_key(alpha_pattern, module_name)
    raw_alpha = alpha_pattern[matched] if matched is not None else config["lora_alpha"]
    alpha = float(raw_alpha) * validate_alpha_scale(extra_alpha_scale)
    use_rslora = bool(config.get("use_rslora", False))
    denom = math.sqrt(rank) if use_rslora else float(rank)
    return alpha / denom


def prepare_scaled_adapter(
    *,
    adapter_dir: Path,
    output_dir: Path,
    alpha_scale: float,
) -> dict[str, Any]:
    """Copy a PEFT adapter directory to ``output_dir`` with ``lora_alpha`` scaled by ``alpha_scale``.

    Preserves ``r`` and keeps ``adapter_config.json`` strictly PEFT-valid (no extra custom keys),
    writing provenance metadata to ``lora_scale_meta.json``.
    """
    scale = validate_alpha_scale(alpha_scale)
    resolved_src = resolve_adapter_dir(adapter_dir).resolve()
    resolved_dst = output_dir.resolve()
    if resolved_src == resolved_dst:
        raise ValueError(f"output_dir must differ from adapter_dir: {resolved_dst}")

    cfg_path = resolved_src / "adapter_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if "lora_alpha" not in cfg or "r" not in cfg:
        raise ValueError(f"{cfg_path} is missing required 'r' or 'lora_alpha' fields.")

    original_alpha = cfg["lora_alpha"]
    rank = int(cfg["r"])
    new_alpha = scale_alpha_value(original_alpha, scale)
    cfg["lora_alpha"] = new_alpha

    original_alpha_pattern = cfg.get("alpha_pattern")
    if isinstance(original_alpha_pattern, dict) and original_alpha_pattern:
        cfg["alpha_pattern"] = {
            k: scale_alpha_value(v, scale) for k, v in original_alpha_pattern.items()
        }

    if resolved_dst.exists():
        shutil.rmtree(resolved_dst)
    resolved_dst.mkdir(parents=True, exist_ok=True)

    for item in sorted(resolved_src.iterdir()):
        if _should_ignore_name(item.name):
            continue
        if item.name in _SKIP_ADAPTER_TRAIN_FILES or item.name.startswith("rng_state"):
            continue
        if item.name == "adapter_config.json":
            continue
        dst_item = resolved_dst / item.name
        if item.is_file():
            shutil.copyfile(item, dst_item)
        elif item.is_dir():
            shutil.copytree(item, dst_item, ignore=shutil.ignore_patterns(*_IGNORE_PATTERNS))

    (resolved_dst / "adapter_config.json").write_text(
        json.dumps(cfg, indent=2) + "\n",
        encoding="utf-8",
    )

    use_rslora = bool(cfg.get("use_rslora", False))
    denom = math.sqrt(rank) if use_rslora else float(rank)
    meta: dict[str, Any] = {
        "source_adapter_dir": str(resolved_src),
        "output_dir": str(resolved_dst),
        "r": rank,
        "original_lora_alpha": original_alpha,
        "alpha_scale": scale,
        "lora_alpha": new_alpha,
        "use_rslora": use_rslora,
        "effective_scaling": float(new_alpha) / denom,
    }
    (resolved_dst / "lora_scale_meta.json").write_text(
        json.dumps(meta, indent=2) + "\n",
        encoding="utf-8",
    )
    return meta


def resolve_base_model_dir(
    base_model_dir: str | Path,
    *,
    revision: str | None = None,
) -> Path:
    """Resolve a local base checkpoint directory or cached/remote HF Hub model snapshot."""
    candidate = Path(base_model_dir)
    if candidate.is_dir():
        return candidate.resolve()

    repo_id = str(base_model_dir).strip()
    if not repo_id:
        raise ValueError("base_model_dir must not be empty")

    from huggingface_hub import snapshot_download  # noqa: PLC0415

    try:
        cached = snapshot_download(
            repo_id=repo_id,
            revision=revision,
            local_files_only=True,
        )
        return Path(cached).resolve()
    except Exception:
        downloaded = snapshot_download(
            repo_id=repo_id,
            revision=revision,
            local_files_only=False,
        )
        return Path(downloaded).resolve()


def _find_adapter_weight_file(adapter_dir: Path) -> Path:
    for name in _ADAPTER_WEIGHT_CANDIDATES:
        path = adapter_dir / name
        if path.is_file():
            return path
    raise FileNotFoundError(
        f"No adapter weight file ({', '.join(_ADAPTER_WEIGHT_CANDIDATES)}) found in {adapter_dir}"
    )


def _read_adapter_tensors(weight_path: Path) -> dict[str, torch.Tensor]:
    if weight_path.suffix == ".safetensors":
        from safetensors.torch import load_file  # noqa: PLC0415

        return load_file(str(weight_path), device="cpu")
    import torch  # noqa: PLC0415

    loaded = torch.load(str(weight_path), map_location="cpu", weights_only=True)
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected dict state_dict in {weight_path}, got {type(loaded).__name__}")
    return loaded


def _classify_adapter_tensors(
    raw_tensors: dict[str, torch.Tensor],
) -> tuple[dict[str, _LinearAdapterTensors], dict[str, torch.Tensor]]:
    """Split PEFT adapter state dict into per-module linear LoRA pairs and whole-tensor replacements."""
    linear: dict[str, _LinearAdapterTensors] = {}
    replacements: dict[str, torch.Tensor] = {}
    unsupported: list[str] = []

    for key, tensor in raw_tensors.items():
        if ".experts." in key and key.endswith((".lora_A", ".lora_B")):
            unsupported.append(key)
            continue
        name = key.removeprefix(_PEFT_BASE_MODEL_PREFIX)
        match = _LORA_WEIGHT_KEY_RE.match(name)
        if match:
            adapter = linear.setdefault(match.group("module"), _LinearAdapterTensors())
            half = match.group("half")
            param = match.group("param")
            if param == "weight":
                setattr(adapter, half.lower(), tensor.float())
            elif param == "bias" and half == "B":
                adapter.b_bias = tensor.float()
            else:
                unsupported.append(key)
        elif "lora_" in name:
            unsupported.append(key)
        else:
            replacements[name] = tensor

    incomplete = [
        module for module, pair in linear.items() if pair.a is None or pair.b is None
    ]
    if unsupported or incomplete:
        raise ValueError(
            f"Unsupported or incomplete adapter tensors: unsupported={unsupported[:4]}, "
            f"incomplete={incomplete[:4]}"
        )
    return linear, replacements


def _discover_base_shards(base_dir: Path) -> tuple[list[Path], Path | None]:
    """Return ordered safetensors shard paths and optional index JSON path."""
    index_path = base_dir / "model.safetensors.index.json"
    if index_path.is_file():
        index_data = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = index_data.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"Invalid weight_map in {index_path}")
        seen: set[str] = set()
        shards: list[Path] = []
        for shard_rel in weight_map.values():
            if shard_rel not in seen:
                seen.add(shard_rel)
                shard_path = base_dir / shard_rel
                if not shard_path.is_file():
                    raise FileNotFoundError(f"Missing base shard referenced by index: {shard_path}")
                shards.append(shard_path)
        return shards, index_path

    single = base_dir / "model.safetensors"
    if single.is_file():
        return [single], None

    found = sorted(p for p in base_dir.glob("*.safetensors") if p.is_file())
    if not found:
        raise FileNotFoundError(f"No .safetensors shards found in base model dir: {base_dir}")
    return found, None


def _resolve_base_key(module_name: str, suffix: str, base_shapes: dict[str, tuple[int, ...]]) -> str | None:
    """Resolve an adapter's module path + suffix to the exact safetensors key in the base model."""
    candidates = [
        f"{module_name}.{suffix}",
        f"model.{module_name}.{suffix}",
    ]
    if module_name.startswith("model."):
        candidates.append(f"{module_name.removeprefix('model.')}.{suffix}")
    for cand in candidates:
        if cand in base_shapes:
            return cand
    return None


def _select_compute_device(device: str) -> torch.device:
    import torch  # noqa: PLC0415

    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _copy_aux_files(base_dir: Path, adapter_dir: Path, output_dir: Path) -> None:
    """Copy base config/tokenizer/template/processor files and overlay adapter tokenizer files."""
    for item in sorted(base_dir.iterdir()):
        if _should_ignore_name(item.name):
            continue
        if item.name == "model.safetensors.index.json":
            continue
        if item.is_file():
            if item.name.endswith(_BASE_WEIGHT_SUFFIXES):
                continue
            shutil.copyfile(item, output_dir / item.name)
        elif item.is_dir() and item.name not in {".cache", "original_adapter_config"}:
            shutil.copytree(
                item,
                output_dir / item.name,
                ignore=shutil.ignore_patterns(*_IGNORE_PATTERNS),
            )

    for item in sorted(adapter_dir.iterdir()):
        if _should_ignore_name(item.name):
            continue
        if item.name in _MERGED_SKIP_ADAPTER_FILES or item.name.startswith("rng_state"):
            continue
        if item.is_file():
            shutil.copyfile(item, output_dir / item.name)

    orig_cfg_dir = output_dir / "original_adapter_config"
    orig_cfg_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(adapter_dir / "adapter_config.json", orig_cfg_dir / "adapter_config.json")
    scale_meta = adapter_dir / "lora_scale_meta.json"
    if scale_meta.is_file():
        shutil.copyfile(scale_meta, orig_cfg_dir / "lora_scale_meta.json")


def fold_to_merged(
    *,
    base_model_dir: str | Path,
    adapter_dir: Path,
    output_dir: Path,
    alpha_scale: float = 1.0,
    device: str = "auto",
) -> dict[str, Any]:
    """Fold linear LoRA weights shard-by-shard into a standalone merged BF16 safetensors checkpoint."""
    import torch  # noqa: PLC0415
    from safetensors import safe_open  # noqa: PLC0415
    from safetensors.torch import save_file  # noqa: PLC0415

    extra_scale = validate_alpha_scale(alpha_scale)
    resolved_adapter = resolve_adapter_dir(adapter_dir).resolve()
    cfg = json.loads((resolved_adapter / "adapter_config.json").read_text(encoding="utf-8"))
    if cfg.get("use_dora"):
        raise ValueError("DoRA adapters are not supported by fold_lora_local.py")

    resolved_base = resolve_base_model_dir(
        base_model_dir,
        revision=cfg.get("revision"),
    )
    resolved_out = output_dir.resolve()
    if resolved_out in (resolved_base, resolved_adapter):
        raise ValueError(f"output_dir must not overwrite base or adapter dir: {resolved_out}")

    weight_path = _find_adapter_weight_file(resolved_adapter)
    linear_adapters, replacements = _classify_adapter_tensors(_read_adapter_tensors(weight_path))
    shards, index_path = _discover_base_shards(resolved_base)

    # Scan base tensor metadata across shards before writing anything.
    base_shapes: dict[str, tuple[int, ...]] = {}
    for shard_path in shards:
        with safe_open(str(shard_path), framework="pt", device="cpu") as reader:
            for key in reader.keys():  # noqa: SIM118
                base_shapes[key] = tuple(reader.get_slice(key).get_shape())

    # Resolve every adapter target and validate shapes upfront.
    weight_folds: dict[str, tuple[torch.Tensor, torch.Tensor, float]] = {}
    bias_folds: dict[str, tuple[torch.Tensor, float]] = {}
    missing_targets: list[str] = []
    shape_errors: list[str] = []

    for module_name, pair in linear_adapters.items():
        assert pair.a is not None and pair.b is not None
        rank = int(pair.a.shape[0])
        scaling = _compute_scaling(cfg, module_name, rank, extra_alpha_scale=extra_scale)

        base_w_key = _resolve_base_key(module_name, "weight", base_shapes)
        if base_w_key is None:
            missing_targets.append(f"{module_name}.weight")
            continue
        expected_shape = (int(pair.b.shape[0]), int(pair.a.shape[1]))
        if base_shapes[base_w_key] != expected_shape or int(pair.b.shape[1]) != rank:
            shape_errors.append(
                f"{base_w_key}: base={base_shapes[base_w_key]}, "
                f"A={tuple(pair.a.shape)}, B={tuple(pair.b.shape)}"
            )
            continue
        weight_folds[base_w_key] = (pair.a, pair.b, scaling)

        if pair.b_bias is not None:
            base_b_key = _resolve_base_key(module_name, "bias", base_shapes)
            if base_b_key is None:
                missing_targets.append(f"{module_name}.bias")
                continue
            if base_shapes[base_b_key] != tuple(pair.b_bias.shape):
                shape_errors.append(
                    f"{base_b_key}: base={base_shapes[base_b_key]}, "
                    f"lora_B.bias={tuple(pair.b_bias.shape)}"
                )
                continue
            bias_folds[base_b_key] = (pair.b_bias, scaling)

    replacement_folds: dict[str, torch.Tensor] = {}
    for rep_name, rep_tensor in replacements.items():
        stem, sep, leaf = rep_name.rpartition(".")
        rep_key = (
            _resolve_base_key(stem, leaf, base_shapes)
            if sep
            else (rep_name if rep_name in base_shapes else None)
        )
        if rep_key is None:
            missing_targets.append(rep_name)
            continue
        if base_shapes[rep_key] != tuple(rep_tensor.shape):
            shape_errors.append(
                f"{rep_key}: base={base_shapes[rep_key]}, replacement={tuple(rep_tensor.shape)}"
            )
            continue
        replacement_folds[rep_key] = rep_tensor

    if missing_targets or shape_errors:
        raise ValueError(
            f"Adapter/base mismatch before fold: missing={missing_targets[:5]} "
            f"({len(missing_targets)} total), shape_errors={shape_errors[:5]}"
        )

    if resolved_out.exists():
        shutil.rmtree(resolved_out)
    resolved_out.mkdir(parents=True, exist_ok=True)

    compute_dev = _select_compute_device(device)
    folded_count = 0
    total_tensors = 0

    with torch.no_grad():
        for shard_path in shards:
            out_tensors: dict[str, torch.Tensor] = {}
            with safe_open(str(shard_path), framework="pt", device="cpu") as reader:
                shard_meta = reader.metadata()
                for key in reader.keys():  # noqa: SIM118
                    tensor = reader.get_tensor(key)
                    total_tensors += 1
                    if key in weight_folds:
                        lora_a, lora_b, scaling = weight_folds[key]
                        delta = (
                            torch.matmul(
                                lora_b.to(device=compute_dev, dtype=torch.float32),
                                lora_a.to(device=compute_dev, dtype=torch.float32),
                            )
                            * scaling
                        )
                        merged = (
                            tensor.to(device=compute_dev, dtype=torch.float32) + delta
                        ).to(dtype=tensor.dtype)
                        out_tensors[key] = merged.cpu().contiguous()
                        folded_count += 1
                    elif key in bias_folds:
                        lora_b_bias, scaling = bias_folds[key]
                        merged_b = (
                            tensor.to(device=compute_dev, dtype=torch.float32)
                            + lora_b_bias.to(device=compute_dev, dtype=torch.float32) * scaling
                        ).to(dtype=tensor.dtype)
                        out_tensors[key] = merged_b.cpu().contiguous()
                        folded_count += 1
                    elif key in replacement_folds:
                        out_tensors[key] = replacement_folds[key].to(dtype=tensor.dtype).contiguous()
                        folded_count += 1
                    else:
                        out_tensors[key] = tensor

            save_file(
                out_tensors,
                str(resolved_out / shard_path.name),
                metadata=shard_meta or {"format": "pt"},
            )
            del out_tensors
            if compute_dev.type == "cuda":
                torch.cuda.empty_cache()

    if index_path is not None:
        shutil.copyfile(index_path, resolved_out / index_path.name)

    _copy_aux_files(resolved_base, resolved_adapter, resolved_out)

    summary: dict[str, Any] = {
        "base_model_dir": str(resolved_base),
        "adapter_dir": str(resolved_adapter),
        "output_dir": str(resolved_out),
        "device": str(compute_dev),
        "shards": len(shards),
        "total_tensors": total_tensors,
        "folded_tensors": folded_count,
        "r": int(cfg["r"]),
        "lora_alpha": cfg["lora_alpha"],
        "extra_alpha_scale": extra_scale,
    }
    return summary


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for local LoRA scaling and folding."""
    parser = argparse.ArgumentParser(
        prog="projects/gemma_decompile/scripts/train/fold_lora_local.py",
        description=(
            "Stage a scaled PEFT LoRA adapter or fold it shard-by-shard into a standalone "
            "BF16 safetensors checkpoint without Halo core imports."
        ),
    )
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument(
        "--prepare-scaled-adapter",
        action="store_true",
        help="Copy --adapter-dir to --output-dir with lora_alpha scaled by --alpha-scale.",
    )
    mode_group.add_argument(
        "--fold-to-merged",
        action="store_true",
        help="Fold --adapter-dir shard-by-shard into --base-model-dir and write to --output-dir.",
    )
    parser.add_argument(
        "--adapter-dir",
        type=Path,
        required=True,
        help="Input PEFT adapter directory (or parent containing checkpoint-<N>).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output directory for scaled adapter or merged HF checkpoint.",
    )
    parser.add_argument(
        "--alpha-scale",
        type=float,
        default=1.0,
        help="Multiplicative scale applied to lora_alpha (default: 1.0).",
    )
    parser.add_argument(
        "--base-model-dir",
        type=str,
        default=None,
        help="Base model directory or HF Hub repo ID (required with --fold-to-merged).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Compute device for fold matmuls: 'auto', 'cuda', or 'cpu' (default: auto).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for local LoRA scaling and folding."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.prepare_scaled_adapter:
        meta = prepare_scaled_adapter(
            adapter_dir=args.adapter_dir,
            output_dir=args.output_dir,
            alpha_scale=args.alpha_scale,
        )
        print(json.dumps(meta, sort_keys=True), flush=True)  # noqa: T201
        return 0

    if not args.base_model_dir:
        parser.error("--fold-to-merged requires --base-model-dir")
    summary = fold_to_merged(
        base_model_dir=args.base_model_dir,
        adapter_dir=args.adapter_dir,
        output_dir=args.output_dir,
        alpha_scale=args.alpha_scale,
        device=args.device,
    )
    print(json.dumps(summary, sort_keys=True), flush=True)  # noqa: T201
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
