"""Single-pass FP32 LoRA soup merger for same-base PEFT adapters.

Computes ``W_out = (W_base.float32 + sum_i (w_i * (alpha_i / r_i) * (B_i.float32 @ A_i.float32))).to(dtype)``
in a single FP32 accumulation pass per weight tensor (one final cast to BF16/FP16) so
multi-adapter soups match rank-concatenated vLLM ``--enable-lora`` deltas without
double BF16 quantization drift.
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


def normalize_lora_base_key(lora_key: str) -> tuple[str, str]:
    """Map a PEFT ``*.lora_{A,B}.weight`` tensor key to ``(base_weight_key, half)``."""
    if lora_key.endswith(".lora_A.weight"):
        half = "A"
        stem = lora_key[: -len(".lora_A.weight")]
    elif lora_key.endswith(".lora_B.weight"):
        half = "B"
        stem = lora_key[: -len(".lora_B.weight")]
    else:
        raise ValueError(f"Unsupported LoRA tensor key: {lora_key!r}")
    for prefix in ("base_model.model.", "base_model."):
        if stem.startswith(prefix):
            stem = stem[len(prefix) :]
            break
    return f"{stem}.weight", half


def fold_lora_soup_tensor_fp32(
    base_weight: Any,
    adapter_terms: Sequence[tuple[float, Any, Any]],
    *,
    target_dtype: Any,
) -> Any:
    """Fold ``sum_i eff_scale_i * (B_i @ A_i)`` into ``base_weight`` in single-pass FP32."""
    import torch  # noqa: PLC0415

    acc = base_weight.to(torch.float32)
    for eff_scale, lora_a, lora_b in adapter_terms:
        delta = torch.matmul(lora_b.to(torch.float32), lora_a.to(torch.float32))
        acc = acc + float(eff_scale) * delta
    return acc.to(target_dtype)


def load_adapter_pairs(adapter_dir: Path) -> tuple[float, dict[str, tuple[Any, Any]]]:
    """Load ``(alpha/r, {base_weight_key: (lora_A, lora_B)})`` from a PEFT adapter dir."""
    from safetensors.torch import load_file  # noqa: PLC0415

    cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    base_scale = float(cfg["lora_alpha"]) / float(cfg["r"])
    weights = load_file(str(adapter_dir / "adapter_model.safetensors"))
    by_key: dict[str, dict[str, Any]] = {}
    for k, tensor in weights.items():
        base_k, half = normalize_lora_base_key(k)
        by_key.setdefault(base_k, {})[half] = tensor
    pairs: dict[str, tuple[Any, Any]] = {}
    for base_k, halves in by_key.items():
        if "A" not in halves or "B" not in halves:
            raise ValueError(f"Incomplete LoRA A/B pair for {base_k} in {adapter_dir}")
        pairs[base_k] = (halves["A"], halves["B"])
    return base_scale, pairs


def merge_lora_soup_to_checkpoint(
    *,
    base_model_dir: Path,
    adapters: Sequence[tuple[Path, float]],
    output_dir: Path,
    dtype: str = "bfloat16",
    max_shard_bytes: int = 4_500_000_000,
) -> dict[str, Any]:
    """Merge multiple same-base LoRA adapters into a standalone HF checkpoint in single-pass FP32."""
    import torch  # noqa: PLC0415
    from safetensors import safe_open  # noqa: PLC0415
    from safetensors.torch import save_file  # noqa: PLC0415

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    if dtype not in dtype_map:
        raise ValueError(f"Unsupported dtype {dtype!r}")
    target_dtype = dtype_map[dtype]
    if not adapters:
        raise ValueError("At least one (adapter_dir, weight) pair is required")

    loaded: list[tuple[float, dict[str, tuple[Any, Any]]]] = []
    all_target_keys: set[str] = set()
    for adapter_dir, weight in adapters:
        base_scale, pairs = load_adapter_pairs(adapter_dir)
        loaded.append((float(weight) * base_scale, pairs))
        all_target_keys.update(pairs.keys())

    # Discover base checkpoint safetensors shards
    index_path = base_model_dir / "model.safetensors.index.json"
    if index_path.is_file():
        index_data = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map: Mapping[str, str] = index_data["weight_map"]
        shard_to_keys: dict[str, list[str]] = {}
        for k, shard in weight_map.items():
            shard_to_keys.setdefault(shard, []).append(k)
        shard_files = [(base_model_dir / s, ks) for s, ks in sorted(shard_to_keys.items())]
    else:
        single = base_model_dir / "model.safetensors"
        if not single.is_file():
            raise FileNotFoundError(f"No model.safetensors or index in {base_model_dir}")
        with safe_open(str(single), framework="pt", device="cpu") as f:
            shard_files = [(single, list(f.keys()))]

    output_dir.mkdir(parents=True, exist_ok=True)
    pending_tensors: dict[str, Any] = {}
    pending_bytes = 0
    written_shards: list[tuple[str, list[str]]] = []
    folded_keys: set[str] = set()
    total_size = 0

    def _flush_shard() -> None:
        nonlocal pending_tensors, pending_bytes
        if not pending_tensors:
            return
        shard_idx = len(written_shards) + 1
        tmp_name = f"_tmp_shard_{shard_idx:05d}.safetensors"
        save_file(pending_tensors, str(output_dir / tmp_name))
        written_shards.append((tmp_name, list(pending_tensors.keys())))
        pending_tensors = {}
        pending_bytes = 0

    for shard_path, keys in shard_files:
        with safe_open(str(shard_path), framework="pt", device="cpu") as f:
            for k in keys:
                tensor = f.get_tensor(k)
                if k in all_target_keys:
                    terms = [
                        (eff_scale, pairs[k][0], pairs[k][1])
                        for eff_scale, pairs in loaded
                        if k in pairs
                    ]
                    out_t = fold_lora_soup_tensor_fp32(tensor, terms, target_dtype=target_dtype)
                    folded_keys.add(k)
                else:
                    out_t = tensor
                nbytes = out_t.numel() * out_t.element_size()
                if pending_tensors and pending_bytes + nbytes > max_shard_bytes:
                    _flush_shard()
                pending_tensors[k] = out_t.contiguous()
                pending_bytes += nbytes
                total_size += nbytes
    _flush_shard()

    missing = all_target_keys - folded_keys
    if missing:
        raise RuntimeError(
            f"{len(missing)} LoRA target keys did not match base model weights: "
            f"{sorted(missing)[:5]}"
        )

    # Rename shards cleanly to HF convention
    n_shards = len(written_shards)
    final_weight_map: dict[str, str] = {}
    if n_shards == 1:
        tmp_name, ks = written_shards[0]
        final_name = "model.safetensors"
        (output_dir / tmp_name).rename(output_dir / final_name)
    else:
        for idx, (tmp_name, ks) in enumerate(written_shards, 1):
            final_name = f"model-{idx:05d}-of-{n_shards:05d}.safetensors"
            (output_dir / tmp_name).rename(output_dir / final_name)
            for k in ks:
                final_weight_map[k] = final_name
        (output_dir / "model.safetensors.index.json").write_text(
            json.dumps(
                {"metadata": {"total_size": total_size}, "weight_map": final_weight_map},
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    # Copy tokenizer / config / template sidecar files from base_model_dir
    for fname in (
        "config.json",
        "generation_config.json",
        "chat_template.jinja",
        "processor_config.json",
        "preprocessor_config.json",
        "tokenizer.json",
        "tokenizer.model",
        "tokenizer_config.json",
        "special_tokens_map.json",
    ):
        src = base_model_dir / fname
        if src.is_file():
            shutil.copy2(src, output_dir / fname)

    return {
        "folded_tensors": len(folded_keys),
        "expected_tensors": len(all_target_keys),
        "num_shards": n_shards,
        "total_size_bytes": total_size,
        "dtype": dtype,
    }


def _parse_adapter_spec(spec: str) -> tuple[Path, float]:
    if "=" not in spec:
        raise argparse.ArgumentTypeError(f"Expected <adapter_dir>=<weight>, got {spec!r}")
    path_str, w_str = spec.rsplit("=", 1)
    return Path(path_str), float(w_str)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(
        description="Single-pass FP32 LoRA soup merger for same-base PEFT adapters."
    )
    parser.add_argument("--base-model-dir", type=Path, required=True)
    parser.add_argument(
        "--adapter",
        type=_parse_adapter_spec,
        action="append",
        required=True,
        help="Adapter spec '<dir>=<weight>' (repeatable).",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    args = parser.parse_args(argv)
    stats = merge_lora_soup_to_checkpoint(
        base_model_dir=args.base_model_dir,
        adapters=args.adapter,
        output_dir=args.output_dir,
        dtype=args.dtype,
    )
    print(json.dumps(stats, indent=2))  # noqa: T201
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
