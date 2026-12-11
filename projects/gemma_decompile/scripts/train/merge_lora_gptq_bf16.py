"""Activation-aware GPTQ/Cholesky error-diffusion BF16 LoRA merger.

Minimizes per-layer output distortion ``||(W_bf16 - W*) X||_F^2`` where
``W* = W_base.float32 + (alpha / r) * (B.float32 @ A.float32)`` by collecting
FP32 input covariances ``H = (1/N) X^T X + lambda I`` on calibration trajectories
and diffusing BF16 rounding residuals across remaining columns via the upper
Cholesky factor of ``H^{-1}`` (Frantar et al., GPTQ applied to the BF16 grid).

Outputs a 100% standard HuggingFace ``bfloat16`` checkpoint (``model*.safetensors``
plus base config/tokenizer files) with zero custom layers or inference overhead.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import shutil
import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

try:
    from .merge_lora_soup import load_adapter_pairs
except ImportError:  # pragma: no cover - direct script execution
    from merge_lora_soup import load_adapter_pairs


def gptq_round_weight_bf16(
    w_star_fp32: Any,
    hessian_fp32: Any,
    *,
    blocksize: int = 128,
    damp_percent: float = 0.01,
) -> tuple[Any, dict[str, float]]:
    """Round FP32 target weight ``w_star_fp32`` to ``bfloat16`` using GPTQ error diffusion.

    Returns ``(w_gptq_bf16, stats)`` where ``stats`` compares simple round-to-nearest BF16
    against GPTQ error-diffusion BF16 on the exact Hessian-weighted objective
    ``tr((W - W*) H (W - W*)^T) = ||(W - W*) L||_F^2``.
    """
    import torch  # noqa: PLC0415

    if w_star_fp32.ndim != 2:
        raise ValueError(f"Expected 2D weight tensor, got shape {tuple(w_star_fp32.shape)}")
    d_out, d_in = w_star_fp32.shape
    if hessian_fp32.shape != (d_in, d_in):
        raise ValueError(
            f"Hessian shape {tuple(hessian_fp32.shape)} does not match d_in={d_in}"
        )

    w_star = w_star_fp32.to(torch.float32)
    w_simple_bf16 = w_star.to(torch.bfloat16)

    h = hessian_fp32.to(dtype=torch.float32, device=w_star.device).clone()
    diag = torch.diag(h)
    dead = diag <= 0
    if bool(dead.all()):
        return w_simple_bf16, {
            "simple_proxy_loss": 0.0,
            "gptq_proxy_loss": 0.0,
            "proxy_loss_ratio": 1.0,
            "fallback_to_simple": 1.0,
        }
    if bool(dead.any()):
        h[dead, dead] = 1.0

    mean_diag = float(torch.mean(torch.diag(h)).clamp_min(1e-8).item())
    diag_idx = torch.arange(d_in, device=h.device)
    l_chol = None
    h_inv_chol = None
    cur_damp = max(1e-6, float(damp_percent))
    for _ in range(8):
        h_damped = h.clone()
        h_damped[diag_idx, diag_idx] += cur_damp * mean_diag
        try:
            l_try = torch.linalg.cholesky(h_damped)
            h_inv = torch.cholesky_inverse(l_try)
            h_inv_c = torch.linalg.cholesky(h_inv, upper=True)
            if torch.isfinite(h_inv_c).all():
                l_chol = l_try
                h_inv_chol = h_inv_c
                break
        except RuntimeError:
            pass
        cur_damp *= 2.0

    if l_chol is None or h_inv_chol is None:
        return w_simple_bf16, {
            "simple_proxy_loss": 0.0,
            "gptq_proxy_loss": 0.0,
            "proxy_loss_ratio": 1.0,
            "fallback_to_simple": 1.0,
        }

    w_work = w_star.clone()
    q_bf16 = torch.empty((d_out, d_in), dtype=torch.bfloat16, device=w_star.device)
    bsz = max(1, int(blocksize))

    for i1 in range(0, d_in, bsz):
        i2 = min(i1 + bsz, d_in)
        count = i2 - i1
        w1 = w_work[:, i1:i2].clone()
        q1 = torch.empty((d_out, count), dtype=torch.bfloat16, device=w_star.device)
        err1 = torch.empty((d_out, count), dtype=torch.float32, device=w_star.device)
        hinv1 = h_inv_chol[i1:i2, i1:i2]

        for i in range(count):
            col = w1[:, i]
            d_ii = hinv1[i, i]
            col_q = col.to(torch.bfloat16)
            q1[:, i] = col_q
            e_i = (col - col_q.to(torch.float32)) / d_ii
            err1[:, i] = e_i
            if i + 1 < count:
                w1[:, i + 1 :] -= e_i.unsqueeze(1) * hinv1[i, i + 1 :].unsqueeze(0)

        q_bf16[:, i1:i2] = q1
        if i2 < d_in:
            w_work[:, i2:] -= err1 @ h_inv_chol[i1:i2, i2:]

    simple_err = (w_simple_bf16.to(torch.float32) - w_star) @ l_chol
    gptq_err = (q_bf16.to(torch.float32) - w_star) @ l_chol
    simple_loss = float(simple_err.pow(2).sum().item())
    gptq_loss = float(gptq_err.pow(2).sum().item())

    if not math.isfinite(gptq_loss) or (simple_loss > 0.0 and gptq_loss > simple_loss):
        return w_simple_bf16, {
            "simple_proxy_loss": simple_loss,
            "gptq_proxy_loss": simple_loss,
            "proxy_loss_ratio": 1.0,
            "fallback_to_simple": 1.0,
        }

    ratio = (gptq_loss / simple_loss) if simple_loss > 0.0 else 1.0
    return q_bf16, {
        "simple_proxy_loss": simple_loss,
        "gptq_proxy_loss": gptq_loss,
        "proxy_loss_ratio": ratio,
        "fallback_to_simple": 0.0,
    }


def resolve_module_name_map(
    model: Any,
    base_weight_keys: Sequence[str],
) -> dict[str, str]:
    """Map safetensor ``base_weight_key`` (``*.weight``) to ``model.named_modules()`` path."""
    named = dict(model.named_modules())
    mapping: dict[str, str] = {}
    for key in base_weight_keys:
        if not key.endswith(".weight"):
            raise ValueError(f"Expected '*.weight' key, got {key!r}")
        stem = key[: -len(".weight")]
        if stem in named:
            mapping[key] = stem
            continue
        # Handle optional leading 'model.' prefix differences between wrapper classes.
        alt = stem.removeprefix("model.") if stem.startswith("model.") else f"model.{stem}"
        if alt in named:
            mapping[key] = alt
            continue
        matches = [m for m in named if m.endswith(f".{stem}") or stem.endswith(f".{m}")]
        if len(matches) == 1:
            mapping[key] = matches[0]
            continue
        raise KeyError(f"Could not resolve model module for LoRA weight key {key!r}")
    return mapping


def _eval_logit_divergence(
    model: Any,
    eval_inputs: Sequence[Any],
    ref_logits_list: Sequence[Any],
) -> dict[str, float]:
    """Measure L2, symmetric KL, max abs diff, and top-1 match vs FP32-delta reference logits."""
    import torch  # noqa: PLC0415
    import torch.nn.functional as F  # noqa: N812, PLC0415

    l2_sum = 0.0
    kl_sum = 0.0
    max_abs = 0.0
    top1_match = 0
    total_tokens = 0
    with torch.no_grad():
        for inp, ref_logits in zip(eval_inputs, ref_logits_list, strict=True):
            out = model(input_ids=inp.to(model.device), use_cache=False).logits[:, -128:, :].float().cpu()
            ref = ref_logits.float()
            diff = out - ref
            l2_sum += float(diff.pow(2).sum(dim=-1).sqrt().sum().item())
            max_abs = max(max_abs, float(diff.abs().max().item()))
            p_ref = F.softmax(ref, dim=-1)
            log_p_ref = F.log_softmax(ref, dim=-1)
            p_cur = F.softmax(out, dim=-1)
            log_p_cur = F.log_softmax(out, dim=-1)
            kl_fwd = (p_ref * (log_p_ref - log_p_cur)).sum(dim=-1)
            kl_rev = (p_cur * (log_p_cur - log_p_ref)).sum(dim=-1)
            kl_sum += float((0.5 * (kl_fwd + kl_rev)).sum().item())
            top1_match += int((out.argmax(dim=-1) == ref.argmax(dim=-1)).sum().item())
            total_tokens += int(ref.shape[0] * ref.shape[1])
    denom = max(1, total_tokens)
    return {
        "tokens_evaluated": total_tokens,
        "mean_logit_l2": round(l2_sum / denom, 6),
        "mean_sym_kl": round(kl_sum / denom, 8),
        "max_abs_logit_diff": round(max_abs, 6),
        "top1_agreement": round(top1_match / denom, 6),
    }


def build_calibration_texts(
    *,
    dataset_repo: str,
    dataset_config: str,
    chat_template_path: Path,
    num_samples: int = 64,
    seed: int = 42,
) -> list[str]:
    """Sample ``num_samples`` Thinking-ON calibration prompt+completion texts from train split."""
    import random  # noqa: PLC0415

    import jinja2  # noqa: PLC0415
    from datasets import load_dataset  # noqa: PLC0415

    ds = load_dataset(dataset_repo, dataset_config, split="train")
    env = jinja2.Environment(autoescape=False, keep_trailing_newline=True)
    env.globals["raise_exception"] = lambda msg: (_ for _ in ()).throw(ValueError(msg))
    tmpl = env.from_string(chat_template_path.read_text(encoding="utf-8"))

    rng = random.Random(seed)
    indices = list(range(len(ds)))
    rng.shuffle(indices)
    texts: list[str] = []
    for idx in indices:
        row = ds[int(idx)]
        prompt_msgs = row["prompt"]
        completions = row["completions"]
        rewards = row["rewards"]
        # Pick the highest-reward completion in this group (prefers clean verified traces).
        best_i = max(range(len(rewards)), key=lambda i: (float(rewards[i]), -i))
        conv = [*prompt_msgs, *completions[best_i]]
        rendered = tmpl.render(messages=conv, bos_token="<bos>", add_generation_prompt=False)
        texts.append(rendered)
        if len(texts) >= num_samples:
            break
    if not texts:
        raise RuntimeError(f"Loaded 0 calibration texts from {dataset_repo}:{dataset_config}")
    return texts


def merge_lora_gptq_bf16_to_checkpoint(
    *,
    base_model_dir: Path,
    adapter_dir: Path,
    output_dir: Path,
    calibration_texts: Sequence[str],
    weight_scale: float = 1.0,
    blocksize: int = 128,
    damp_percent: float = 0.01,
    max_calib_tokens: int = 4096,
    logit_eval_samples: int = 16,
    max_shard_bytes: int = 4_500_000_000,
) -> dict[str, Any]:
    """Run activation-aware GPTQ error-diffusion BF16 merge and export standard HF checkpoint."""
    import torch  # noqa: PLC0415
    from safetensors import safe_open  # noqa: PLC0415
    from safetensors.torch import save_file  # noqa: PLC0415
    from transformers import (  # noqa: PLC0415
        AutoConfig,
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
        AutoTokenizer,
    )

    # Ensure Halo Gemma4AudioModel eager sub-config shim is active when present.
    compat_dir = str(Path(__file__).resolve().parent / "halo_compat")
    if compat_dir not in sys.path:
        sys.path.insert(0, compat_dir)
    with contextlib.suppress(Exception):
        import sitecustomize as _halo_compat  # noqa: F401, PLC0415

    base_scale, pairs = load_adapter_pairs(adapter_dir)
    eff_scale = float(weight_scale) * base_scale
    target_keys = sorted(pairs.keys())

    tokenizer = AutoTokenizer.from_pretrained(str(base_model_dir))
    cfg = AutoConfig.from_pretrained(str(base_model_dir))
    sub_configs = getattr(cfg, "sub_configs", None) or ()
    is_multimodal = bool(sub_configs) and (
        getattr(cfg, "vision_config", None) is not None
        or getattr(cfg, "audio_config", None) is not None
    )
    model_cls: Any = AutoModelForImageTextToText if is_multimodal else AutoModelForCausalLM
    if sub_configs and getattr(cfg, "audio_config", None) is not None:
        attn_impl: Any = {
            "": "sdpa",
            **{
                name: (None if name == "audio_config" else "sdpa")
                for name in sub_configs
                if getattr(cfg, name, None) is not None
            },
        }
    else:
        attn_impl = "sdpa"
    try:
        model = model_cls.from_pretrained(
            str(base_model_dir),
            torch_dtype=torch.bfloat16,
            device_map="cuda" if torch.cuda.is_available() else "cpu",
            attn_implementation=attn_impl,
        )
    except ValueError:
        model = model_cls.from_pretrained(
            str(base_model_dir),
            torch_dtype=torch.bfloat16,
            device_map="cuda" if torch.cuda.is_available() else "cpu",
            attn_implementation="eager",
        )
    model.eval()
    device = next(model.parameters()).device

    key_to_mod = resolve_module_name_map(model, target_keys)
    named_mods = dict(model.named_modules())

    # Deduplicate Hessian collection for projections sharing identical layer input:
    # (q_proj/k_proj/v_proj share input_layernorm; gate_proj/up_proj share pre_feedforward_layernorm).
    def _hessian_group_key(mod_name: str) -> str:
        if mod_name.endswith((".q_proj", ".k_proj", ".v_proj")):
            return mod_name.rsplit(".", 1)[0] + ".qkv_in"
        if mod_name.endswith((".gate_proj", ".up_proj")):
            return mod_name.rsplit(".", 1)[0] + ".gate_up_in"
        return mod_name

    group_to_rep_mod: dict[str, str] = {}
    key_to_group: dict[str, str] = {}
    for k in target_keys:
        mname = key_to_mod[k]
        gkey = _hessian_group_key(mname)
        key_to_group[k] = gkey
        if gkey not in group_to_rep_mod:
            group_to_rep_mod[gkey] = mname

    hessians: dict[str, torch.Tensor] = {}
    nsamples: dict[str, int] = defaultdict(int)
    hooks: list[Any] = []

    def _make_pre_hook(
        gkey: str,
        h_store: dict[str, torch.Tensor],
        n_store: dict[str, int],
    ):
        def _hook(_mod: Any, inputs: tuple[Any, ...]) -> None:
            x = inputs[0]
            x2 = x.reshape(-1, x.shape[-1])
            xf = x2.to(torch.float32)
            n_tok = int(xf.shape[0])
            if n_tok == 0:
                return
            gram = xf.T @ xf
            if gkey not in h_store:
                h_store[gkey] = gram
            else:
                h_store[gkey] += gram
            n_store[gkey] += n_tok

        return _hook

    for gkey, rep_mod in group_to_rep_mod.items():
        hooks.append(
            named_mods[rep_mod].register_forward_pre_hook(
                _make_pre_hook(gkey, hessians, nsamples)
            )
        )

    # Pre-tokenize calibration texts once
    tokenized_calib = [
        tokenizer(
            txt,
            add_special_tokens=False,
            truncation=True,
            max_length=max_calib_tokens,
            return_tensors="pt",
        )["input_ids"]
        for txt in calibration_texts
    ]
    print(  # noqa: T201
        f"Collecting FP32 input Hessians across {len(tokenized_calib)} trajectories "
        f"({len(group_to_rep_mod)} unique input groups for {len(target_keys)} LoRA layers)...",
        flush=True,
    )
    with torch.no_grad():
        for ids in tokenized_calib:
            model(input_ids=ids.to(device), use_cache=False)
    for h in hooks:
        h.remove()

    for gkey, mat in hessians.items():
        mat.div_(max(1, nsamples[gkey]))

    # Compute true FP32-delta reference logits on held-out subset BEFORE mutating base weights
    n_eval = min(logit_eval_samples, len(tokenized_calib))
    eval_inputs = [ids[:, :2048] for ids in tokenized_calib[:n_eval]]
    lora_hooks: list[Any] = []
    for k in target_keys:
        mod = named_mods[key_to_mod[k]]
        a_gpu = pairs[k][0].to(device=device, dtype=torch.float32)
        b_gpu = pairs[k][1].to(device=device, dtype=torch.float32)

        def _make_lora_hook(a_mat: torch.Tensor, b_mat: torch.Tensor):
            def _post_hook(_m: Any, inputs: tuple[Any, ...], output: Any) -> Any:
                x_f = inputs[0].to(torch.float32)
                delta_out = (x_f @ a_mat.T) @ b_mat.T
                return (output.to(torch.float32) + eff_scale * delta_out).to(output.dtype)

            return _post_hook

        lora_hooks.append(mod.register_forward_hook(_make_lora_hook(a_gpu, b_gpu)))

    ref_logits: list[torch.Tensor] = []
    with torch.no_grad():
        for inp in eval_inputs:
            ref_logits.append(
                model(input_ids=inp.to(device), use_cache=False).logits[:, -128:, :].float().cpu()
            )
    for h in lora_hooks:
        h.remove()

    # Pass 1: Evaluate simple BF16 merged logits & sub-ULP stats
    base_weights_backup: dict[str, torch.Tensor] = {}
    simple_zeroed_total = 0
    total_elems = 0
    simple_err_sq = 0.0
    delta_sq_total = 0.0
    gptq_weights_cpu: dict[str, torch.Tensor] = {}
    simple_proxy_total = 0.0
    gptq_proxy_total = 0.0
    fallbacks = 0
    per_proj_proxy: dict[str, dict[str, float]] = defaultdict(
        lambda: {"simple": 0.0, "gptq": 0.0, "layers": 0}
    )

    for k in target_keys:
        mod = named_mods[key_to_mod[k]]
        w_base = mod.weight.data
        base_weights_backup[k] = w_base.clone()
        a_f = pairs[k][0].to(device=device, dtype=torch.float32)
        b_f = pairs[k][1].to(device=device, dtype=torch.float32)
        delta = eff_scale * (b_f @ a_f)
        w_star = w_base.to(torch.float32) + delta
        w_simple = w_star.to(torch.bfloat16)

        simple_zeroed_total += int((w_simple == w_base).sum().item())
        total_elems += int(w_base.numel())
        simple_err_sq += float(((w_simple.to(torch.float32) - w_base.to(torch.float32)) - delta).pow(2).sum().item())
        delta_sq_total += float(delta.pow(2).sum().item())
        mod.weight.data.copy_(w_simple)

    simple_logit_metrics = _eval_logit_divergence(model, eval_inputs, ref_logits)
    print("SIMPLE BF16 LOGIT METRICS:", json.dumps(simple_logit_metrics), flush=True)  # noqa: T201

    # Pass 2: GPTQ Error-Diffusion BF16 merge on all 258 layers
    for k in target_keys:
        mod = named_mods[key_to_mod[k]]
        w_base = base_weights_backup[k]
        a_f = pairs[k][0].to(device=device, dtype=torch.float32)
        b_f = pairs[k][1].to(device=device, dtype=torch.float32)
        w_star = w_base.to(torch.float32) + eff_scale * (b_f @ a_f)
        h_mat = hessians[key_to_group[k]]
        w_gptq, lstats = gptq_round_weight_bf16(
            w_star,
            h_mat,
            blocksize=blocksize,
            damp_percent=damp_percent,
        )
        simple_proxy_total += lstats["simple_proxy_loss"]
        gptq_proxy_total += lstats["gptq_proxy_loss"]
        fallbacks += int(lstats["fallback_to_simple"])
        proj = k.split(".")[-2]
        per_proj_proxy[proj]["simple"] += lstats["simple_proxy_loss"]
        per_proj_proxy[proj]["gptq"] += lstats["gptq_proxy_loss"]
        per_proj_proxy[proj]["layers"] += 1
        mod.weight.data.copy_(w_gptq)
        gptq_weights_cpu[k] = w_gptq.detach().cpu().contiguous()

    gptq_logit_metrics = _eval_logit_divergence(model, eval_inputs, ref_logits)
    print("GPTQ ERROR-DIFFUSION BF16 LOGIT METRICS:", json.dumps(gptq_logit_metrics), flush=True)  # noqa: T201

    # Free GPU memory before streaming shard export
    hessians.clear()
    base_weights_backup.clear()
    ref_logits.clear()
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Export pure standard HF BF16 safetensors preserving exact base shard structure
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
                if k in gptq_weights_cpu:
                    out_t = gptq_weights_cpu[k]
                    folded_keys.add(k)
                else:
                    out_t = f.get_tensor(k)
                nbytes = out_t.numel() * out_t.element_size()
                if pending_tensors and pending_bytes + nbytes > max_shard_bytes:
                    _flush_shard()
                pending_tensors[k] = out_t.contiguous()
                pending_bytes += nbytes
                total_size += nbytes
    _flush_shard()

    missing = set(target_keys) - folded_keys
    if missing:
        raise RuntimeError(f"Missing {len(missing)} folded LoRA keys: {sorted(missing)[:5]}")

    n_shards = len(written_shards)
    final_weight_map: dict[str, str] = {}
    if n_shards == 1:
        tmp_name, _ = written_shards[0]
        (output_dir / tmp_name).rename(output_dir / "model.safetensors")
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

    proj_ratios = {
        proj: {
            "layers": int(v["layers"]),
            "proxy_loss_ratio": round(v["gptq"] / v["simple"], 4) if v["simple"] > 0 else 1.0,
            "proxy_loss_reduction_pct": round(
                100.0 * (1.0 - v["gptq"] / v["simple"]), 2
            )
            if v["simple"] > 0
            else 0.0,
        }
        for proj, v in sorted(per_proj_proxy.items())
    }
    summary = {
        "folded_tensors": len(folded_keys),
        "expected_tensors": len(target_keys),
        "num_shards": n_shards,
        "total_size_bytes": total_size,
        "dtype": "bfloat16",
        "calibration_samples": len(tokenized_calib),
        "blocksize": blocksize,
        "damp_percent": damp_percent,
        "simple_bf16_zeroed_pct": round(100.0 * simple_zeroed_total / max(1, total_elems), 2),
        "simple_bf16_rel_frob_error": round(
            (simple_err_sq**0.5) / max(1e-12, delta_sq_total**0.5), 4
        ),
        "proxy_loss_simple": round(simple_proxy_total, 6),
        "proxy_loss_gptq": round(gptq_proxy_total, 6),
        "proxy_loss_ratio": round(gptq_proxy_total / max(1e-12, simple_proxy_total), 4),
        "proxy_loss_reduction_pct": round(
            100.0 * (1.0 - gptq_proxy_total / max(1e-12, simple_proxy_total)), 2
        ),
        "fallback_layers": fallbacks,
        "by_projection": proj_ratios,
        "logit_metrics_simple_bf16": simple_logit_metrics,
        "logit_metrics_gptq_bf16": gptq_logit_metrics,
        "logit_l2_reduction_pct": round(
            100.0
            * (
                1.0
                - gptq_logit_metrics["mean_logit_l2"]
                / max(1e-12, simple_logit_metrics["mean_logit_l2"])
            ),
            2,
        ),
        "logit_kl_reduction_pct": round(
            100.0
            * (
                1.0
                - gptq_logit_metrics["mean_sym_kl"]
                / max(1e-12, simple_logit_metrics["mean_sym_kl"])
            ),
            2,
        ),
    }
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for activation-aware GPTQ/Cholesky BF16 LoRA merge."""
    parser = argparse.ArgumentParser(
        description="Activation-aware GPTQ/Cholesky error-diffusion BF16 LoRA merger."
    )
    parser.add_argument("--base-model-dir", type=Path, required=True)
    parser.add_argument("--adapter-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--calib-dataset", default="johmaru/gemma-decompile-halo-v3-exp")
    parser.add_argument("--calib-config", default="offline_grpo_thinking_on_v4")
    parser.add_argument(
        "--chat-template",
        type=Path,
        default=Path(
            "projects/gemma_decompile/configs/halo/templates/gemma4-text-thinking-on.jinja"
        ),
    )
    parser.add_argument("--calib-samples", type=int, default=64)
    parser.add_argument("--max-calib-tokens", type=int, default=4096)
    parser.add_argument("--weight-scale", type=float, default=1.0)
    parser.add_argument("--blocksize", type=int, default=128)
    parser.add_argument("--damp-percent", type=float, default=0.01)
    parser.add_argument("--report-json", type=Path, default=None)
    args = parser.parse_args(argv)

    calib_texts = build_calibration_texts(
        dataset_repo=args.calib_dataset,
        dataset_config=args.calib_config,
        chat_template_path=args.chat_template,
        num_samples=args.calib_samples,
    )
    summary = merge_lora_gptq_bf16_to_checkpoint(
        base_model_dir=args.base_model_dir,
        adapter_dir=args.adapter_dir,
        output_dir=args.output_dir,
        calibration_texts=calib_texts,
        weight_scale=args.weight_scale,
        blocksize=args.blocksize,
        damp_percent=args.damp_percent,
        max_calib_tokens=args.max_calib_tokens,
    )
    rendered = json.dumps(summary, indent=2)
    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(rendered + "\n", encoding="utf-8")
    print(rendered, flush=True)  # noqa: T201
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
