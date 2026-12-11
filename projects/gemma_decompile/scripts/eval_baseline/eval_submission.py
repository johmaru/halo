"""Reproducible one-command submission evaluator for White Circle Halo Competition (`ft-gemma`).

Scores any Gemma-4 decompilation model on both ``standard`` (216 tasks) and ``hard`` (24 tasks)
holdout suites from ``johmaru/gemma-decompile-eval``, with zero extra package installations and
no required tokens once public.

Backends:
- ``vllm`` (auto-selected when ``vllm`` is on ``PATH``): launches a local BF16 vLLM OpenAI server
  with ``gemma4-text-thinking-toggle.jinja`` (Thinking OFF), evaluates via OpenAI API, and shuts
  the server down cleanly on exit.
- ``hf`` (auto-selected on the public Halo training image where ``vllm`` is absent): runs batched
  BF16 ``transformers`` generation with ``gemma4-text-thinking-toggle.jinja`` and verifies via
  ``CVerifier`` (``clang`` if available, otherwise preinstalled ``gcc``).

Examples:
    # Single model, single seed (judge rerun command):
    python projects/gemma_decompile/scripts/eval_baseline/eval_submission.py \\
        --model johmaru/gemma4-e4b-decompile-grpo-v2-a05-merged \\
        --seed 42 --output-dir /tmp/halo_decompile_eval

    # Side-by-side 3-repeat Base vs Final benchmark in one job:
    python projects/gemma_decompile/scripts/eval_baseline/eval_submission.py \\
        --baseline-model google/gemma-4-E4B-it \\
        --model johmaru/gemma4-e4b-decompile-grpo-v2-a05-merged \\
        --seeds 42,43,44 --output-dir /tmp/halo_decompile_eval
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import random
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

# Self-bootstrap import paths so judges can run straight from repo root with no PYTHONPATH.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_SRC_ROOT = _PROJECT_ROOT / "src"
for _p in (str(_PROJECT_ROOT), str(_SRC_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from prompts.decompile import build_decompile_messages  # noqa: E402
from verifier.models import VerificationTask, VerifierConfig  # noqa: E402
from verifier.verifier import CVerifier  # noqa: E402

from scripts.eval_baseline.evaluate import (  # noqa: E402
    _infer_symbol_name,
    evaluate_rows,
    load_eval_dataset,
)
from scripts.eval_baseline.openai_client import (  # noqa: E402
    OpenAIChatConfig,
    call_chat_completion,
)

DEFAULT_EVAL_DATASET = "johmaru/gemma-decompile-eval"
DEFAULT_CHAT_TEMPLATE = (
    _PROJECT_ROOT / "configs" / "halo" / "templates" / "gemma4-text-thinking-toggle.jinja"
)
DEFAULT_THINKING_ON_TEMPLATE = (
    _PROJECT_ROOT / "configs" / "halo" / "templates" / "gemma4-text-thinking-on.jinja"
)
DEFAULT_THINKING_OFF_MAX_MODEL_LEN = 24576
DEFAULT_THINKING_ON_MAX_MODEL_LEN = 24576
DEFAULT_THINKING_OFF_MAX_TOKENS = 8192
DEFAULT_THINKING_ON_MAX_TOKENS = 16384
DEFAULT_OUTPUT_DIR = Path("/tmp/halo_decompile_eval")
_TRAILING_STOP_TOKENS: tuple[str, ...] = ("<turn|>", "<eos>", "<pad>", "<end_of_turn>")
METRIC_KEYS: tuple[str, ...] = (
    "pass_rate",
    "perfect_clean_rate",
    "zero_warning_rate",
    "compile_rate",
    "mean_reward",
    "truncation_rate",
)


def parse_seeds_arg(seed: int | None, seeds_csv: str | None) -> list[int]:
    """Parse ``--seed`` or comma-separated ``--seeds`` into a non-empty list of integer seeds."""
    if seeds_csv is not None and seeds_csv.strip():
        parsed: list[int] = []
        for item in seeds_csv.split(","):
            s = item.strip()
            if not s:
                continue
            parsed.append(int(s))
        if not parsed:
            raise ValueError("--seeds must contain at least one integer seed")
        return parsed
    return [42 if seed is None else int(seed)]


def compute_safe_max_tokens(
    requested_max_tokens: int,
    prompt_tokens: int,
    max_model_len: int,
    *,
    margin: int = 64,
    min_tokens: int = 256,
) -> int:
    """Clamp generation tokens so ``prompt_tokens + max_tokens`` stays safely under ``max_model_len``."""
    if requested_max_tokens < 1:
        raise ValueError(f"requested_max_tokens must be >= 1, got {requested_max_tokens}")
    available = max_model_len - max(0, prompt_tokens) - max(0, margin)
    if available <= 0:
        return min(requested_max_tokens, min_tokens)
    return min(requested_max_tokens, max(min(requested_max_tokens, min_tokens), available))


def strip_trailing_stop_tokens(text: str) -> str:
    """Strip only trailing turn/EOS/pad markers while preserving ``<|channel>`` delimiters."""
    cleaned = text
    while True:
        stripped = cleaned.rstrip()
        removed = False
        for tok in _TRAILING_STOP_TOKENS:
            if stripped.endswith(tok):
                cleaned = stripped[: -len(tok)]
                removed = True
                break
        if not removed:
            return cleaned


def resolve_eval_defaults(
    *,
    thinking_on: bool,
    chat_template: Path | None,
    max_tokens: int | None,
    max_model_len: int | None,
) -> tuple[Path, int, int]:
    """Resolve mode-aware defaults for chat template, generation budget, and context length."""
    resolved_template = (
        chat_template
        if chat_template is not None
        else (DEFAULT_THINKING_ON_TEMPLATE if thinking_on else DEFAULT_CHAT_TEMPLATE)
    )
    resolved_max_tokens = (
        max_tokens
        if max_tokens is not None
        else (DEFAULT_THINKING_ON_MAX_TOKENS if thinking_on else DEFAULT_THINKING_OFF_MAX_TOKENS)
    )
    resolved_max_model_len = (
        max_model_len
        if max_model_len is not None
        else (
            DEFAULT_THINKING_ON_MAX_MODEL_LEN
            if thinking_on
            else DEFAULT_THINKING_OFF_MAX_MODEL_LEN
        )
    )
    if resolved_max_tokens >= resolved_max_model_len:
        raise ValueError(
            f"max_tokens ({resolved_max_tokens}) must be smaller than "
            f"max_model_len ({resolved_max_model_len})"
        )
    return resolved_template, resolved_max_tokens, resolved_max_model_len


def _is_full_pass(rec: Mapping[str, Any]) -> bool:
    if rec.get("api_error"):
        return False
    if str(rec.get("finish_reason") or "").strip().lower() == "length":
        return False
    tot = int(rec.get("total_cases") or 0)
    passed = int(rec.get("passed_cases") or 0)
    return str(rec.get("status") or "") == "ok" and tot > 0 and passed == tot


def _is_perfect_clean(rec: Mapping[str, Any]) -> bool:
    """True iff full pass + 0 warnings + Ghidra-clean + reward == 1.0 (not truncated)."""
    if not _is_full_pass(rec):
        return False
    if str(rec.get("finish_reason") or "").strip().lower() == "length":
        return False
    if not bool(rec.get("compiled")):
        return False
    if int(rec.get("warning_count") or 0) != 0:
        return False
    if bool(rec.get("ghidra_artifacts")) or bool(rec.get("safety_violations")):
        return False
    return float(rec.get("reward") or 0.0) >= 1.0 - 1e-9


def compute_suite_metrics(predictions: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute exact pass, perfect-clean, zero-warning, compile, reward, and truncation rates."""
    n = len(predictions)
    if n == 0:
        return {
            "total": 0,
            "pass_count": 0,
            "perfect_clean_count": 0,
            "zero_warning_count": 0,
            "compile_count": 0,
            "truncation_count": 0,
            "pass_rate": 0.0,
            "perfect_clean_rate": 0.0,
            "zero_warning_rate": 0.0,
            "compile_rate": 0.0,
            "mean_reward": 0.0,
            "truncation_rate": 0.0,
            "format_error_rate": 0.0,
            "api_errors": 0,
        }
    pass_cnt = sum(1 for r in predictions if _is_full_pass(r))
    perf_cnt = sum(1 for r in predictions if _is_perfect_clean(r))
    comp_cnt = sum(1 for r in predictions if bool(r.get("compiled")))
    zw_cnt = sum(
        1 for r in predictions if bool(r.get("compiled")) and int(r.get("warning_count") or 0) == 0
    )
    trunc_cnt = sum(
        1 for r in predictions if str(r.get("finish_reason") or "").strip().lower() == "length"
    )
    fmt_cnt = sum(1 for r in predictions if str(r.get("status") or "") == "format_error")
    api_err = sum(1 for r in predictions if bool(r.get("api_error")))
    mean_rew = sum(float(r.get("reward") or 0.0) for r in predictions) / n
    return {
        "total": n,
        "pass_count": pass_cnt,
        "perfect_clean_count": perf_cnt,
        "zero_warning_count": zw_cnt,
        "compile_count": comp_cnt,
        "truncation_count": trunc_cnt,
        "pass_rate": round(pass_cnt / n, 6),
        "perfect_clean_rate": round(perf_cnt / n, 6),
        "zero_warning_rate": round(zw_cnt / n, 6),
        "compile_rate": round(comp_cnt / n, 6),
        "mean_reward": round(mean_rew, 6),
        "truncation_rate": round(trunc_cnt / n, 6),
        "format_error_rate": round(fmt_cnt / n, 6),
        "api_errors": api_err,
    }


def compute_combined_metrics(
    standard_predictions: Sequence[Mapping[str, Any]],
    hard_predictions: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Compute Standard, Hard, equal-weight Macro Suite (0.5/0.5), and Combined Micro metrics."""
    std = compute_suite_metrics(standard_predictions)
    hrd = compute_suite_metrics(hard_predictions)
    micro = compute_suite_metrics([*standard_predictions, *hard_predictions])
    macro: dict[str, Any] = {
        "total": std["total"] + hrd["total"],
        "weights": {"standard": 0.5, "hard": 0.5},
    }
    for key in METRIC_KEYS:
        macro[key] = round(0.5 * float(std[key]) + 0.5 * float(hrd[key]), 6)
    return {
        "standard": std,
        "hard": hrd,
        "macro_suite": macro,
        "combined_micro": micro,
    }


def _mean_std(values: Sequence[float]) -> dict[str, Any]:
    n = len(values)
    if n == 0:
        return {"values": [], "mean": 0.0, "std": 0.0}
    mean = sum(values) / n
    if n > 1:
        var = sum((v - mean) ** 2 for v in values) / (n - 1)
        std = math.sqrt(var)
    else:
        std = 0.0
    return {
        "values": [round(float(v), 6) for v in values],
        "mean": round(mean, 6),
        "std": round(std, 6),
    }


def aggregate_repeats(
    per_seed_results: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, dict[str, Any]]]:
    """Aggregate per-repeat metrics into ``{section: {metric: {values, mean, std}}}``."""
    sections = ("standard", "hard", "macro_suite", "combined_micro")
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for sec in sections:
        out[sec] = {}
        for key in METRIC_KEYS:
            vals = [float(rep["metrics"][sec][key]) for rep in per_seed_results]
            out[sec][key] = _mean_std(vals)
    return out


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_for_vllm(port: int, proc: subprocess.Popen[Any], log_path: Path, timeout_s: int = 600) -> None:
    deadline = time.monotonic() + timeout_s
    url = f"http://127.0.0.1:{port}/v1/models"
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-3000:] if log_path.is_file() else ""
            raise RuntimeError(f"vLLM server exited prematurely (rc={proc.returncode}):\n{tail}")
        try:
            with urllib.request.urlopen(url, timeout=3) as resp:
                if resp.status == 200:
                    return
        except Exception:  # noqa: S110, BLE001
            pass
        time.sleep(3)
    tail = log_path.read_text(encoding="utf-8", errors="replace")[-3000:] if log_path.is_file() else ""
    raise TimeoutError(f"vLLM server did not become ready within {timeout_s}s:\n{tail}")


def _stop_process(proc: subprocess.Popen[Any] | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=10)
    time.sleep(3)


def _load_jsonl_predictions(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s:
            rows.append(json.loads(s))
    return rows


def _run_vllm_thinking_probe(port: int, model_name: str) -> None:
    """Fail-fast probe asserting Thinking-ON vLLM preserves ``<|channel>thought ... <channel|>``."""
    probe_cfg = OpenAIChatConfig(
        base_url=f"http://127.0.0.1:{port}/v1",
        model=model_name,
        api_key="EMPTY",
        temperature=0.0,
        max_tokens=512,
        timeout_s=120.0,
        extra_body={
            "seed": 42,
            "skip_special_tokens": False,
            "chat_template_kwargs": {"enable_thinking": True},
        },
    )
    out = call_chat_completion(
        [
            {"role": "system", "content": "You are a C compiler expert."},
            {"role": "user", "content": "What is 17 * 23?"},
        ],
        probe_cfg,
    )
    text = out.raw_response_text
    if "<|channel>thought" not in text or "<channel|>" not in text:
        raise RuntimeError(
            f"Thinking-ON vLLM probe failed for {model_name!r}: missing thought channel "
            f"delimiters in {text[:200]!r}"
        )


def _build_prompt_token_counter(
    model_id: str,
    chat_template: Path,
    *,
    thinking_on: bool,
) -> Any:
    """Build an exact tokenizer-backed prompt token counter (falling back to conservative chars/2)."""
    try:
        from transformers import AutoTokenizer  # noqa: PLC0415

        tok = AutoTokenizer.from_pretrained(model_id)
        tok.chat_template = chat_template.read_text(encoding="utf-8")

        def _count(messages: list[dict[str, str]]) -> int:
            kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
            if thinking_on:
                kwargs["enable_thinking"] = True
            rendered = tok.apply_chat_template(messages, **kwargs)
            return len(tok(rendered, add_special_tokens=False)["input_ids"])

        return _count
    except Exception:  # noqa: BLE001
        return None


def _evaluate_model_vllm(
    *,
    model_id: str,
    tag: str,
    eval_dataset: str,
    seeds: Sequence[int],
    output_dir: Path,
    chat_template: Path,
    max_model_len: int,
    max_tokens: int,
    temperature: float,
    concurrency: int,
    gpu_memory_utilization: float,
    compiler: str | None,
    limit: int | None,
    thinking_on: bool = False,
) -> list[dict[str, Any]]:
    port = _find_free_port()
    log_path = output_dir / f"vllm_{tag}.log"
    max_num_seqs = max(128, int(concurrency))
    serve_cmd = [
        "vllm",
        "serve",
        model_id,
        "--served-model-name",
        tag,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--dtype",
        "bfloat16",
        "--chat-template",
        str(chat_template),
        "--max-model-len",
        str(max_model_len),
        "--gpu-memory-utilization",
        f"{gpu_memory_utilization:g}",
        "--max-num-seqs",
        str(max_num_seqs),
        "--enable-prefix-caching",
    ]
    output_dir.mkdir(parents=True, exist_ok=True)
    log_fh = log_path.open("w", encoding="utf-8")
    proc: subprocess.Popen[Any] | None = None
    try:
        proc = subprocess.Popen(serve_cmd, stdout=log_fh, stderr=subprocess.STDOUT)
        _wait_for_vllm(port, proc, log_path)
        if thinking_on:
            _run_vllm_thinking_probe(port, tag)
        verifier_cfg = VerifierConfig(compiler=compiler)
        prompt_counter = _build_prompt_token_counter(
            model_id, chat_template, thinking_on=thinking_on
        )
        std_rows = load_eval_dataset(f"{eval_dataset}:standard", limit=limit)
        hrd_rows = load_eval_dataset(f"{eval_dataset}:hard", limit=limit)

        per_seed: list[dict[str, Any]] = []
        for seed in seeds:
            random.seed(seed)
            seed_dir = output_dir / tag / f"seed_{seed}"
            seed_dir.mkdir(parents=True, exist_ok=True)
            extra_body: dict[str, Any] = {"seed": seed}
            if thinking_on:
                extra_body["skip_special_tokens"] = False
                extra_body["chat_template_kwargs"] = {"enable_thinking": True}
            api_cfg = OpenAIChatConfig(
                base_url=f"http://127.0.0.1:{port}/v1",
                model=tag,
                api_key="EMPTY",
                temperature=temperature,
                max_tokens=max_tokens,
                timeout_s=600.0 if thinking_on else 300.0,
                extra_body=extra_body,
                max_model_len=max_model_len,
                prompt_token_margin=64,
                prompt_token_counter=prompt_counter,
            )
            t0 = time.monotonic()
            std_pred_path = seed_dir / "standard_predictions.jsonl"
            hrd_pred_path = seed_dir / "hard_predictions.jsonl"
            if thinking_on and std_rows and hrd_rows:
                # Fuse Standard + Hard into one LPT-ordered (longest-first) concurrent wave per seed
                # to eliminate the standard->hard straggler barrier while keeping outputs separated.
                tagged_rows: list[dict[str, Any]] = []
                for r in hrd_rows:
                    tagged_rows.append({**r, "_eval_suite": "hard"})
                for r in std_rows:
                    tagged_rows.append({**r, "_eval_suite": "standard"})
                tagged_rows.sort(
                    key=lambda row: (
                        0 if row["_eval_suite"] == "hard" else 1,
                        -(len(str(row.get("asm", ""))) + len(str(row.get("ghidra_pseudo_c", "")))),
                    )
                )
                combined_pred_path = seed_dir / "combined_predictions.jsonl"
                evaluate_rows(
                    tagged_rows,
                    mode="openai_api",
                    verifier_config=verifier_cfg,
                    openai_config=api_cfg,
                    api_concurrency=concurrency,
                    predictions_path=combined_pred_path,
                    resume=False,
                    progress_stream=sys.stdout,
                )
                hard_keys = {(str(r["func_id"]), str(r.get("opt_level", ""))) for r in hrd_rows}
                all_preds = _load_jsonl_predictions(combined_pred_path)
                std_preds = [
                    p
                    for p in all_preds
                    if (str(p.get("func_id", "")), str(p.get("opt_level", ""))) not in hard_keys
                ]
                hrd_preds = [
                    p
                    for p in all_preds
                    if (str(p.get("func_id", "")), str(p.get("opt_level", ""))) in hard_keys
                ]
                std_pred_path.write_text(
                    "\n".join(json.dumps(p) for p in std_preds) + "\n", encoding="utf-8"
                )
                hrd_pred_path.write_text(
                    "\n".join(json.dumps(p) for p in hrd_preds) + "\n", encoding="utf-8"
                )
            else:
                evaluate_rows(
                    std_rows,
                    mode="openai_api",
                    verifier_config=verifier_cfg,
                    openai_config=api_cfg,
                    api_concurrency=concurrency,
                    predictions_path=std_pred_path,
                    resume=False,
                    progress_stream=sys.stdout,
                )
                evaluate_rows(
                    hrd_rows,
                    mode="openai_api",
                    verifier_config=verifier_cfg,
                    openai_config=api_cfg,
                    api_concurrency=concurrency,
                    predictions_path=hrd_pred_path,
                    resume=False,
                    progress_stream=sys.stdout,
                )
                std_preds = _load_jsonl_predictions(std_pred_path)
                hrd_preds = _load_jsonl_predictions(hrd_pred_path)
            elapsed_s = round(time.monotonic() - t0, 2)
            metrics = compute_combined_metrics(std_preds, hrd_preds)
            per_seed.append(
                {
                    "seed": seed,
                    "elapsed_s": elapsed_s,
                    "metrics": metrics,
                    "standard_predictions": str(std_pred_path),
                    "hard_predictions": str(hrd_pred_path),
                }
            )
            print(  # noqa: T201
                f"[{tag} seed={seed} ({elapsed_s:.1f}s)] "
                f"Std={metrics['standard']['pass_rate']*100:.2f}% "
                f"(PerfClean={metrics['standard']['perfect_clean_rate']*100:.2f}%, "
                f"0w={metrics['standard']['zero_warning_rate']*100:.2f}%, "
                f"Trunc={metrics['standard']['truncation_count']}) | "
                f"Hard={metrics['hard']['pass_rate']*100:.2f}% "
                f"(PerfClean={metrics['hard']['perfect_clean_rate']*100:.2f}%, "
                f"0w={metrics['hard']['zero_warning_rate']*100:.2f}%, "
                f"Trunc={metrics['hard']['truncation_count']}) | "
                f"Macro={metrics['macro_suite']['pass_rate']*100:.2f}% "
                f"Micro={metrics['combined_micro']['pass_rate']*100:.2f}%",
                flush=True,
            )
        return per_seed
    finally:
        _stop_process(proc)
        log_fh.close()


def _evaluate_model_hf(
    *,
    model_id: str,
    tag: str,
    eval_dataset: str,
    seeds: Sequence[int],
    output_dir: Path,
    chat_template: Path,
    max_tokens: int,
    temperature: float,
    hf_batch_size: int,
    compiler: str | None,
    limit: int | None,
    max_model_len: int = DEFAULT_THINKING_OFF_MAX_MODEL_LEN,
    thinking_on: bool = False,
) -> list[dict[str, Any]]:
    """Zero-install fallback backend using ``transformers`` preinstalled in the public Halo image."""
    import torch  # noqa: PLC0415
    from transformers import (  # noqa: PLC0415
        AutoConfig,
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
        AutoTokenizer,
    )

    # Apply Halo 1.3.0 Gemma4AudioModel eager sub-config compatibility shim if available.
    compat_dir = str(_PROJECT_ROOT / "scripts" / "train" / "halo_compat")
    if compat_dir not in sys.path:
        sys.path.insert(0, compat_dir)
    with contextlib.suppress(Exception):
        import sitecustomize as _halo_compat  # noqa: F401, PLC0415

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.chat_template = chat_template.read_text(encoding="utf-8")
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    cfg = AutoConfig.from_pretrained(model_id)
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
            model_id,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            attn_implementation=attn_impl,
        )
    except ValueError:
        model = model_cls.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            attn_implementation="eager",
        )
    model.eval()
    verifier = CVerifier(VerifierConfig(compiler=compiler))
    std_rows = load_eval_dataset(f"{eval_dataset}:standard", limit=limit)
    hrd_rows = load_eval_dataset(f"{eval_dataset}:hard", limit=limit)

    def _run_suite(
        hf_model: Any, rows: list[dict[str, Any]], pred_path: Path, seed: int
    ) -> list[dict[str, Any]]:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        preds_by_idx: dict[int, dict[str, Any]] = {}
        indexed_prompts: list[tuple[int, dict[str, Any], str]] = []
        for idx_row, r in enumerate(rows):
            tmpl_kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
            if thinking_on:
                tmpl_kwargs["enable_thinking"] = True
            prompt_str = tokenizer.apply_chat_template(
                build_decompile_messages(
                    symbol_name=_infer_symbol_name(r),
                    asm=str(r["asm"]),
                    ghidra_pseudo_c=str(r["ghidra_pseudo_c"]),
                ),
                **tmpl_kwargs,
            )
            indexed_prompts.append((idx_row, r, prompt_str))
        # Sort by prompt length to minimize left-padding waste across batched decoding.
        indexed_prompts.sort(key=lambda item: len(item[2]))

        batch_sz = max(1, hf_batch_size)
        for start in range(0, len(indexed_prompts), batch_sz):
            chunk = indexed_prompts[start : start + batch_sz]
            prompts = [item[2] for item in chunk]
            enc = tokenizer(prompts, return_tensors="pt", padding=True).to(hf_model.device)
            prompt_len = int(enc["input_ids"].shape[1])
            safe_max_new_tokens = compute_safe_max_tokens(
                max_tokens, prompt_len, max_model_len
            )
            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": safe_max_new_tokens,
                "do_sample": temperature > 0.0,
                "pad_token_id": tokenizer.pad_token_id,
            }
            if temperature > 0.0:
                gen_kwargs["temperature"] = temperature
            with torch.no_grad():
                out_ids = hf_model.generate(**enc, **gen_kwargs)
            raw_texts: list[str] = []
            comp_lens: list[int] = []
            finish_reasons: list[str] = []
            vtasks: list[VerificationTask] = []
            for local_idx, (_, r, _) in enumerate(chunk):
                gen_tokens = out_ids[local_idx, prompt_len:]
                # Strip trailing pad tokens to determine true completion length.
                non_pad = (gen_tokens != tokenizer.pad_token_id).nonzero(as_tuple=False)
                comp_len = int(non_pad[-1].item()) + 1 if non_pad.numel() > 0 else 0
                decoded = tokenizer.decode(
                    gen_tokens[:comp_len],
                    skip_special_tokens=not thinking_on,
                )
                raw_text = strip_trailing_stop_tokens(decoded) if thinking_on else decoded
                raw_texts.append(raw_text)
                comp_lens.append(comp_len)
                finish_reasons.append("length" if comp_len >= safe_max_new_tokens else "stop")
                vtasks.append(
                    VerificationTask(
                        func_id=str(r["func_id"]),
                        test_harness=str(r["test_harness"]),
                        expected_tests=int(r["expected_tests"]),
                        shared_header=str(r.get("shared_header") or ""),
                        opt_level=str(r.get("opt_level") or ""),
                    )
                )
            vresults = verifier.verify_batch(raw_texts, vtasks)
            for (orig_idx, r, _), res, raw_text, comp_len, finish_reason in zip(
                chunk, vresults, raw_texts, comp_lens, finish_reasons, strict=True
            ):
                is_truncated = finish_reason == "length"
                preds_by_idx[orig_idx] = {
                    "func_id": str(r["func_id"]),
                    "opt_level": str(r.get("opt_level") or ""),
                    "category": str(r.get("category") or ""),
                    "status": res.status,
                    "compiled": False if is_truncated else res.compiled,
                    "warning_count": res.warning_count,
                    "ghidra_artifacts": list(res.ghidra_artifacts),
                    "safety_violations": list(res.safety_violations),
                    "passed_cases": 0 if is_truncated else res.passed_cases,
                    "total_cases": res.total_cases,
                    "reward": 0.0 if is_truncated else res.reward,
                    "finish_reason": finish_reason,
                    "completion_tokens": comp_len,
                    "response": raw_text,
                    "api_error": "",
                }
        preds = [preds_by_idx[i] for i in range(len(rows))]
        pred_path.parent.mkdir(parents=True, exist_ok=True)
        pred_path.write_text(
            "\n".join(json.dumps(p) for p in preds) + "\n",
            encoding="utf-8",
        )
        return preds

    per_seed: list[dict[str, Any]] = []
    try:
        for seed in seeds:
            random.seed(seed)
            seed_dir = output_dir / tag / f"seed_{seed}"
            t0 = time.monotonic()
            std_pred_path = seed_dir / "standard_predictions.jsonl"
            hrd_pred_path = seed_dir / "hard_predictions.jsonl"
            std_preds = _run_suite(model, std_rows, std_pred_path, seed)
            hrd_preds = _run_suite(model, hrd_rows, hrd_pred_path, seed)
            elapsed_s = round(time.monotonic() - t0, 2)
            metrics = compute_combined_metrics(std_preds, hrd_preds)
            per_seed.append(
                {
                    "seed": seed,
                    "elapsed_s": elapsed_s,
                    "metrics": metrics,
                    "standard_predictions": str(std_pred_path),
                    "hard_predictions": str(hrd_pred_path),
                }
            )
    finally:
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return per_seed


def render_summary_markdown(summary: Mapping[str, Any]) -> str:
    """Render a compact Markdown comparison table across evaluated models and repeats."""
    thinking_label = "Thinking-ON" if summary.get("thinking_on") else "Thinking-OFF"
    lines = [
        "# Halo Competition Evaluation Summary",
        "",
        f"- Eval Dataset: `{summary['eval_dataset']}` (`standard` + `hard`)",
        f"- Backend: `{summary['backend']}`, Mode: `{thinking_label}`, Seeds: `{summary['seeds']}`, Temperature: `{summary['temperature']}`",
        "",
        "| Model | Suite | Pass@1 (mean ± std) | Perfect Clean (mean ± std) | 0-Warn (mean ± std) | Compile (mean ± std) | Mean Reward (mean ± std) | Trunc (mean) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for tag, info in summary["models"].items():
        agg = info["aggregate"]
        for sec_label, sec_key in (
            ("Standard (216)", "standard"),
            ("Hard (24)", "hard"),
            ("Macro (0.5/0.5)", "macro_suite"),
            ("Micro (240)", "combined_micro"),
        ):
            s = agg[sec_key]
            lines.append(
                f"| `{tag}` | {sec_label} "
                f"| {s['pass_rate']['mean']*100:.2f}% ± {s['pass_rate']['std']*100:.2f}% "
                f"| {s['perfect_clean_rate']['mean']*100:.2f}% ± {s['perfect_clean_rate']['std']*100:.2f}% "
                f"| {s['zero_warning_rate']['mean']*100:.2f}% ± {s['zero_warning_rate']['std']*100:.2f}% "
                f"| {s['compile_rate']['mean']*100:.2f}% ± {s['compile_rate']['std']*100:.2f}% "
                f"| {s['mean_reward']['mean']:.4f} ± {s['mean_reward']['std']:.4f} "
                f"| {s['truncation_rate']['mean']*100:.2f}% |"
            )
    return "\n".join(lines) + "\n"


def resolve_backend(requested: str) -> str:
    """Resolve ``auto`` to ``vllm`` when available on ``PATH``, else ``hf``."""
    if requested == "auto":
        return "vllm" if shutil.which("vllm") else "hf"
    if requested in {"vllm", "hf"}:
        return requested
    raise ValueError(f"Unsupported backend: {requested!r}")


def build_parser() -> argparse.ArgumentParser:
    """Create CLI parser for reproducible single-command submission evaluation."""
    parser = argparse.ArgumentParser(
        prog="projects/gemma_decompile/scripts/eval_baseline/eval_submission.py",
        description=(
            "Reproducible one-command submission evaluator scoring Standard (216) + Hard (24) "
            "holdout suites with per-repeat, Macro, Micro, and Perfect-Clean metrics."
        ),
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Target HuggingFace model ID or local checkpoint directory to evaluate.",
    )
    parser.add_argument(
        "--baseline-model",
        default=None,
        help="Optional baseline HuggingFace model ID evaluated in the same job for comparison.",
    )
    parser.add_argument(
        "--eval-dataset",
        default=DEFAULT_EVAL_DATASET,
        help=f"HuggingFace Hub evaluation dataset repo (default: {DEFAULT_EVAL_DATASET}).",
    )
    parser.add_argument(
        "--thinking-on",
        action="store_true",
        help=(
            "Enable Gemma-4 Thinking-ON evaluation (<|channel>thought...<channel|>) using "
            "gemma4-text-thinking-on.jinja, skip_special_tokens=False on both vLLM and HF "
            "backends, default max_tokens=16384, and default max_model_len=32768."
        ),
    )
    parser.add_argument(
        "--chat-template",
        type=Path,
        default=None,
        help=(
            "Jinja chat template path (default: gemma4-text-thinking-on.jinja under --thinking-on, "
            "else gemma4-text-thinking-toggle.jinja)."
        ),
    )
    parser.add_argument("--seed", type=int, default=None, help="Single evaluation seed (default: 42).")
    parser.add_argument(
        "--seeds",
        default=None,
        help="Comma-separated seeds for multi-repeat runs (e.g. '42,43,44'). Overrides --seed.",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "vllm", "hf"),
        default="auto",
        help="Inference backend: auto (vllm if installed else hf), vllm, or hf.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output directory OUTSIDE the repository tree (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=None,
        help="Context length cap (default: 24576 with per-request dynamic max_tokens clamping).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Max generation tokens (default: 16384 under --thinking-on, else 8192).",
    )
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature.")
    parser.add_argument(
        "--concurrency",
        type=int,
        default=None,
        help="vLLM API concurrency (default: 96 under --thinking-on, else 32).",
    )
    parser.add_argument(
        "--gpu-memory-utilization", type=float, default=0.92, help="vLLM GPU memory fraction."
    )
    parser.add_argument(
        "--hf-batch-size", type=int, default=16, help="Batch size for --backend hf fallback."
    )
    parser.add_argument("--compiler", default=None, help="Optional explicit clang/gcc binary.")
    parser.add_argument("--limit", type=int, default=None, help="Optional per-suite row cap.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    args = build_parser().parse_args(argv)
    seeds = parse_seeds_arg(args.seed, args.seeds)
    backend = resolve_backend(args.backend)
    chat_template, max_tokens, max_model_len = resolve_eval_defaults(
        thinking_on=bool(args.thinking_on),
        chat_template=args.chat_template,
        max_tokens=args.max_tokens,
        max_model_len=args.max_model_len,
    )
    if not chat_template.is_file():
        raise FileNotFoundError(f"Chat template not found: {chat_template}")

    targets: list[tuple[str, str]] = []
    if args.baseline_model:
        targets.append(("baseline", args.baseline_model))
    targets.append(("final", args.model))

    resolved_concurrency = (
        int(args.concurrency)
        if args.concurrency is not None
        else (96 if bool(args.thinking_on) else 32)
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    models_out: dict[str, Any] = {}
    for tag, model_id in targets:
        if backend == "vllm":
            per_seed = _evaluate_model_vllm(
                model_id=model_id,
                tag=tag,
                eval_dataset=args.eval_dataset,
                seeds=seeds,
                output_dir=args.output_dir,
                chat_template=chat_template,
                max_model_len=max_model_len,
                max_tokens=max_tokens,
                temperature=args.temperature,
                concurrency=resolved_concurrency,
                gpu_memory_utilization=args.gpu_memory_utilization,
                compiler=args.compiler,
                limit=args.limit,
                thinking_on=bool(args.thinking_on),
            )
        else:
            per_seed = _evaluate_model_hf(
                model_id=model_id,
                tag=tag,
                eval_dataset=args.eval_dataset,
                seeds=seeds,
                output_dir=args.output_dir,
                chat_template=chat_template,
                max_tokens=max_tokens,
                temperature=args.temperature,
                hf_batch_size=args.hf_batch_size,
                compiler=args.compiler,
                limit=args.limit,
                max_model_len=max_model_len,
                thinking_on=bool(args.thinking_on),
            )
        models_out[tag] = {
            "model_id": model_id,
            "per_seed": per_seed,
            "aggregate": aggregate_repeats(per_seed),
        }

    summary: dict[str, Any] = {
        "eval_dataset": args.eval_dataset,
        "backend": backend,
        "thinking_on": bool(args.thinking_on),
        "seeds": seeds,
        "repeats": len(seeds),
        "temperature": args.temperature,
        "max_tokens": max_tokens,
        "max_model_len": max_model_len,
        "chat_template": str(chat_template),
        "compiler": args.compiler or os.environ.get("HALO_VERIFIER_CC") or "auto",
        "models": models_out,
    }
    summary_json = json.dumps(summary, indent=2, sort_keys=True)
    summary_md = render_summary_markdown(summary)
    (args.output_dir / "submission_eval_summary.json").write_text(
        summary_json + "\n", encoding="utf-8"
    )
    (args.output_dir / "submission_eval_summary.md").write_text(summary_md, encoding="utf-8")
    print("=== SUBMISSION_EVAL_SUMMARY_START ===", flush=True)  # noqa: T201
    print(summary_json, flush=True)  # noqa: T201
    print("=== SUBMISSION_EVAL_SUMMARY_END ===", flush=True)  # noqa: T201
    print(summary_md, flush=True)  # noqa: T201
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
