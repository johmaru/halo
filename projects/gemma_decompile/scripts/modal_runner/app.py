"""Modal H200 SXM parallel runner for Halo Competition Phase 2 (Arm A vs Arm B).

Uses:
- Halo official ECR Public images (``hopper-1.3.0`` for training, ``vllm-0.32.0-1.3.0``
  with cached ``clang-18`` + ``datasets`` for parallel rollouts, screening, GPTQ merge,
  and 3-repeat evaluation).
- ``modal.Volume.from_name("halo-revenant-vol", create_if_missing=True, version=2)``
  mounted at ``/mnt/halo`` so all checkpoints, rollouts, and 16GB BF16 merged weights
  persist without hitting HF Free Private storage quotas.
- ``modal.Secret.from_name("huggingface-secret")`` for zero-plaintext ``HF_TOKEN`` injection.
- Explicit ``timeout=14400`` and ``gpu="H200"`` across all GPU functions.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import modal

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

APP_NAME = "halo-revenant-modal"
VOLUME_NAME = "halo-revenant-vol"
SECRET_NAME = "huggingface-secret"
HALO_TRAIN_IMAGE_URI = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
HALO_VLLM_IMAGE_URI = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
MOUNT_DIR = "/mnt/halo"
DEFAULT_TIMEOUT_S = 14400

_RESOLVED_FILE = Path(__file__).resolve()
_PROJECT_LOCAL_DIR = (
    _RESOLVED_FILE.parents[2]
    if len(_RESOLVED_FILE.parents) > 2
    else Path("/workspace/projects/gemma_decompile")
)
_IGNORE_PATTERNS = [
    ".git",
    "__pycache__",
    "*.pyc",
    ".pytest_cache",
    "reports/submission/*_predictions.jsonl",
]

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)
hf_secret = modal.Secret.from_name(SECRET_NAME)

train_image = (
    modal.Image.from_registry(HALO_TRAIN_IMAGE_URI)
    .entrypoint([])
    .run_commands("python3 -m pip install -q grpclib")
    .env(
        {
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/tmp/hf",
            "HF_DATASETS_CACHE": "/tmp/hf_datasets",
            "TMPDIR": "/tmp",
            "HALO_DATASET_NUM_PROC": "1",
            "HALO_DATA_ROOT": MOUNT_DIR,
            "HALO_IN_CONTAINER": "1",
        }
    )
)
if _PROJECT_LOCAL_DIR.is_dir():
    train_image = train_image.add_local_dir(
        str(_PROJECT_LOCAL_DIR),
        remote_path="/workspace/projects/gemma_decompile",
        ignore=_IGNORE_PATTERNS,
    )

vllm_image = (
    modal.Image.from_registry(HALO_VLLM_IMAGE_URI)
    .entrypoint([])
    .run_commands(
        "DEBIAN_FRONTEND=noninteractive apt-get update -qq "
        "&& DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends "
        "clang libc6-dev curl "
        "&& rm -rf /var/lib/apt/lists/*",
        "python3 -m pip install -q 'datasets>=3.0' pyarrow grpclib",
        "ln -sf $(command -v python3) /usr/bin/python "
        "&& ln -sf $(command -v python3) /usr/local/bin/python "
        "&& python --version",
    )
    .env(
        {
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/tmp/hf",
            "HF_DATASETS_CACHE": "/tmp/hf_datasets",
            "TMPDIR": "/tmp",
        }
    )
)
if _PROJECT_LOCAL_DIR.is_dir():
    vllm_image = vllm_image.add_local_dir(
        str(_PROJECT_LOCAL_DIR),
        remote_path="/workspace/projects/gemma_decompile",
        ignore=_IGNORE_PATTERNS,
    )


def _record_modal_telemetry(entry: dict[str, Any]) -> None:
    """Append telemetry record onto the shared Volume v2 ledger."""
    ledger = Path(MOUNT_DIR) / "telemetry" / "modal_runs.jsonl"
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with ledger.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry) + "\n")
    vol.commit()


@app.function(
    image=train_image,
    gpu="H200",
    volumes={MOUNT_DIR: vol},
    secrets=[hf_secret],
    timeout=DEFAULT_TIMEOUT_S,
)
def train_offline_grpo(
    config_rel_path: str,
    output_subdir: str,
    save_steps: int,
    eval_steps: int,
    label: str = "",
) -> dict[str, Any]:
    """Run Halo 1.3.0 Offline GRPO on 1x H200 and persist checkpoints to Modal Volume v2."""
    vol.reload()
    t0 = time.monotonic()
    started = datetime.now(UTC).isoformat()
    for d in ("hf", "checkpoints", "telemetry"):
        (Path(MOUNT_DIR) / d).mkdir(parents=True, exist_ok=True)
    Path("/tmp/hf_datasets").mkdir(parents=True, exist_ok=True)

    out_dir = f"{MOUNT_DIR}/checkpoints/{output_subdir}"
    os.chdir("/workspace")
    cmd = [
        "halo",
        "launch",
        "grpo/offline",
        config_rel_path,
        "--",
        f"--output_dir={out_dir}",
        f"--save_steps={int(save_steps)}",
        f"--eval_steps={int(eval_steps)}",
        "--save_total_limit=6",
        "--report_to=none",
        "--overwrite_output_dir=true",
    ]
    print(f"[modal train] Running: {' '.join(cmd)}", flush=True)  # noqa: T201
    train_env = {
        **os.environ,
        "PYTHONPATH": "/workspace/projects/gemma_decompile/scripts/train/halo_compat:/workspace",
    }
    proc = subprocess.run(cmd, env=train_env, check=False)
    elapsed_s = round(time.monotonic() - t0, 2)

    ckpts: list[str] = []
    out_p = Path(out_dir)
    if out_p.is_dir():
        ckpts = sorted(
            p.name
            for p in out_p.iterdir()
            if p.is_dir() and re.fullmatch(r"checkpoint-\d+", p.name)
        )
    vol.commit()

    rec = {
        "function": "train_offline_grpo",
        "label": label or output_subdir,
        "gpu": "H200",
        "config": config_rel_path,
        "output_dir": out_dir,
        "checkpoints": ckpts,
        "returncode": int(proc.returncode),
        "elapsed_s": elapsed_s,
        "started_utc": started,
        "finished_utc": datetime.now(UTC).isoformat(),
    }
    _record_modal_telemetry(rec)
    if proc.returncode != 0:
        raise RuntimeError(f"Offline GRPO training failed with rc={proc.returncode}")
    return rec


@app.function(
    image=vllm_image,
    gpu="H200",
    volumes={MOUNT_DIR: vol},
    secrets=[hf_secret],
    timeout=DEFAULT_TIMEOUT_S,
)
def collect_rollouts_shard(
    model_id: str,
    tasks_vol_path: str,
    shard_idx: int,
    num_shards: int,
    output_rel_path: str,
    n_samples: int = 6,
    temperature: float = 0.8,
    top_p: float = 0.95,
    max_tokens: int = 10240,
    concurrency: int = 12,
) -> dict[str, Any]:
    """Collect a sharded slice of Thinking-ON K=6 on-policy rollouts on 1x H200."""
    vol.reload()
    t0 = time.monotonic()
    started = datetime.now(UTC).isoformat()
    Path("/tmp/hf_datasets").mkdir(parents=True, exist_ok=True)
    (Path(MOUNT_DIR) / "hf").mkdir(parents=True, exist_ok=True)

    all_tasks = [
        json.loads(line)
        for line in Path(tasks_vol_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    shard_tasks = [row for i, row in enumerate(all_tasks) if i % num_shards == shard_idx]
    local_tasks = Path(f"/tmp/tasks_shard_{shard_idx}.jsonl")
    local_tasks.write_text(
        "\n".join(json.dumps(r) for r in shard_tasks) + "\n", encoding="utf-8"
    )
    local_out = Path(f"/tmp/rollouts_shard_{shard_idx}.jsonl")
    vol_out = Path(MOUNT_DIR) / output_rel_path
    vol_out.parent.mkdir(parents=True, exist_ok=True)
    if vol_out.is_file():
        shutil.copy2(vol_out, local_out)

    tmpl_path = "/workspace/projects/gemma_decompile/configs/halo/templates/gemma4-text-thinking-on.jinja"
    vllm_log = Path(f"/tmp/vllm_shard_{shard_idx}.log")
    vllm_cmd = [
        "vllm",
        "serve",
        model_id,
        "--host",
        "127.0.0.1",
        "--port",
        "8083",
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "24576",
        "--gpu-memory-utilization",
        "0.92",
        "--enable-prefix-caching",
        "--max-num-seqs",
        "128",
        "--chat-template",
        tmpl_path,
    ]
    with vllm_log.open("w", encoding="utf-8") as lfh:
        proc = subprocess.Popen(vllm_cmd, stdout=lfh, stderr=subprocess.STDOUT)
    try:
        ready = False
        for _ in range(240):
            if proc.poll() is not None:
                raise RuntimeError(
                    f"vLLM exited early (rc={proc.returncode}):\n"
                    + vllm_log.read_text(encoding="utf-8")[-2000:]
                )
            chk = subprocess.run(
                ["curl", "-sf", "http://127.0.0.1:8083/v1/models"],
                capture_output=True,
                check=False,
            )
            if chk.returncode == 0:
                ready = True
                break
            time.sleep(2)
        if not ready:
            raise TimeoutError("vLLM did not become ready in 480s")

        env = {
            **os.environ,
            "PYTHONPATH": "/workspace/projects/gemma_decompile/src:/workspace/projects/gemma_decompile",
        }
        gen_cmd = [
            "python3",
            "-m",
            "scripts.train_prep.generate_rollouts",
            "--mode",
            "student",
            "--tasks",
            str(local_tasks),
            "--student-output",
            str(local_out),
            "--student-base-url",
            "http://127.0.0.1:8083/v1",
            "--student-model",
            model_id,
            "--student-n-samples",
            str(n_samples),
            "--student-batch-n",
            "--student-temperature",
            str(temperature),
            "--student-top-p",
            str(top_p),
            "--student-max-tokens",
            str(max_tokens),
            "--student-timeout",
            "900",
            "--no-student-skip-special-tokens",
            "--student-enable-thinking",
            "--concurrency",
            str(concurrency),
            "--verify-workers",
            "32",
            "--compiler",
            "clang",
            "--resume",
        ]
        subprocess.run(gen_cmd, cwd="/workspace", env=env, check=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()

    shutil.copy2(local_out, vol_out)
    vol.commit()
    rows = [json.loads(ln) for ln in local_out.read_text(encoding="utf-8").splitlines() if ln.strip()]
    elapsed_s = round(time.monotonic() - t0, 2)
    rec = {
        "function": "collect_rollouts_shard",
        "label": f"shard_{shard_idx}_of_{num_shards}",
        "model_id": model_id,
        "gpu": "H200",
        "tasks_in_shard": len(shard_tasks),
        "rollouts_collected": len(rows),
        "api_errors": sum(1 for r in rows if r.get("api_error")),
        "output_vol_path": str(vol_out),
        "elapsed_s": elapsed_s,
        "started_utc": started,
        "finished_utc": datetime.now(UTC).isoformat(),
    }
    _record_modal_telemetry(rec)
    return rec


@app.function(
    image=vllm_image,
    gpu="H200",
    volumes={MOUNT_DIR: vol},
    secrets=[hf_secret],
    timeout=DEFAULT_TIMEOUT_S,
)
def screen_lora_arm(
    base_model_id: str,
    ckpt_root_vol_path: str,
    arm_name: str,
    alpha_scales: list[float] | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Screen all checkpoints x alpha_scales for one Arm in ONE H200 vLLM LoRA container."""
    vol.reload()
    t0 = time.monotonic()
    started = datetime.now(UTC).isoformat()
    scales = alpha_scales or [1.0, 0.8]
    sys.path.insert(0, "/workspace/projects/gemma_decompile/src")
    sys.path.insert(0, "/workspace/projects/gemma_decompile")

    import torch  # noqa: PLC0415
    from huggingface_hub import snapshot_download  # noqa: PLC0415
    from safetensors import safe_open  # noqa: PLC0415
    from verifier import VerifierConfig  # noqa: PLC0415

    from scripts.eval_baseline.eval_submission import (  # noqa: PLC0415
        DEFAULT_THINKING_ON_TEMPLATE,
        _build_prompt_token_counter,
        _load_jsonl_predictions,
        compute_combined_metrics,
    )
    from scripts.eval_baseline.evaluate import evaluate_rows, load_eval_dataset  # noqa: PLC0415
    from scripts.eval_baseline.openai_client import OpenAIChatConfig  # noqa: PLC0415
    from scripts.train.merge_lora_soup import load_adapter_pairs  # noqa: PLC0415

    ckpt_root = Path(ckpt_root_vol_path)
    cands: list[tuple[int, Path]] = []
    for p in sorted(ckpt_root.iterdir()):
        if p.is_dir() and (m := re.fullmatch(r"checkpoint-(\d+)", p.name)) and (p / "adapter_config.json").is_file():
            cands.append((int(m.group(1)), p))
    cands.sort(key=lambda x: x[0])
    # Deduplicate near-identical final checkpoints (e.g., 360 and 361) keeping up to 4 evenly spaced
    dedup: list[tuple[int, Path]] = []
    for step, p in cands:
        if dedup and step - dedup[-1][0] <= 5:
            dedup[-1] = (step, p)
        else:
            dedup.append((step, p))
    selected = dedup[-4:] if len(dedup) > 4 else dedup

    snap = Path(snapshot_download(base_model_id))
    index_p = snap / "model.safetensors.index.json"
    single_sf = snap / "model.safetensors"
    if index_p.is_file():
        wmap = json.loads(index_p.read_text(encoding="utf-8"))["weight_map"]
        sf_lookup = {k: snap / v for k, v in wmap.items()}
    else:
        sf_lookup = {}

    manifest: list[dict[str, Any]] = []
    forensics: dict[str, dict[str, Any]] = {}
    max_rank = 64
    for step, src_dir in selected:
        base_scale, pairs = load_adapter_pairs(src_dir)
        for am in scales:
            mtag = f"a{int(round(am * 100)):03d}"
            cname = f"{arm_name}_ckpt{step}_{mtag}"
            dst_dir = Path("/tmp/scaled_adapters") / cname
            shutil.rmtree(dst_dir, ignore_errors=True)
            shutil.copytree(src_dir, dst_dir)
            cfg_p = dst_dir / "adapter_config.json"
            cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
            max_rank = max(max_rank, int(cfg["r"]))
            cfg["lora_alpha"] = float(cfg["lora_alpha"]) * am
            cfg_p.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
            manifest.append(
                {
                    "name": cname,
                    "src_dir": str(src_dir),
                    "adapter_dir": str(dst_dir),
                    "step": step,
                    "alpha_scale": am,
                }
            )
            eff = base_scale * am
            zeroed, total_el = 0, 0
            err_sq, delta_sq = 0.0, 0.0
            by_shard: dict[Path, list[str]] = {}
            for k in pairs:
                sp = sf_lookup.get(k, single_sf)
                by_shard.setdefault(sp, []).append(k)
            for sp, keys in by_shard.items():
                with safe_open(str(sp), framework="pt", device="cuda") as f:
                    for k in keys:
                        wb = f.get_tensor(k)
                        af = pairs[k][0].to(device="cuda", dtype=torch.float32)
                        bf = pairs[k][1].to(device="cuda", dtype=torch.float32)
                        delta = eff * (bf @ af)
                        ws = (wb.to(torch.float32) + delta).to(torch.bfloat16)
                        zeroed += int((ws == wb).sum().item())
                        total_el += int(wb.numel())
                        err_sq += float(((ws.to(torch.float32) - wb.to(torch.float32)) - delta).pow(2).sum().item())
                        delta_sq += float(delta.pow(2).sum().item())
            forensics[cname] = {
                "exact_zeroed_pct": round(100.0 * zeroed / max(1, total_el), 2),
                "rel_frob_error": round((err_sq**0.5) / max(1e-12, delta_sq**0.5), 4),
                "delta_frob_norm": round(delta_sq**0.5, 4),
                "rms_delta": round((delta_sq / max(1, total_el)) ** 0.5, 7),
            }
    torch.cuda.empty_cache()

    tmpl_path = str(DEFAULT_THINKING_ON_TEMPLATE)
    vllm_log = Path(f"/tmp/vllm_screen_{arm_name}.log")
    vllm_cmd = [
        "vllm",
        "serve",
        base_model_id,
        "--host",
        "127.0.0.1",
        "--port",
        "8084",
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "24576",
        "--gpu-memory-utilization",
        "0.92",
        "--max-num-seqs",
        "128",
        "--enable-prefix-caching",
        "--enable-lora",
        "--max-lora-rank",
        str(max_rank),
        "--max-loras",
        str(len(manifest)),
        "--lora-modules",
        *[f"{m['name']}={m['adapter_dir']}" for m in manifest],
        "--chat-template",
        tmpl_path,
    ]
    with vllm_log.open("w", encoding="utf-8") as lfh:
        proc = subprocess.Popen(vllm_cmd, stdout=lfh, stderr=subprocess.STDOUT)

    results: list[dict[str, Any]] = []
    try:
        for _ in range(240):
            if proc.poll() is not None:
                raise RuntimeError(
                    f"vLLM LoRA server exited (rc={proc.returncode}):\n"
                    + vllm_log.read_text(encoding="utf-8")[-2000:]
                )
            if subprocess.run(
                ["curl", "-sf", "http://127.0.0.1:8084/v1/models"], capture_output=True, check=False
            ).returncode == 0:
                break
            time.sleep(2)
        else:
            raise TimeoutError("vLLM LoRA server did not become ready")

        prompt_counter = _build_prompt_token_counter(
            base_model_id, DEFAULT_THINKING_ON_TEMPLATE, thinking_on=True
        )
        verifier_cfg = VerifierConfig(compiler="clang")
        std_rows = load_eval_dataset("johmaru/gemma-decompile-eval:standard")
        hrd_rows = load_eval_dataset("johmaru/gemma-decompile-eval:hard")
        hard_keys = {(str(r["func_id"]), str(r.get("opt_level", ""))) for r in hrd_rows}
        tagged = [{**r, "_eval_suite": "hard"} for r in hrd_rows] + [
            {**r, "_eval_suite": "standard"} for r in std_rows
        ]
        tagged.sort(
            key=lambda row: (
                0 if row["_eval_suite"] == "hard" else 1,
                -(len(str(row.get("asm", ""))) + len(str(row.get("ghidra_pseudo_c", "")))),
            )
        )

        for item in manifest:
            cname = item["name"]
            comb = Path(f"/tmp/screen_{cname}.jsonl")
            api_cfg = OpenAIChatConfig(
                base_url="http://127.0.0.1:8084/v1",
                model=cname,
                api_key="EMPTY",
                temperature=0.0,
                max_tokens=16384,
                timeout_s=600.0,
                extra_body={
                    "seed": seed,
                    "skip_special_tokens": False,
                    "chat_template_kwargs": {"enable_thinking": True},
                },
                max_model_len=24576,
                prompt_token_margin=64,
                prompt_token_counter=prompt_counter,
            )
            tc0 = time.monotonic()
            evaluate_rows(
                tagged,
                mode="openai_api",
                verifier_config=verifier_cfg,
                openai_config=api_cfg,
                api_concurrency=96,
                predictions_path=comb,
                resume=False,
                progress_stream=sys.stdout,
            )
            cel = round(time.monotonic() - tc0, 2)
            all_preds = _load_jsonl_predictions(comb)
            std_p = [p for p in all_preds if (str(p.get("func_id", "")), str(p.get("opt_level", ""))) not in hard_keys]
            hrd_p = [p for p in all_preds if (str(p.get("func_id", "")), str(p.get("opt_level", ""))) in hard_keys]
            metrics = compute_combined_metrics(std_p, hrd_p)
            ctoks = [int(p["completion_tokens"]) for p in all_preds if isinstance(p.get("completion_tokens"), int) and p["completion_tokens"] > 0]
            results.append(
                {
                    **item,
                    "elapsed_s": cel,
                    "mean_completion_tokens": round(statistics.mean(ctoks), 1) if ctoks else 0.0,
                    "bf16_forensics": forensics[cname],
                    "metrics": metrics,
                }
            )
            print(  # noqa: T201
                f"[MODAL SCREEN {cname} ({cel:.1f}s)] "
                f"Macro={metrics['macro_suite']['pass_rate']*100:.2f}% "
                f"(Clean={metrics['macro_suite']['perfect_clean_rate']*100:.2f}%) | "
                f"Std={metrics['standard']['pass_rate']*100:.2f}% "
                f"(Comp={metrics['standard']['compile_rate']*100:.2f}%) | "
                f"Hard={metrics['hard']['pass_rate']*100:.2f}% "
                f"(Comp={metrics['hard']['compile_rate']*100:.2f}%) | "
                f"Micro={metrics['combined_micro']['pass_rate']*100:.2f}%",
                flush=True,
            )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()

    results.sort(
        key=lambda x: (
            x["metrics"]["macro_suite"]["pass_rate"],
            x["metrics"]["macro_suite"]["perfect_clean_rate"],
            x["metrics"]["combined_micro"]["pass_rate"],
        ),
        reverse=True,
    )
    out_p = Path(MOUNT_DIR) / "screen" / f"{arm_name}_screen_summary.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    vol.commit()

    elapsed_s = round(time.monotonic() - t0, 2)
    rec = {
        "function": "screen_lora_arm",
        "label": arm_name,
        "gpu": "H200",
        "num_candidates": len(results),
        "winner": results[0]["name"] if results else None,
        "winner_macro_pct": round(results[0]["metrics"]["macro_suite"]["pass_rate"] * 100, 2)
        if results
        else 0.0,
        "results": results,
        "elapsed_s": elapsed_s,
        "started_utc": started,
        "finished_utc": datetime.now(UTC).isoformat(),
    }
    _record_modal_telemetry({k: v for k, v in rec.items() if k != "results"})
    return rec


@app.function(
    image=vllm_image,
    gpu="H200",
    volumes={MOUNT_DIR: vol},
    secrets=[hf_secret],
    timeout=DEFAULT_TIMEOUT_S,
)
def parallel_gptq_merge_modal(
    base_model_id: str,
    adapter_vol_path: str,
    alpha_scale: float,
    calib_dataset: str,
    calib_config: str,
    output_subdir: str,
    label: str = "",
    merge_mode: str = "parallel",
) -> dict[str, Any]:
    """Run Parallel GPTQ or Simple BF16 merge on Modal H200 and persist pure BF16 checkpoint on Volume v2."""
    vol.reload()
    t0 = time.monotonic()
    started = datetime.now(UTC).isoformat()
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    base_dir = snapshot_download(base_model_id)
    local_out = Path(f"/tmp/merged_{output_subdir}")
    shutil.rmtree(local_out, ignore_errors=True)
    vol_out = Path(MOUNT_DIR) / "merged" / output_subdir
    report_p = Path(MOUNT_DIR) / "merged" / f"{output_subdir}_gptq_report.json"
    report_p.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        "python3",
        "/workspace/projects/gemma_decompile/scripts/train/merge_lora_gptq_bf16.py",
        "--base-model-dir",
        base_dir,
        "--adapter-dir",
        adapter_vol_path,
        "--output-dir",
        str(local_out),
        "--calib-dataset",
        calib_dataset,
        "--calib-config",
        calib_config,
        "--chat-template",
        "/workspace/projects/gemma_decompile/configs/halo/templates/gemma4-text-thinking-on.jinja",
        "--calib-samples",
        "64",
        "--max-calib-tokens",
        "4096",
        "--weight-scale",
        str(alpha_scale),
        "--blocksize",
        "128",
        "--damp-percent",
        "0.01",
        "--mode",
        merge_mode,
        "--report-json",
        str(report_p),
    ]
    subprocess.run(cmd, cwd="/workspace", check=True)
    if vol_out.exists():
        shutil.rmtree(vol_out)
    shutil.copytree(local_out, vol_out)
    vol.commit()

    report = json.loads(report_p.read_text(encoding="utf-8"))
    elapsed_s = round(time.monotonic() - t0, 2)
    rec = {
        "function": "parallel_gptq_merge_modal",
        "label": label or output_subdir,
        "gpu": "H200",
        "base_model_id": base_model_id,
        "adapter_vol_path": adapter_vol_path,
        "alpha_scale": alpha_scale,
        "merged_vol_path": str(vol_out),
        "report": report,
        "elapsed_s": elapsed_s,
        "started_utc": started,
        "finished_utc": datetime.now(UTC).isoformat(),
    }
    _record_modal_telemetry({k: v for k, v in rec.items() if k != "report"})
    return rec


@app.function(
    image=vllm_image,
    gpu="H200",
    volumes={MOUNT_DIR: vol},
    secrets=[hf_secret],
    timeout=DEFAULT_TIMEOUT_S,
)
def eval_3repeat_modal(
    model_spec: str,
    output_subdir: str,
    seeds_csv: str = "42,43,44",
    concurrency: int = 96,
) -> dict[str, Any]:
    """Run 3-repeat Thinking-ON c=96 eval on 1x H200 and persist summary to Modal Volume v2."""
    vol.reload()
    t0 = time.monotonic()
    started = datetime.now(UTC).isoformat()
    local_out = Path(f"/tmp/eval_{output_subdir}")
    shutil.rmtree(local_out, ignore_errors=True)
    local_out.mkdir(parents=True, exist_ok=True)

    cmd = [
        "python3",
        "/workspace/projects/gemma_decompile/scripts/eval_baseline/eval_submission.py",
        "--thinking-on",
        "--model",
        model_spec,
        "--eval-dataset",
        "johmaru/gemma-decompile-eval",
        "--seeds",
        seeds_csv,
        "--max-model-len",
        "24576",
        "--max-tokens",
        "16384",
        "--concurrency",
        str(concurrency),
        "--gpu-memory-utilization",
        "0.92",
        "--output-dir",
        str(local_out),
    ]
    subprocess.run(cmd, cwd="/workspace", check=True)
    elapsed_s = round(time.monotonic() - t0, 2)

    vol_out = Path(MOUNT_DIR) / "eval" / output_subdir
    if vol_out.exists():
        shutil.rmtree(vol_out)
    shutil.copytree(local_out, vol_out)
    vol.commit()

    summary = json.loads((vol_out / "submission_eval_summary.json").read_text(encoding="utf-8"))
    rec = {
        "function": "eval_3repeat_modal",
        "label": output_subdir,
        "model_spec": model_spec,
        "gpu": "H200",
        "elapsed_s": elapsed_s,
        "summary": summary,
        "started_utc": started,
        "finished_utc": datetime.now(UTC).isoformat(),
    }
    _record_modal_telemetry({k: v for k, v in rec.items() if k != "summary"})
    return rec


@app.function(
    image=vllm_image,
    cpu=4.0,
    memory=16384,
    volumes={MOUNT_DIR: vol},
    secrets=[hf_secret],
    timeout=3600,
)
def backup_hf_model_to_volume(
    repo_id: str,
    revision: str,
    backup_subdir: str,
) -> dict[str, Any]:
    """Back up an exact HF Hub model revision completely onto Modal Volume v2 (CPU-only)."""
    vol.reload()
    t0 = time.monotonic()
    from huggingface_hub import HfApi, snapshot_download  # noqa: PLC0415

    api = HfApi()
    info = api.model_info(repo_id=repo_id, revision=revision, files_metadata=True)
    expected = {
        s.rfilename: int(s.size)
        for s in (info.siblings or [])
        if s.size is not None and not s.rfilename.startswith(".git")
    }

    dst = Path(MOUNT_DIR) / "backups" / backup_subdir
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)

    snapshot_download(
        repo_id=repo_id,
        revision=revision,
        local_dir=str(dst),
    )
    shutil.rmtree(dst / ".cache", ignore_errors=True)

    verified: dict[str, int] = {}
    for rel, exp_sz in sorted(expected.items()):
        fp = dst / rel
        if not fp.is_file():
            raise FileNotFoundError(f"Backup missing expected file: {rel}")
        act_sz = fp.stat().st_size
        if act_sz != exp_sz:
            raise RuntimeError(f"Backup size mismatch for {rel}: got {act_sz}, expected {exp_sz}")
        verified[rel] = act_sz

    manifest = {
        "repo_id": repo_id,
        "revision_requested": revision,
        "resolved_sha": info.sha,
        "backup_vol_path": str(dst),
        "num_files": len(verified),
        "total_bytes": sum(verified.values()),
        "files": verified,
        "backed_up_utc": datetime.now(UTC).isoformat(),
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    (dst / "backup_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    vol.commit()
    return manifest


@app.function(
    image=vllm_image,
    cpu=4.0,
    memory=16384,
    volumes={MOUNT_DIR: vol},
    secrets=[hf_secret],
    timeout=3600,
)
def upload_volume_model_to_hf(
    merged_vol_path: str,
    repo_id: str,
    commit_message: str,
    private: bool = True,
) -> dict[str, Any]:
    """Upload a verified BF16 checkpoint from Modal Volume v2 to HF Hub cleanly (CPU-only)."""
    vol.reload()
    t0 = time.monotonic()
    from huggingface_hub import HfApi  # noqa: PLC0415

    src = Path(merged_vol_path)
    if not src.is_dir():
        raise FileNotFoundError(f"Merged checkpoint directory not found: {src}")
    for req in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        if not (src / req).is_file():
            raise FileNotFoundError(f"Merged checkpoint missing required file {req} in {src}")
    sf_files = sorted(src.glob("model*.safetensors"))
    if not sf_files:
        raise FileNotFoundError(f"No model*.safetensors found in {src}")

    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    api.upload_folder(
        folder_path=str(src),
        repo_id=repo_id,
        repo_type="model",
        commit_message=commit_message,
        ignore_patterns=[
            ".tmp*",
            "*/.tmp*",
            "*.tmp",
            ".fuse_hidden*",
            "*/.fuse_hidden*",
            ".cache*",
            "*/.cache*",
            "backup_manifest.json",
        ],
        delete_patterns=[
            "model*.safetensors",
            "model.safetensors.index.json",
            ".tmp*",
            "*.tmp",
            ".fuse_hidden*",
        ],
    )
    info = api.model_info(repo_id=repo_id, files_metadata=True)
    files = {s.rfilename: int(s.size or 0) for s in (info.siblings or [])}
    bad_tmp = [f for f in files if ".tmp" in f or ".fuse_hidden" in f]
    if bad_tmp:
        raise RuntimeError(f"Temporary files detected on Hub after upload: {bad_tmp}")
    return {
        "repo_id": repo_id,
        "private": info.private,
        "sha": info.sha,
        "num_files": len(files),
        "total_bytes": sum(files.values()),
        "files": files,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
