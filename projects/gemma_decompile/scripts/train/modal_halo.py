"""Modal 1xH100 launcher for Halo 1.3.0 SFT, Student vLLM rollouts, and Offline GRPO.

Follows ``human-docs/modal.md`` using prebuilt Halo 1.3.0 Amazon ECR Public images,
Modal Volume v2 (``/mnt/halo``), and ``huggingface-secret``.

Note:
    Per ``human-docs/modal.md``, use Modal Image Builder ``2025.06`` or newer
    (e.g. ``MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run ...``) so Modal keeps its
    runtime separate from Halo's container Python packages.

Examples:
    Smoke test (3 steps of E4B LoRA SFT):
        MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run projects/gemma_decompile/scripts/train/modal_halo.py --job smoke_sft

    Full Stage-1 E4B SFT (LoRA + automatic PEFT merge onto /mnt/halo, optional private Hub push):
        MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run projects/gemma_decompile/scripts/train/modal_halo.py --job train_sft_e4b --hub-model-id johmaru/gemma-4-e4b-decompile-sft

    Stage-2 Student K=6 rollout collection (vLLM serve + CVerifier scoring):
        MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run projects/gemma_decompile/scripts/train/modal_halo.py --job collect_student_rollouts

    Stage-2 Offline GRPO:
        MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run projects/gemma_decompile/scripts/train/modal_halo.py --job train_offline_grpo_e4b
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import Any

try:
    import modal
except ImportError:
    modal = None  # type: ignore[assignment]

APP_NAME = "halo-gemma-decompile"
VOLUME_NAME = "halo-runs"
VOLUME_MOUNT = "/mnt/halo"
HF_SECRET_NAME = "huggingface-secret"

HALO_HOPPER_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
HALO_VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"

LOCAL_PROJECT_DIR = "projects/gemma_decompile"
REMOTE_WORKSPACE = "/workspace"
REMOTE_PROJECT_DIR = f"{REMOTE_WORKSPACE}/{LOCAL_PROJECT_DIR}"
REMOTE_HALO_COMPAT_DIR = f"{REMOTE_PROJECT_DIR}/scripts/train/halo_compat"

SFT_LORA_CONFIG = f"{LOCAL_PROJECT_DIR}/configs/halo/sft_gemma4_e4b_lora.yaml"
SFT_FULL_CONFIG = f"{LOCAL_PROJECT_DIR}/configs/halo/sft_gemma4_e4b_full.yaml"
OFFLINE_GRPO_LORA_CONFIG = f"{LOCAL_PROJECT_DIR}/configs/halo/offline_grpo_gemma4_e4b_lora.yaml"
THINKING_TOGGLE_TEMPLATE = (
    f"{REMOTE_PROJECT_DIR}/configs/halo/templates/gemma4-text-thinking-toggle.jinja"
)

DEFAULT_BASE_MODEL = "google/gemma-4-E4B-it"
DEFAULT_MERGED_CKPT = f"{VOLUME_MOUNT}/checkpoints/sft-gemma4-e4b-merged"
DEFAULT_OFFLINE_GRPO_MERGED_NAME = "offline-grpo-gemma4-e4b-merged"
DEFAULT_STUDENT_ROLLOUTS = f"{VOLUME_MOUNT}/rollouts/rollouts_student.jsonl"
DEFAULT_HUB_TRAIN_REPO = "johmaru/gemma-decompile-halo"
HUB_UPLOAD_IGNORE_PATTERNS: tuple[str, ...] = (
    ".tmp*",
    "*/.tmp*",
    "*.tmp",
    ".fuse_hidden*",
    "*/.fuse_hidden*",
)

VLLM_IMAGE_BASE_PYTHONPATH = "/opt/vllm_patches:/opt/nccl_compat"

SHARED_CONTAINER_ENV: dict[str, str] = {
    "PYTHONPATH": f"{REMOTE_HALO_COMPAT_DIR}:{REMOTE_WORKSPACE}:{REMOTE_PROJECT_DIR}/src",
    "CUDA_DEVICE_MAX_CONNECTIONS": "1",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "HF_HOME": f"{VOLUME_MOUNT}/hf",
    "HF_DATASETS_CACHE": "/tmp/hf_datasets",
    "TMPDIR": "/tmp",
    "HALO_DATASET_NUM_PROC": "1",
    "HALO_DATA_ROOT": VOLUME_MOUNT,
    "HALO_IN_CONTAINER": "1",
}

VLLM_CONTAINER_ENV: dict[str, str] = {
    **SHARED_CONTAINER_ENV,
    "PYTHONPATH": f"{VLLM_IMAGE_BASE_PYTHONPATH}:{REMOTE_WORKSPACE}:{REMOTE_PROJECT_DIR}/src",
}

_CHECKPOINT_DIR_RE = re.compile(r"^checkpoint-(\d+)$")
_HUB_REPO_RE = re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$")


def is_hub_repo_id(model_ref: str) -> bool:
    """Return True when ``model_ref`` is a Hugging Face Hub ``<owner>/<name>`` identifier."""
    return bool(_HUB_REPO_RE.fullmatch(model_ref.strip()))


def _has_checkpoint_artifacts(path: Path, *, require_adapter: bool = False) -> bool:
    """Return True when ``path`` directly contains adapter or model checkpoint artifacts."""
    if (path / "adapter_config.json").is_file():
        return True
    if require_adapter:
        return False
    return (
        (path / "config.json").is_file()
        or (path / "model.safetensors.index.json").is_file()
        or any(path.glob("model*.safetensors"))
    )


def resolve_latest_checkpoint_dir(
    root: str | Path,
    *,
    require_adapter: bool = False,
) -> Path:
    """Resolve ``root`` or its highest-step ``checkpoint-<N>`` subdirectory containing artifacts.

    Halo trainers save checkpoints under ``<output_dir>/checkpoint-<step>/`` rather than
    directly inside ``<output_dir>``. Raises ``FileNotFoundError`` if no valid checkpoint exists.
    """
    base = Path(root)
    if not base.is_dir():
        raise FileNotFoundError(f"Checkpoint root directory does not exist: {base}")
    if _has_checkpoint_artifacts(base, require_adapter=require_adapter):
        return base

    candidates: list[tuple[int, Path]] = []
    for entry in base.iterdir():
        if not entry.is_dir():
            continue
        match = _CHECKPOINT_DIR_RE.fullmatch(entry.name)
        if match and _has_checkpoint_artifacts(entry, require_adapter=require_adapter):
            candidates.append((int(match.group(1)), entry))

    if not candidates:
        expected = "adapter_config.json" if require_adapter else "adapter_config.json or config.json"
        raise FileNotFoundError(
            f"No valid checkpoint directory containing {expected} found under {base} "
            "(expected direct artifacts or checkpoint-<N> subdirectories)."
        )
    candidates.sort(key=lambda item: item[0])
    return candidates[-1][1]


def push_checkpoint_to_private_hub(
    *,
    local_dir: str | Path,
    hub_model_id: str,
    commit_message: str = "Upload trained Halo checkpoint",
) -> str:
    """Create (if needed) a strictly private HF Hub model repo and upload ``local_dir``."""
    repo_id = hub_model_id.strip()
    if not repo_id:
        raise ValueError("hub_model_id must be a non-empty '<owner>/<repo>' string")
    artifact_dir = Path(local_dir)
    if not artifact_dir.is_dir():
        raise FileNotFoundError(f"Checkpoint directory to upload does not exist: {artifact_dir}")

    from huggingface_hub import HfApi  # noqa: PLC0415

    api = HfApi()
    api.create_repo(
        repo_id=repo_id,
        repo_type="model",
        private=True,
        exist_ok=True,
    )
    api.upload_folder(
        folder_path=str(artifact_dir),
        repo_id=repo_id,
        repo_type="model",
        commit_message=commit_message,
        ignore_patterns=list(HUB_UPLOAD_IGNORE_PATTERNS),
    )
    return repo_id


def ensure_volume_dirs(root: str = VOLUME_MOUNT) -> None:
    """Create standard cache, data, rollout, and checkpoint directories on the Modal Volume."""
    base = Path(root)
    for subdir in ("hf", "hf/datasets", "tmp", "checkpoints", "rollouts", "data"):
        (base / subdir).mkdir(parents=True, exist_ok=True)


def build_sft_command(
    *,
    mode: str = "lora",
    output_dir: str,
    max_steps: int | None = None,
    report_to: str = "none",
    overwrite_output_dir: bool = False,
    extra_overrides: Sequence[str] = (),
) -> list[str]:
    """Build the single-node 1xH100 ``torchrun`` SFT command."""
    if mode not in ("lora", "full"):
        raise ValueError(f"Unsupported SFT mode {mode!r}; expected 'lora' or 'full'")
    config_path = SFT_LORA_CONFIG if mode == "lora" else SFT_FULL_CONFIG
    cmd = [
        "torchrun",
        "--nproc_per_node=1",
        "scripts/training/sft.py",
        config_path,
        f"--output_dir={output_dir}",
        f"--report_to={report_to}",
    ]
    if max_steps is not None:
        cmd.extend(
            [
                f"--max_steps={max_steps}",
                f"--save_steps={max_steps}",
                f"--eval_steps={max_steps}",
            ]
        )
    if overwrite_output_dir:
        cmd.append("--overwrite_output_dir=true")
    cmd.extend(extra_overrides)
    return cmd


def build_merge_lora_command(
    *,
    adapter_dir: str,
    output_dir: str = DEFAULT_MERGED_CKPT,
    dtype: str = "bfloat16",
    streaming: bool = True,
    python_executable: str = sys.executable,
) -> list[str]:
    """Build the Stage-1 LoRA merge command targeting the mounted Halo workspace."""
    cmd = [
        python_executable,
        f"{REMOTE_PROJECT_DIR}/scripts/train/merge_sft_lora.py",
        "--adapter-dir",
        adapter_dir,
        "--output-dir",
        output_dir,
        "--halo-dir",
        REMOTE_WORKSPACE,
        "--dtype",
        dtype,
    ]
    if streaming:
        cmd.append("--streaming")
    return cmd


def build_vllm_serve_command(
    *,
    model_dir: str,
    served_model_name: str,
    port: int = 8000,
    max_model_len: int = 32768,
    gpu_memory_utilization: float = 0.90,
    chat_template: str = THINKING_TOGGLE_TEMPLATE,
    dtype: str = "bfloat16",
) -> list[str]:
    """Build the local ``vllm serve`` command for Student rollout collection."""
    return [
        "vllm",
        "serve",
        model_dir,
        "--served-model-name",
        served_model_name,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--dtype",
        dtype,
        "--chat-template",
        chat_template,
        "--max-model-len",
        str(max_model_len),
        "--gpu-memory-utilization",
        f"{gpu_memory_utilization:.2f}",
        "--enable-prefix-caching",
    ]


def build_student_rollout_command(
    *,
    tasks_path: str,
    output_path: str = DEFAULT_STUDENT_ROLLOUTS,
    base_url: str = "http://127.0.0.1:8000/v1",
    model_name: str = "gemma-4-e4b-sft-merged",
    n_samples: int = 6,
    temperature: float = 1.0,
    top_p: float = 0.95,
    top_k: int = 64,
    max_tokens: int = 8192,
    concurrency: int = 64,
    run_timeout: float = 2.0,
    limit: int | None = None,
    resume: bool = True,
    python_executable: str = sys.executable,
) -> list[str]:
    """Build the ``generate_rollouts --mode student`` CLI command."""
    cmd = [
        python_executable,
        "-m",
        "scripts.train_prep.generate_rollouts",
        "--mode",
        "student",
        "--tasks",
        tasks_path,
        "--student-base-url",
        base_url,
        "--student-model",
        model_name,
        "--student-n-samples",
        str(n_samples),
        "--student-temperature",
        str(temperature),
        "--student-top-p",
        str(top_p),
        "--student-top-k",
        str(top_k),
        "--student-max-tokens",
        str(max_tokens),
        "--student-output",
        output_path,
        "--concurrency",
        str(concurrency),
        "--run-timeout",
        str(run_timeout),
    ]
    if resume:
        cmd.append("--resume")
    if limit is not None:
        cmd.extend(["--limit", str(limit)])
    return cmd


def build_offline_grpo_command(
    *,
    model_dir: str = DEFAULT_BASE_MODEL,
    output_dir: str = f"{VOLUME_MOUNT}/checkpoints/offline-grpo-gemma4-e4b-lora",
    config_path: str = OFFLINE_GRPO_LORA_CONFIG,
    report_to: str = "none",
    overwrite_output_dir: bool = False,
    extra_overrides: Sequence[str] = (),
) -> list[str]:
    """Build the single-node 1xH100 ``torchrun`` Offline GRPO command."""
    cmd = [
        "torchrun",
        "--nproc_per_node=1",
        "scripts/training/grpo/offline.py",
        config_path,
        f"--model_name_or_path={model_dir}",
        f"--output_dir={output_dir}",
        f"--report_to={report_to}",
    ]
    if overwrite_output_dir:
        cmd.append("--overwrite_output_dir=true")
    cmd.extend(extra_overrides)
    return cmd


def _wait_for_vllm_health(
    *,
    health_url: str,
    proc: subprocess.Popen[Any],
    timeout_s: float = 420.0,
) -> None:
    """Poll vLLM ``/health`` until ready or fail fast if the server process exits."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"vllm serve exited prematurely with returncode={proc.returncode}")
        try:
            with urllib.request.urlopen(health_url, timeout=5.0) as resp:
                if resp.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError, OSError):
            pass
        time.sleep(3.0)
    raise TimeoutError(f"vllm serve did not become healthy at {health_url} within {timeout_s:.0f}s")


def _materialize_hub_tasks_jsonl(
    *,
    hub_repo: str,
    hub_config: str,
    dest_path: Path,
) -> Path:
    """Download ``train`` + ``test`` task splits from HF Hub into a local JSONL for rollout sampling."""
    from datasets import load_dataset  # noqa: PLC0415

    ds_dict = load_dataset(hub_repo, hub_config)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with dest_path.open("w", encoding="utf-8") as fh:
        for split_name in ("train", "test"):
            if split_name not in ds_dict:
                continue
            for row in ds_dict[split_name]:
                fh.write(json.dumps(dict(row)) + "\n")
                count += 1
    if count == 0:
        raise RuntimeError(f"Loaded 0 task rows from {hub_repo}:{hub_config}")
    return dest_path


def _write_dataset_override_yaml(base_config_path: Path, dataset_spec: str) -> Path:
    """Write a temporary YAML copying ``base_config_path`` with an overridden ``dataset`` value."""
    import yaml  # noqa: PLC0415

    cfg = yaml.safe_load(base_config_path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError(f"Invalid YAML mapping in {base_config_path}")
    cfg["dataset"] = dataset_spec
    fd, tmp_name = tempfile.mkstemp(prefix="halo_offline_grpo_", suffix=".yaml", dir="/tmp")
    os.close(fd)
    tmp_path = Path(tmp_name)
    tmp_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return tmp_path


if modal is not None:
    app = modal.App(APP_NAME)
    volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)
    hf_secret = modal.Secret.from_name(HF_SECRET_NAME)

    train_image = (
        modal.Image.from_registry(HALO_HOPPER_IMAGE)
        .entrypoint([])
        .env(SHARED_CONTAINER_ENV)
        .add_local_dir(LOCAL_PROJECT_DIR, remote_path=REMOTE_PROJECT_DIR)
    )

    vllm_image = (
        modal.Image.from_registry(HALO_VLLM_IMAGE)
        .entrypoint([])
        .apt_install("build-essential")
        .pip_install("datasets>=3.0")
        .env(VLLM_CONTAINER_ENV)
        .add_local_dir(LOCAL_PROJECT_DIR, remote_path=REMOTE_PROJECT_DIR)
    )

    @app.function(
        image=train_image,
        gpu="H100",
        volumes={VOLUME_MOUNT: volume},
        secrets=[hf_secret],
        timeout=3600,
    )
    def smoke_sft(
        mode: str = "lora",
        max_steps: int = 3,
        output_name: str = "smoke-sft-gemma4-e4b",
    ) -> int:
        """Run a 3-step 1xH100 SFT smoke check verifying Hub dataset loading, training, and saving."""
        ensure_volume_dirs()
        os.chdir(REMOTE_WORKSPACE)
        out_dir = f"{VOLUME_MOUNT}/checkpoints/{output_name}"
        cmd = build_sft_command(
            mode=mode,
            output_dir=out_dir,
            max_steps=max_steps,
            report_to="none",
            overwrite_output_dir=True,
        )
        print("Running smoke_sft:", " ".join(cmd), flush=True)  # noqa: T201
        proc = subprocess.run(cmd, check=False)
        volume.commit()
        return proc.returncode

    @app.function(
        image=train_image,
        gpu="H100",
        volumes={VOLUME_MOUNT: volume},
        secrets=[hf_secret],
        timeout=6 * 3600,
    )
    def train_sft_e4b(
        mode: str = "lora",
        merge_lora: bool = True,
        output_name: str = "",
        merged_name: str = "sft-gemma4-e4b-merged",
        hub_model_id: str = "",
        overwrite_output_dir: bool = False,
        extra_overrides: list[str] | None = None,
    ) -> int:
        """Run Stage-1 Gemma-4 E4B SFT (LoRA or Full), merge LoRA, and optionally push privately."""
        ensure_volume_dirs()
        os.chdir(REMOTE_WORKSPACE)
        resolved_out_name = output_name or f"sft-gemma4-e4b-{mode}"
        out_dir = f"{VOLUME_MOUNT}/checkpoints/{resolved_out_name}"
        cmd = build_sft_command(
            mode=mode,
            output_dir=out_dir,
            report_to="none",
            overwrite_output_dir=overwrite_output_dir,
            extra_overrides=extra_overrides or (),
        )
        print("Running train_sft_e4b:", " ".join(cmd), flush=True)  # noqa: T201
        proc = subprocess.run(cmd, check=False)
        if proc.returncode != 0:
            volume.commit()
            return proc.returncode

        if mode == "lora" and merge_lora:
            adapter_ckpt = resolve_latest_checkpoint_dir(Path(out_dir), require_adapter=True)
            merged_dir = f"{VOLUME_MOUNT}/checkpoints/{merged_name}"
            merge_cmd = build_merge_lora_command(
                adapter_dir=str(adapter_ckpt),
                output_dir=merged_dir,
            )
            print("Merging Stage-1 LoRA adapters:", " ".join(merge_cmd), flush=True)  # noqa: T201
            merge_proc = subprocess.run(merge_cmd, check=False)
            if merge_proc.returncode != 0:
                volume.commit()
                return merge_proc.returncode
            final_artifact_dir = Path(merged_dir)
        else:
            final_artifact_dir = resolve_latest_checkpoint_dir(
                Path(out_dir),
                require_adapter=(mode == "lora"),
            )

        volume.commit()
        if hub_model_id.strip():
            print(  # noqa: T201
                f"Pushing {final_artifact_dir} to private HF Hub model repo {hub_model_id.strip()}",
                flush=True,
            )
            push_checkpoint_to_private_hub(
                local_dir=final_artifact_dir,
                hub_model_id=hub_model_id,
                commit_message=f"Upload Halo Stage-1 SFT ({mode}) checkpoint",
            )
        return 0

    @app.function(
        image=vllm_image,
        gpu="H100",
        volumes={VOLUME_MOUNT: volume},
        secrets=[hf_secret],
        timeout=6 * 3600,
    )
    def collect_student_rollouts(
        model_dir: str = DEFAULT_BASE_MODEL,
        served_model_name: str = "gemma-4-e4b-base",
        n_samples: int = 6,
        concurrency: int = 64,
        tasks_jsonl: str = "",
        hub_tasks_repo: str = DEFAULT_HUB_TRAIN_REPO,
        hub_tasks_config: str = "env_grpo",
        output_jsonl: str = DEFAULT_STUDENT_ROLLOUTS,
        temperature: float = 1.0,
        top_p: float = 0.95,
        top_k: int = 64,
        max_model_len: int = 32768,
        max_tokens: int = 8192,
        run_timeout: float = 2.0,
        limit: int | None = None,
        resume: bool = True,
    ) -> int:
        """Serve ``model_dir`` (Hub ID or Volume path) with vLLM on 1xH100 and collect Student K=6 rollouts."""
        ensure_volume_dirs()
        volume.reload()
        if not is_hub_repo_id(model_dir) and not Path(model_dir).is_dir():
            raise FileNotFoundError(
                f"Model checkpoint not found on Volume: {model_dir} "
                "(expected a local directory or a Hugging Face Hub '<owner>/<name>' ID)."
            )

        if tasks_jsonl and Path(tasks_jsonl).is_file():
            resolved_tasks = Path(tasks_jsonl)
        else:
            resolved_tasks = _materialize_hub_tasks_jsonl(
                hub_repo=hub_tasks_repo,
                hub_config=hub_tasks_config,
                dest_path=Path(f"{VOLUME_MOUNT}/data/decompile_tasks_{hub_tasks_config}.jsonl"),
            )

        vllm_cmd = build_vllm_serve_command(
            model_dir=model_dir,
            served_model_name=served_model_name,
            max_model_len=max_model_len,
        )
        print("Starting vLLM server:", " ".join(vllm_cmd), flush=True)  # noqa: T201
        vllm_proc = subprocess.Popen(vllm_cmd)
        try:
            _wait_for_vllm_health(health_url="http://127.0.0.1:8000/health", proc=vllm_proc)
            rollout_cmd = build_student_rollout_command(
                tasks_path=str(resolved_tasks),
                output_path=output_jsonl,
                model_name=served_model_name,
                n_samples=n_samples,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                max_tokens=max_tokens,
                concurrency=concurrency,
                run_timeout=run_timeout,
                limit=limit,
                resume=resume,
            )
            env = dict(os.environ)
            env["PYTHONPATH"] = f"{REMOTE_PROJECT_DIR}:{REMOTE_PROJECT_DIR}/src:{REMOTE_WORKSPACE}"
            print("Running Student rollouts:", " ".join(rollout_cmd), flush=True)  # noqa: T201
            proc = subprocess.run(rollout_cmd, cwd=REMOTE_PROJECT_DIR, env=env, check=False)
            return proc.returncode
        finally:
            if vllm_proc.poll() is None:
                vllm_proc.terminate()
                try:
                    vllm_proc.wait(timeout=30.0)
                except subprocess.TimeoutExpired:
                    vllm_proc.kill()
                    vllm_proc.wait(timeout=10.0)
            volume.commit()

    @app.function(
        image=train_image,
        gpu="H100",
        volumes={VOLUME_MOUNT: volume},
        secrets=[hf_secret],
        timeout=6 * 3600,
    )
    def train_offline_grpo_e4b(
        model_dir: str = DEFAULT_BASE_MODEL,
        output_name: str = "offline-grpo-gemma4-e4b-lora",
        merge_lora: bool = True,
        merged_name: str = DEFAULT_OFFLINE_GRPO_MERGED_NAME,
        dataset_override: str = "",
        hub_model_id: str = "",
        overwrite_output_dir: bool = False,
        extra_overrides: list[str] | None = None,
    ) -> int:
        """Run Stage-2 Gemma-4 E4B Offline GRPO on 1xH100 with optional streaming LoRA merge."""
        ensure_volume_dirs()
        volume.reload()
        os.chdir(REMOTE_WORKSPACE)
        if not is_hub_repo_id(model_dir) and not Path(model_dir).is_dir():
            raise FileNotFoundError(
                f"Model checkpoint not found on Volume: {model_dir} "
                "(expected a local directory or a Hugging Face Hub '<owner>/<name>' ID)."
            )

        config_path = OFFLINE_GRPO_LORA_CONFIG
        tmp_cfg: Path | None = None
        if dataset_override:
            tmp_cfg = _write_dataset_override_yaml(Path(OFFLINE_GRPO_LORA_CONFIG), dataset_override)
            config_path = str(tmp_cfg)

        out_dir = f"{VOLUME_MOUNT}/checkpoints/{output_name}"
        cmd = build_offline_grpo_command(
            model_dir=model_dir,
            output_dir=out_dir,
            config_path=config_path,
            report_to="none",
            overwrite_output_dir=overwrite_output_dir,
            extra_overrides=extra_overrides or (),
        )
        print("Running train_offline_grpo_e4b:", " ".join(cmd), flush=True)  # noqa: T201
        try:
            proc = subprocess.run(cmd, check=False)
            if proc.returncode != 0:
                return proc.returncode

            if merge_lora:
                adapter_ckpt = resolve_latest_checkpoint_dir(Path(out_dir), require_adapter=True)
                merged_dir = f"{VOLUME_MOUNT}/checkpoints/{merged_name}"
                merge_cmd = build_merge_lora_command(
                    adapter_dir=str(adapter_ckpt),
                    output_dir=merged_dir,
                    streaming=True,
                )
                print("Merging Stage-2 Offline GRPO LoRA adapters:", " ".join(merge_cmd), flush=True)  # noqa: T201
                merge_proc = subprocess.run(merge_cmd, check=False)
                if merge_proc.returncode != 0:
                    return merge_proc.returncode
                final_artifact_dir = Path(merged_dir)
            else:
                final_artifact_dir = resolve_latest_checkpoint_dir(Path(out_dir), require_adapter=True)

            if hub_model_id.strip():
                volume.commit()
                push_checkpoint_to_private_hub(
                    local_dir=final_artifact_dir,
                    hub_model_id=hub_model_id,
                    commit_message="Upload Halo Stage-2 Offline GRPO checkpoint",
                )
            return 0
        finally:
            if tmp_cfg is not None and tmp_cfg.exists():
                tmp_cfg.unlink()
            volume.commit()

    @app.local_entrypoint()
    def main(
        job: str = "smoke_sft",
        mode: str = "lora",
        max_steps: int = 3,
        merge_lora: bool = True,
        hub_model_id: str = "",
        model_dir: str = DEFAULT_BASE_MODEL,
        n_samples: int = 6,
        concurrency: int = 64,
        limit: int = 0,
        dataset_override: str = "",
    ) -> None:
        """Dispatch Modal Halo jobs by name (smoke_sft, train_sft_e4b, collect_student_rollouts, train_offline_grpo_e4b)."""
        if job == "smoke_sft":
            rc = smoke_sft.remote(mode=mode, max_steps=max_steps)
        elif job == "train_sft_e4b":
            rc = train_sft_e4b.remote(
                mode=mode,
                merge_lora=merge_lora,
                hub_model_id=hub_model_id,
            )
        elif job == "collect_student_rollouts":
            rc = collect_student_rollouts.remote(
                model_dir=model_dir,
                n_samples=n_samples,
                concurrency=concurrency,
                limit=limit or None,
            )
        elif job == "train_offline_grpo_e4b":
            rc = train_offline_grpo_e4b.remote(
                model_dir=model_dir,
                merge_lora=merge_lora,
                dataset_override=dataset_override,
                hub_model_id=hub_model_id,
            )
        else:
            raise SystemExit(
                f"Unknown --job {job!r}; choose from "
                "('smoke_sft', 'train_sft_e4b', 'collect_student_rollouts', 'train_offline_grpo_e4b')"
            )
        if rc != 0:
            raise SystemExit(rc)
