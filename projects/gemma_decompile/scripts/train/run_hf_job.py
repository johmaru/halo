#!/usr/bin/env python
"""Launch Gemma-4 E4B SFT, vLLM Eval/Rollout, and Offline GRPO jobs on Hugging Face Jobs.

Follows ``human-docs/huggingface-jobs.md`` using ``hf jobs run``, Amazon ECR Public Halo 1.3.0
images, a private Hugging Face Storage Bucket mounted at ``/outputs``, and environment-backed
secrets (``--secrets HF_TOKEN``, ``--secrets GITHUB_TOKEN``).

Because the public Halo 1.3.0 image at ``/workspace`` does not contain local edits, each job
sparsely clones ``projects/gemma_decompile`` from ``johmaru/halo-private`` (default branch
``work``) into ``/workspace/projects/gemma_decompile`` inside the container using
``GITHUB_TOKEN`` via an ephemeral git auth header (never hardcoded or printed).

Prerequisites:
    1. ``pip install -U "huggingface_hub>=1.8.0"``
    2. ``hf auth login`` (token with ``job.write``; add ``repo.write`` for private Hub pushes)
    3. ``hf buckets create halo-runs --private``
    4. Export ``HF_TOKEN`` and ``GITHUB_TOKEN`` in your shell before running without ``--dry-run``

Examples:
    Preview a 3-step E4B LoRA smoke test on 1x H200 (no submission):
        python projects/gemma_decompile/scripts/train/run_hf_job.py smoke_sft --dry-run

    Submit a 3-step E4B LoRA smoke test on 1x H200:
        python projects/gemma_decompile/scripts/train/run_hf_job.py smoke_sft

    Submit Stage-1 E4B LoRA SFT with automatic PEFT merge on 1x H200:
        python projects/gemma_decompile/scripts/train/run_hf_job.py train_sft_e4b \\
            --variant lora --merge-lora

    Submit Stage-1 E4B LoRA SFT + merge + private Hub push:
        python projects/gemma_decompile/scripts/train/run_hf_job.py train_sft_e4b \\
            --variant lora --merge-lora --push-to-hub \\
            --hub-model-id johmaru/gemma4-e4b-decompile-sft-merged

    Submit Stage-1 E4B Full Fine-Tune on 1x H200:
        python projects/gemma_decompile/scripts/train/run_hf_job.py train_sft_e4b \\
            --variant full --flavor h200 --timeout 6h
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shlex
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, TextIO
from urllib.parse import urlparse

import yaml

HALO_HOPPER_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
HALO_BLACKWELL_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
HALO_VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"

FLAVOR_SPECS: dict[str, tuple[str, int]] = {
    "h200": (HALO_HOPPER_IMAGE, 1),
    "h200x2": (HALO_HOPPER_IMAGE, 2),
    "h200x4": (HALO_HOPPER_IMAGE, 4),
    "h200x8": (HALO_HOPPER_IMAGE, 8),
    "rtx-pro-6000": (HALO_BLACKWELL_IMAGE, 1),
    "rtx-pro-6000x2": (HALO_BLACKWELL_IMAGE, 2),
    "rtx-pro-6000x4": (HALO_BLACKWELL_IMAGE, 4),
    "rtx-pro-6000x8": (HALO_BLACKWELL_IMAGE, 8),
}
MERGE_EXTRA_FLAVORS: dict[str, tuple[str, int]] = {
    "cpu-xl": (HALO_HOPPER_IMAGE, 1),
    "cpu-performance": (HALO_HOPPER_IMAGE, 1),
    "l4x1": (HALO_HOPPER_IMAGE, 1),
    "l40sx1": (HALO_HOPPER_IMAGE, 1),
    "a10g-large": (HALO_HOPPER_IMAGE, 1),
    "a100-large": (HALO_HOPPER_IMAGE, 1),
}

DEFAULT_FLAVOR = "h200"
DEFAULT_BUCKET = "johmaru/halo-runs"
BUCKET_MOUNT = "/outputs"

REMOTE_WORKSPACE = "/workspace"
LOCAL_PROJECT_DIR = "projects/gemma_decompile"
REMOTE_PROJECT_DIR = f"{REMOTE_WORKSPACE}/{LOCAL_PROJECT_DIR}"
REMOTE_HALO_COMPAT_DIR = f"{REMOTE_PROJECT_DIR}/scripts/train/halo_compat"

DEFAULT_REPO_URL = "https://github.com/johmaru/halo-private.git"
DEFAULT_BRANCH = "work"
DEFAULT_HUB_TRAIN_REPO = "johmaru/gemma-decompile-halo"
DEFAULT_HUB_TRAIN_CONFIG = "sft"
DEFAULT_OFFLINE_GRPO_DATASET_CONFIG = "offline_grpo"
DEFAULT_MERGED_NAME = "sft-gemma4-e4b-merged"
DEFAULT_OFFLINE_GRPO_OUTPUT_NAME = "offline-grpo-gemma4-e4b-lora"
DEFAULT_OFFLINE_GRPO_SMOKE_OUTPUT_NAME = "smoke-offline-grpo-gemma4-e4b"
DEFAULT_OFFLINE_GRPO_MERGED_NAME = "offline-grpo-gemma4-e4b-merged"
DEFAULT_OFFLINE_GRPO_HUB_MODEL_ID = "johmaru/gemma4-e4b-decompile-grpo-merged"
DEFAULT_MERGE_ADAPTER_DIR = f"{BUCKET_MOUNT}/checkpoints/{DEFAULT_OFFLINE_GRPO_OUTPUT_NAME}"
DEFAULT_SFT_MODEL = "johmaru/gemma4-e4b-decompile-sft-merged"
DEFAULT_BASE_MODEL = "google/gemma-4-E4B-it"
DEFAULT_EVAL_DATASET_REPO = "johmaru/gemma-decompile-eval"
DEFAULT_EVAL_RUN_ID = "sft-e4b-holdout"
DEFAULT_ROLLOUT_RUN_ID = "sft-e4b-student"
DEFAULT_ROLLOUT_TASKS_CONFIG = "env_grpo"
DEFAULT_VLLM_SERVED_SFT_NAME = "gemma-4-e4b-sft-merged"
DEFAULT_VLLM_SERVED_BASE_NAME = "gemma-4-e4b-base"
DEFAULT_VLLM_MAX_MODEL_LEN = 24576
DEFAULT_ROLLOUT_MAX_MODEL_LEN = 32768
DEFAULT_VLLM_MAX_TOKENS = 8192
DEFAULT_VLLM_CONCURRENCY = 32
DEFAULT_ROLLOUT_CONCURRENCY = 64
DEFAULT_ROLLOUT_TOP_P = 0.95
DEFAULT_ROLLOUT_TOP_K = 64
DEFAULT_ROLLOUT_RUN_TIMEOUT = 2.0
DEFAULT_VLLM_GPU_MEM_UTIL = 0.90
DEFAULT_VLLM_PORT = 8000
THINKING_TOGGLE_TEMPLATE = (
    f"{REMOTE_PROJECT_DIR}/configs/halo/templates/gemma4-text-thinking-toggle.jinja"
)
THINKING_ON_TEMPLATE = (
    f"{REMOTE_PROJECT_DIR}/configs/halo/templates/gemma4-text-thinking-on.jinja"
)
GEMMA4_26B_CHAT_TEMPLATE = (
    f"{REMOTE_PROJECT_DIR}/configs/halo/templates/gemma4-26b-chat.jinja"
)
DEFAULT_HF_HOME = f"{BUCKET_MOUNT}/hf"
DEFAULT_LORA_SWEEP_RUN_ID = "grpo-v2-lora-sweep"
DEFAULT_LORA_SWEEP_MAX_RANK = 64
DEFAULT_LORA_SWEEP_CANDIDATES: tuple[tuple[str, str, float], ...] = (
    (
        "ckpt200",
        f"{BUCKET_MOUNT}/checkpoints/offline-grpo-v2-gemma4-e4b-lora/checkpoint-200",
        1.0,
    ),
    (
        "ckpt200_a05",
        f"{BUCKET_MOUNT}/checkpoints/offline-grpo-v2-gemma4-e4b-lora/checkpoint-200",
        0.5,
    ),
    (
        "ckpt277_a05",
        f"{BUCKET_MOUNT}/checkpoints/offline-grpo-v2-gemma4-e4b-lora/checkpoint-277",
        0.5,
    ),
    (
        "ckpt277_a035",
        f"{BUCKET_MOUNT}/checkpoints/offline-grpo-v2-gemma4-e4b-lora/checkpoint-277",
        0.35,
    ),
)
VLLM_IMAGE_BASE_PYTHONPATH = "/opt/vllm_patches:/opt/nccl_compat"
HUB_UPLOAD_IGNORE_PATTERNS: tuple[str, ...] = (
    ".tmp*",
    "*/.tmp*",
    "*.tmp",
    ".fuse_hidden*",
    "*/.fuse_hidden*",
)

VLLM_MODES: frozenset[str] = frozenset(
    {"eval_holdout", "eval_lora_sweep", "collect_student_rollouts"}
)
OFFLINE_GRPO_MODES: frozenset[str] = frozenset({"smoke_offline_grpo", "train_offline_grpo_e4b"})
VALID_MODES: tuple[str, ...] = (
    "smoke_sft",
    "train_sft_e4b",
    "eval_holdout",
    "eval_lora_sweep",
    "collect_student_rollouts",
    "smoke_offline_grpo",
    "train_offline_grpo_e4b",
    "merge_and_push",
)
VALID_VARIANTS: tuple[str, ...] = ("lora", "full")
VALID_MERGE_DTYPES: tuple[str, ...] = ("bfloat16", "float16", "float32")
VALID_REPORT_TO: frozenset[str] = frozenset({"none", "wandb", "tensorboard", "clearml", "all"})

SFT_CONFIGS: dict[str, str] = {
    "lora": f"{LOCAL_PROJECT_DIR}/configs/halo/sft_gemma4_e4b_lora.yaml",
    "full": f"{LOCAL_PROJECT_DIR}/configs/halo/sft_gemma4_e4b_full.yaml",
}
OFFLINE_GRPO_CONFIG = f"{LOCAL_PROJECT_DIR}/configs/halo/offline_grpo_gemma4_e4b_lora.yaml"
OFFLINE_GRPO_V2_CONFIG = f"{LOCAL_PROJECT_DIR}/configs/halo/offline_grpo_v2_gemma4_e4b_lora.yaml"
OFFLINE_GRPO_V2_26B_CONFIG = (
    f"{LOCAL_PROJECT_DIR}/configs/halo/offline_grpo_v2_gemma4_26b_a4b_lora.yaml"
)
_REPO_ROOT = Path(__file__).resolve().parents[4]

DEFAULT_TIMEOUTS: dict[str, str] = {
    "smoke_sft": "30m",
    "train_sft_e4b": "4h",
    "eval_holdout": "1h",
    "eval_lora_sweep": "90m",
    "collect_student_rollouts": "2h",
    "smoke_offline_grpo": "30m",
    "train_offline_grpo_e4b": "4h",
    "merge_and_push": "30m",
}

DEFAULT_CONTAINER_ENV: dict[str, str] = {
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "CUDA_DEVICE_MAX_CONNECTIONS": "1",
    "HF_HOME": f"{BUCKET_MOUNT}/hf",
    "HF_DATASETS_CACHE": "/tmp/hf_datasets",
    "TMPDIR": "/tmp",
    "HALO_DATASET_NUM_PROC": "1",
    "HALO_DATA_ROOT": BUCKET_MOUNT,
    "HALO_IN_CONTAINER": "1",
    "PYTHONPATH": f"{REMOTE_HALO_COMPAT_DIR}:{REMOTE_WORKSPACE}:{REMOTE_PROJECT_DIR}/src",
}

VLLM_CONTAINER_ENV: dict[str, str] = {
    "HF_HOME": f"{BUCKET_MOUNT}/hf",
    "HF_DATASETS_CACHE": "/tmp/hf_datasets",
    "TMPDIR": "/tmp",
    "HALO_IN_CONTAINER": "1",
    "PYTHONPATH": (
        f"{VLLM_IMAGE_BASE_PYTHONPATH}:{REMOTE_PROJECT_DIR}:"
        f"{REMOTE_PROJECT_DIR}/src:{REMOTE_WORKSPACE}"
    ),
}

_BRANCH_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]*$")
_HUB_REPO_RE = re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$")
_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_SAFE_ABS_PATH_RE = re.compile(r"^/[A-Za-z0-9._/-]+$")
_SAFE_CONFIG_PATH_RE = re.compile(r"^/?[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)*\.ya?ml$")
_TIMEOUT_RE = re.compile(r"^[1-9][0-9]*[smhd]$")
_FORBIDDEN_OVERRIDE_KEYS: frozenset[str] = frozenset(
    {
        "hub_token",
        "token",
        "push_to_hub",
        "hub_private_repo",
    }
)


def validate_mode(mode: str) -> str:
    """Validate the HF Job launcher mode."""
    if mode not in VALID_MODES:
        raise ValueError(f"Unsupported mode {mode!r}; expected one of {VALID_MODES}")
    return mode


def validate_variant(variant: str) -> str:
    """Validate the E4B SFT training variant."""
    if variant not in VALID_VARIANTS:
        raise ValueError(f"Unsupported variant {variant!r}; expected one of {VALID_VARIANTS}")
    return variant


def resolve_flavor_spec(flavor: str, *, mode: str | None = None) -> tuple[str, int]:
    """Return ``(halo_image, nproc)`` for a supported Hugging Face Jobs hardware flavor."""
    if flavor in FLAVOR_SPECS:
        return FLAVOR_SPECS[flavor]
    if mode == "merge_and_push" and flavor in MERGE_EXTRA_FLAVORS:
        return MERGE_EXTRA_FLAVORS[flavor]
    valid_flavors = (
        (*FLAVOR_SPECS, *MERGE_EXTRA_FLAVORS) if mode == "merge_and_push" else tuple(FLAVOR_SPECS)
    )
    valid = ", ".join(valid_flavors)
    raise ValueError(f"Unsupported HF Jobs flavor {flavor!r}; expected one of: {valid}")


def validate_branch(branch: str) -> str:
    """Validate a git branch name against unsafe refs or shell metacharacters."""
    if (
        not branch
        or not _BRANCH_RE.fullmatch(branch)
        or ".." in branch
        or "//" in branch
        or branch.endswith(("/", ".lock"))
    ):
        raise ValueError(
            f"Invalid git branch {branch!r}; use a simple ref like 'work' or 'feat/e4b-sft'"
        )
    return branch


def validate_repo_url(repo_url: str) -> str:
    """Validate an HTTPS repository URL and reject embedded credentials."""
    parsed = urlparse(repo_url)
    if parsed.scheme != "https" or not parsed.hostname or not parsed.path.strip("/"):
        raise ValueError(
            f"Invalid --repo-url {repo_url!r}; expected an https:// URL such as {DEFAULT_REPO_URL}"
        )
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise ValueError(
            "Do not embed credentials in --repo-url; pass GITHUB_TOKEN via HF Jobs secrets instead"
        )
    if any(ch.isspace() for ch in repo_url):
        raise ValueError(f"--repo-url must not contain whitespace: {repo_url!r}")
    return repo_url


def validate_hub_repo_id(repo_id: str, *, label: str) -> str:
    """Validate an ``<owner>/<name>`` Hugging Face Hub repository or bucket identifier."""
    if not _HUB_REPO_RE.fullmatch(repo_id):
        raise ValueError(f"Invalid {label} {repo_id!r}; expected '<owner>/<name>'")
    return repo_id


def validate_safe_name(name: str, *, label: str) -> str:
    """Validate a safe checkpoint or job identifier containing no path separators."""
    if not _SAFE_NAME_RE.fullmatch(name) or ".." in name:
        raise ValueError(f"Invalid {label} {name!r}; use only alphanumerics, '.', '_' or '-'")
    return name


def validate_container_path(path: str, *, label: str) -> str:
    """Validate a clean absolute container path without parent traversal or whitespace."""
    if not _SAFE_ABS_PATH_RE.fullmatch(path) or ".." in path.split("/"):
        raise ValueError(f"Invalid {label} {path!r}; expected an absolute container path")
    return path


def validate_config_path(config_path: str, *, label: str = "config_path") -> str:
    """Validate a repo-relative or container-absolute Halo YAML config path."""
    if not _SAFE_CONFIG_PATH_RE.fullmatch(config_path) or ".." in config_path.split("/"):
        raise ValueError(
            f"Invalid {label} {config_path!r}; expected a clean .yaml/.yml path without '..'"
        )
    return config_path


def _load_local_yaml_defaults(
    config_path: str,
) -> tuple[str | None, str | None, str | None, str | None]:
    """Read optional ``(hub_repo, dataset_config, output_name, model_name_or_path)`` from a local Halo YAML."""
    candidates: list[Path] = []
    if config_path.startswith("/"):
        candidates.append(Path(config_path))
        ws_prefix = f"{REMOTE_WORKSPACE}/"
        if config_path.startswith(ws_prefix):
            candidates.append(_REPO_ROOT / config_path.removeprefix(ws_prefix))
    else:
        candidates.append(_REPO_ROOT / config_path)

    local_path = next((p for p in candidates if p.is_file()), None)
    if local_path is None:
        return None, None, None, None

    parsed = yaml.safe_load(local_path.read_text(encoding="utf-8"))
    if not isinstance(parsed, dict):
        return None, None, None, None

    yaml_repo: str | None = None
    yaml_cfg: str | None = None
    raw_ds = parsed.get("dataset")
    if isinstance(raw_ds, str) and ":" in raw_ds:
        repo_part, cfg_part = raw_ds.rsplit(":", 1)
        if _HUB_REPO_RE.fullmatch(repo_part) and _SAFE_NAME_RE.fullmatch(cfg_part):
            yaml_repo = repo_part
            yaml_cfg = cfg_part

    yaml_out_name: str | None = None
    raw_out = parsed.get("output_dir")
    if isinstance(raw_out, str) and raw_out.strip():
        leaf = Path(raw_out.strip()).name
        if _SAFE_NAME_RE.fullmatch(leaf) and ".." not in leaf:
            yaml_out_name = leaf

    yaml_model: str | None = None
    raw_model = parsed.get("model_name_or_path")
    if isinstance(raw_model, str) and raw_model.strip():
        candidate_model = raw_model.strip()
        if _HUB_REPO_RE.fullmatch(candidate_model) or (
            _SAFE_ABS_PATH_RE.fullmatch(candidate_model)
            and ".." not in candidate_model.split("/")
        ):
            yaml_model = candidate_model

    return yaml_repo, yaml_cfg, yaml_out_name, yaml_model


def validate_model_source(model: str, *, label: str) -> str:
    """Validate a Hub model repo ID ('<owner>/<name>') or clean absolute container path."""
    if _HUB_REPO_RE.fullmatch(model):
        return model
    if _SAFE_ABS_PATH_RE.fullmatch(model) and ".." not in model.split("/"):
        return model
    raise ValueError(
        f"Invalid {label} {model!r}; expected '<owner>/<name>' or an absolute container path"
    )


def validate_timeout(timeout: str) -> str:
    """Validate an HF Jobs timeout duration such as ``30m`` or ``4h``."""
    if not _TIMEOUT_RE.fullmatch(timeout):
        raise ValueError(f"Invalid timeout {timeout!r}; expected e.g. '30m', '90m', '2h', '6h'")
    return timeout


def validate_lora_alpha_scale(scale: float) -> float:
    """Validate a multiplicative LoRA alpha scale factor (finite and strictly positive)."""
    if not isinstance(scale, (int, float)) or isinstance(scale, bool):
        raise ValueError(f"lora_alpha_scale must be numeric, got {scale!r}")
    val = float(scale)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"lora_alpha_scale must be finite and > 0, got {scale!r}")
    return val


def parse_lora_sweep_candidate(spec: str) -> tuple[str, str, float]:
    """Parse ``tag=/path/to/adapter[@scale]`` into ``(tag, adapter_dir, alpha_scale)``."""
    if "=" not in spec:
        raise ValueError(
            f"Invalid --candidate {spec!r}; expected 'tag=/container/adapter/path[@scale]'"
        )
    raw_tag, raw_rest = spec.split("=", 1)
    if "@" in raw_rest:
        raw_path, raw_scale = raw_rest.rsplit("@", 1)
        try:
            scale = validate_lora_alpha_scale(float(raw_scale))
        except ValueError as exc:
            raise ValueError(f"Invalid scale in --candidate {spec!r}: {exc}") from exc
    else:
        raw_path = raw_rest
        scale = 1.0
    tag = validate_safe_name(raw_tag.strip(), label="candidate tag")
    adapter_dir = validate_container_path(raw_path.strip(), label="candidate adapter_dir")
    return (tag, adapter_dir, scale)


def validate_lora_sweep_candidates(
    candidates: Sequence[tuple[str, str, float]],
) -> list[tuple[str, str, float]]:
    """Validate a non-empty list of unique ``(tag, adapter_dir, alpha_scale)`` sweep candidates."""
    if not candidates:
        raise ValueError("eval_lora_sweep requires at least one candidate")
    validated: list[tuple[str, str, float]] = []
    seen_tags: set[str] = set()
    for tag, adapter_dir, scale in candidates:
        clean_tag = validate_safe_name(tag, label="candidate tag")
        if clean_tag in seen_tags:
            raise ValueError(f"Duplicate candidate tag in eval_lora_sweep: {clean_tag!r}")
        seen_tags.add(clean_tag)
        clean_dir = validate_container_path(adapter_dir, label="candidate adapter_dir")
        clean_scale = validate_lora_alpha_scale(scale)
        validated.append((clean_tag, clean_dir, clean_scale))
    return validated


def validate_report_to(report_to: str) -> str:
    """Validate the Halo ``--report_to`` logging backend setting."""
    parts = [p.strip() for p in report_to.split(",") if p.strip()]
    if not parts:
        raise ValueError("report_to must not be empty; use 'none' to disable external logging")
    unknown = [p for p in parts if p not in VALID_REPORT_TO]
    if unknown:
        raise ValueError(
            f"Unsupported report_to value(s) {unknown}; expected subset of {sorted(VALID_REPORT_TO)}"
        )
    if "none" in parts and len(parts) > 1:
        raise ValueError(f"report_to='none' cannot be combined with other backends: {report_to!r}")
    return ",".join(parts)


def validate_extra_overrides(extra_overrides: Sequence[str]) -> list[str]:
    """Validate Halo ``--key=value`` overrides forwarded to ``halo launch sft``."""
    validated: list[str] = []
    for item in extra_overrides:
        if not item.startswith("--") or any(ch.isspace() for ch in item):
            raise ValueError(
                f"Invalid extra override {item!r}; expected '--key=value' without whitespace"
            )
        normalized_key = item.split("=", 1)[0].removeprefix("--").lower().replace("-", "_")
        if normalized_key in _FORBIDDEN_OVERRIDE_KEYS:
            raise ValueError(
                f"Override {item!r} is disallowed; manage Hub auth and private uploads via CLI flags"
            )
        validated.append(item)
    return validated


def build_git_sync_commands(
    *,
    repo_url: str = DEFAULT_REPO_URL,
    branch: str = DEFAULT_BRANCH,
    python_bin: str = "python",
) -> list[str]:
    """Build shell lines to sparsely clone ``projects/gemma_decompile`` into ``/workspace``.

    Reads ``GITHUB_TOKEN`` inside the container via Python's ``os.environ`` (never shell
    ``$GITHUB_TOKEN`` / ``${GITHUB_TOKEN}``, which ``hf jobs run`` expands client-side into
    the Job spec) and passes an ephemeral ``http.extraHeader`` via ``GIT_CONFIG_*`` env vars
    so tokens never appear in Job specs, CLI arguments, URLs, logs, or ``.git/config``.
    """
    validate_repo_url(repo_url)
    validate_branch(branch)
    if python_bin not in ("python", "python3"):
        raise ValueError(f"Unsupported python_bin {python_bin!r}; expected 'python' or 'python3'")
    url_json = json.dumps(repo_url)
    branch_json = json.dumps(branch)
    proj_json = json.dumps(LOCAL_PROJECT_DIR)
    dest_json = json.dumps(REMOTE_PROJECT_DIR)
    code = (
        "import base64, os, shutil, subprocess; "
        f"url, branch, proj, dest = {url_json}, {branch_json}, {proj_json}, {dest_json}; "
        'tmp = "/tmp/halo-repo"; '
        "shutil.rmtree(tmp, ignore_errors=True); "
        'env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}; '
        'tok = os.environ.get("GITHUB_TOKEN", ""); '
        "env.update({"
        '"GIT_CONFIG_COUNT": "1", '
        '"GIT_CONFIG_KEY_0": "http.extraHeader", '
        '"GIT_CONFIG_VALUE_0": "AUTHORIZATION: basic " + base64.b64encode(f"x-access-token:{tok}".encode()).decode()'
        "}) if tok else None; "
        'subprocess.run(["git", "clone", "--depth", "1", "--branch", branch, "--single-branch", '
        '"--filter=blob:none", "--sparse", url, tmp], check=True, env=env); '
        'subprocess.run(["git", "-C", tmp, "sparse-checkout", "set", proj], check=True, env=env); '
        "shutil.rmtree(dest, ignore_errors=True); "
        "os.makedirs(os.path.dirname(dest), exist_ok=True); "
        "shutil.copytree(os.path.join(tmp, proj), dest, symlinks=True); "
        "shutil.rmtree(tmp, ignore_errors=True)"
    )
    return [
        shlex.join([python_bin, "-c", code]),
        f"cd {shlex.quote(REMOTE_WORKSPACE)}",
    ]


def build_hub_dataset_check_command(
    *,
    hub_dataset: str = DEFAULT_HUB_TRAIN_REPO,
    hub_dataset_config: str = DEFAULT_HUB_TRAIN_CONFIG,
) -> list[str]:
    """Build a fast in-container preflight check verifying Hub dataset config readability."""
    validate_hub_repo_id(hub_dataset, label="hub_dataset")
    validate_safe_name(hub_dataset_config, label="hub_dataset_config")
    ds_json = json.dumps(hub_dataset)
    cfg_json = json.dumps(hub_dataset_config)
    label_json = json.dumps(f"Verified Hub dataset {hub_dataset}:{hub_dataset_config} splits:")
    code = (
        "from datasets import load_dataset_builder; "
        f"b = load_dataset_builder({ds_json}, {cfg_json}); "
        "splits = sorted((b.info.splits or {}).keys()); "
        'assert "train" in splits, f"Missing train split in {splits}"; '
        f"print({label_json}, splits, flush=True)"
    )
    return ["python", "-c", code]


def build_sft_launch_command(
    *,
    variant: str = "lora",
    output_dir: str,
    config_path: str | None = None,
    nproc: int = 1,
    max_steps: int | None = None,
    report_to: str = "none",
    overwrite_output_dir: bool = False,
    force_sdpa: bool = False,
    extra_overrides: Sequence[str] = (),
) -> list[str]:
    """Build the in-container ``halo launch sft`` command for Gemma-4 E4B/26B."""
    validate_variant(variant)
    clean_report_to = validate_report_to(report_to)
    overrides = validate_extra_overrides(extra_overrides)
    if nproc < 1:
        raise ValueError(f"nproc must be >= 1, got {nproc}")
    if max_steps is not None and max_steps < 1:
        raise ValueError(f"max_steps must be >= 1, got {max_steps}")

    resolved_config = (
        validate_config_path(config_path, label="config_path")
        if config_path is not None
        else SFT_CONFIGS[variant]
    )
    cmd = ["halo", "launch", "sft", resolved_config]
    if nproc > 1:
        cmd.extend(["--nproc", str(nproc)])
    cmd.extend(
        [
            "--",
            f"--output_dir={output_dir}",
            f"--report_to={clean_report_to}",
        ]
    )
    if force_sdpa:
        cmd.append("--attn_implementation=sdpa")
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
    cmd.extend(overrides)
    return cmd


def build_yaml_dataset_override_command(
    *,
    base_config_path: str,
    dest_config_path: str,
    dataset_spec: str,
) -> list[str]:
    """Build an in-container command writing a temporary YAML with an overridden ``dataset`` key.

    Halo's CLI parser refuses ``--dataset=...`` because ``dataset`` has union type
    ``str | list[str]``, so custom dataset overrides must be written into a YAML file under ``/tmp``.
    """
    base_json = json.dumps(base_config_path)
    dest_json = json.dumps(dest_config_path)
    spec_json = json.dumps(dataset_spec)
    code = (
        "from pathlib import Path; import yaml; "
        f"cfg = yaml.safe_load(Path({base_json}).read_text(encoding='utf-8')); "
        f"cfg['dataset'] = {spec_json}; "
        f"Path({dest_json}).write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8')"
    )
    return ["python", "-c", code]


def build_offline_grpo_launch_command(
    *,
    output_dir: str,
    config_path: str = OFFLINE_GRPO_CONFIG,
    model_name_or_path: str = DEFAULT_BASE_MODEL,
    nproc: int = 1,
    max_steps: int | None = None,
    report_to: str = "none",
    overwrite_output_dir: bool = False,
    force_sdpa: bool = False,
    extra_overrides: Sequence[str] = (),
) -> list[str]:
    """Build the in-container ``halo launch grpo/offline`` command for Gemma-4 E4B."""
    validate_config_path(config_path, label="config_path")
    validate_model_source(model_name_or_path, label="model_name_or_path")
    clean_report_to = validate_report_to(report_to)
    overrides = validate_extra_overrides(extra_overrides)
    if nproc < 1:
        raise ValueError(f"nproc must be >= 1, got {nproc}")
    if max_steps is not None and max_steps < 1:
        raise ValueError(f"max_steps must be >= 1, got {max_steps}")

    cmd = ["halo", "launch", "grpo/offline", config_path]
    if nproc > 1:
        cmd.extend(["--nproc", str(nproc)])
    cmd.extend(
        [
            "--",
            f"--model_name_or_path={model_name_or_path}",
            f"--output_dir={output_dir}",
            f"--report_to={clean_report_to}",
        ]
    )
    if force_sdpa:
        cmd.append("--attn_implementation=sdpa")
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
    cmd.extend(overrides)
    return cmd


def build_resolve_latest_checkpoint_code(output_dir: str) -> str:
    """Return Python ``-c`` code that prints the latest valid checkpoint dir under ``output_dir``.

    Halo's ``scripts/training/sft.py`` / ``run_trainer()`` writes checkpoints into
    ``<output_dir>/checkpoint-<step>/`` rather than directly into ``<output_dir>``.
    This resolver accepts either a direct checkpoint in ``output_dir`` or the numerically
    highest ``checkpoint-<N>`` subdirectory containing ``adapter_config.json`` or ``config.json``.
    """
    out_json = json.dumps(output_dir)
    return (
        "import re, sys; from pathlib import Path; "
        f"root = Path({out_json}); "
        'markers = ("adapter_config.json", "config.json"); '
        "direct = root if root.is_dir() and any((root / m).is_file() for m in markers) else None; "
        'cands = [(int(m.group(1)), p) for p in (root.iterdir() if root.is_dir() else ()) '
        'if p.is_dir() and (m := re.fullmatch(r"checkpoint-(\\d+)", p.name)) '
        "and any((p / k).is_file() for k in markers)]; "
        "chosen = max(cands, key=lambda item: item[0])[1] if cands else direct; "
        'sys.exit(f"No valid checkpoint found under {root}") if chosen is None else print(chosen)'
    )


def build_resolve_latest_checkpoint_line(output_dir: str, *, var_name: str = "LATEST_CKPT") -> str:
    """Return a bash assignment line setting ``var_name`` to the resolved checkpoint path."""
    code = build_resolve_latest_checkpoint_code(output_dir)
    return f"{var_name}=$({shlex.join(['python', '-c', code])})"


def build_merge_lora_command(
    *,
    adapter_dir: str,
    output_dir: str,
    dtype: str = "bfloat16",
    streaming: bool = True,
    lora_alpha_scale: float = 1.0,
) -> list[str]:
    """Build the in-container ``merge_sft_lora.py`` command for Stage-1/Stage-2 LoRA merging.

    Defaults to ``--streaming`` so Halo folds LoRA weights shard-by-shard using only a zero-RAM
    meta shell (avoiding full-model RAM spikes and sub-model attention quirks).
    """
    if dtype not in VALID_MERGE_DTYPES:
        raise ValueError(f"Unsupported merge dtype {dtype!r}; expected one of {VALID_MERGE_DTYPES}")
    scale = validate_lora_alpha_scale(lora_alpha_scale)
    cmd = [
        "python",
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
    if scale != 1.0:
        cmd.extend(["--lora-alpha-scale", f"{scale:g}"])
    return cmd


def build_private_hub_push_command(
    *,
    folder_path: str,
    hub_model_id: str,
    commit_message: str,
) -> list[str]:
    """Build an in-container command that uploads a checkpoint to a private Hub model repo."""
    validate_hub_repo_id(hub_model_id, label="hub_model_id")
    repo_json = json.dumps(hub_model_id)
    msg_json = json.dumps(commit_message)
    ignore_json = json.dumps(list(HUB_UPLOAD_IGNORE_PATTERNS))
    code = (
        "import sys; from huggingface_hub import HfApi; "
        "folder = sys.argv[1]; "
        "api = HfApi(); "
        f'api.create_repo(repo_id={repo_json}, repo_type="model", private=True, exist_ok=True); '
        f'api.upload_folder(folder_path=folder, repo_id={repo_json}, '
        f'repo_type="model", commit_message={msg_json}, ignore_patterns={ignore_json})'
    )
    return ["python", "-c", code, folder_path]


def build_copy_clean_dir_command(*, src_dir: str, dest_dir: str) -> list[str]:
    """Build an in-container command copying non-temp files from local POSIX dir to FUSE bucket.

    Uses ``shutil.copyfile`` rather than ``os.replace`` / ``shutil.copy2`` so FUSE-mounted HF
    Storage Buckets never fail with ``PermissionError`` on rename or metadata/xattr calls, and
    skips temporary files matching ``HUB_UPLOAD_IGNORE_PATTERNS``.
    """
    validate_container_path(src_dir, label="src_dir")
    validate_container_path(dest_dir, label="dest_dir")
    src_json = json.dumps(src_dir)
    dest_json = json.dumps(dest_dir)
    ignore_json = json.dumps(list(HUB_UPLOAD_IGNORE_PATTERNS))
    code = "\n".join(
        [
            "import fnmatch, shutil",
            "from pathlib import Path",
            f"src = Path({src_json})",
            f"dst = Path({dest_json})",
            f"pats = {ignore_json}",
            'assert src.is_dir(), f"Source dir missing: {src}"',
            "dst.mkdir(parents=True, exist_ok=True)",
            "copied = 0",
            'for p in sorted(src.rglob("*")):',
            "    rel = p.relative_to(src).as_posix()",
            '    parts = rel.split("/")',
            "    if any(fnmatch.fnmatch(rel, pat) or any(fnmatch.fnmatch(part, pat) for part in parts) for pat in pats):",
            "        continue",
            "    target = dst / rel",
            "    if p.is_dir():",
            "        target.mkdir(parents=True, exist_ok=True)",
            "        continue",
            "    if p.is_file():",
            "        target.parent.mkdir(parents=True, exist_ok=True)",
            "        shutil.copyfile(p, target)",
            "        copied += 1",
            'print(f"Copied {copied} clean files from {src} -> {dst}", flush=True)',
        ]
    )
    return ["python", "-c", code]


def build_local_merge_and_export_lines(
    *,
    merged_name: str,
    dtype: str = "bfloat16",
    streaming: bool = True,
    lora_alpha_scale: float = 1.0,
    push_to_hub: bool = False,
    hub_model_id: str | None = None,
    commit_message: str = "Upload merged Gemma-4 E4B checkpoint from HF Jobs",
    save_to_bucket: bool = False,
) -> list[str]:
    """Merge a LoRA checkpoint into local POSIX ``/tmp/<merged_name>``, then export and clean up.

    Halo's ``merge_peft_adapters.py --streaming`` renames shard files via ``os.replace``, which
    fails with ``PermissionError`` (errno 13) on FUSE-mounted HF Storage Buckets. Staging the
    merge under local POSIX ``/tmp`` avoids FUSE renames and stray ``.tmp*`` files, uploads
    directly from ``/tmp`` when ``push_to_hub`` is enabled, or copies clean non-temp files into
    ``/outputs/checkpoints/<merged_name>`` without FUSE rename.
    """
    validate_safe_name(merged_name, label="merged_name")
    local_merged_dir = f"/tmp/{merged_name}"
    bucket_merged_dir = f"{BUCKET_MOUNT}/checkpoints/{merged_name}"
    merge_cmd = build_merge_lora_command(
        adapter_dir="__LATEST_CKPT__",
        output_dir=local_merged_dir,
        dtype=dtype,
        streaming=streaming,
        lora_alpha_scale=lora_alpha_scale,
    )
    merge_line = shlex.join(merge_cmd).replace("__LATEST_CKPT__", '"${LATEST_CKPT}"')
    lines: list[str] = [
        f"rm -rf {shlex.quote(local_merged_dir)}",
        merge_line,
    ]
    if push_to_hub and hub_model_id:
        push_cmd = build_private_hub_push_command(
            folder_path=local_merged_dir,
            hub_model_id=hub_model_id,
            commit_message=commit_message,
        )
        lines.append(shlex.join(push_cmd))
    if not push_to_hub or save_to_bucket:
        lines.append(
            shlex.join(
                build_copy_clean_dir_command(
                    src_dir=local_merged_dir,
                    dest_dir=bucket_merged_dir,
                )
            )
        )
    lines.append(f"rm -rf {shlex.quote(local_merged_dir)}")
    return lines


def build_vllm_bootstrap_commands() -> list[str]:
    """Install tools absent from ``halo:vllm-0.32.0-1.3.0`` (``clang``, ``git``, ``datasets``)."""
    return [
        "export DEBIAN_FRONTEND=noninteractive",
        "apt-get update && apt-get install -y --no-install-recommends clang libc6-dev git",
        'python3 -m pip install --no-cache-dir "datasets>=3.0"',
    ]


def build_vllm_trap_lines() -> list[str]:
    """Build POSIX bash cleanup helper and ``EXIT`` trap for stopping a background vLLM server."""
    return [
        'VLLM_PID=""',
        "stop_vllm() {",
        '  if [ -n "${VLLM_PID}" ]; then',
        '    kill "${VLLM_PID}" 2>/dev/null || true',
        "    for _ in $(seq 1 30); do",
        '      if ! kill -0 "${VLLM_PID}" 2>/dev/null; then',
        "        break",
        "      fi",
        "      sleep 1",
        "    done",
        '    if kill -0 "${VLLM_PID}" 2>/dev/null; then',
        '      kill -9 "${VLLM_PID}" 2>/dev/null || true',
        "    fi",
        '    wait "${VLLM_PID}" 2>/dev/null || true',
        '    VLLM_PID=""',
        "    sleep 5",
        "  fi",
        "}",
        "trap stop_vllm EXIT",
    ]


def build_vllm_serve_command(
    *,
    model: str,
    served_model_name: str,
    port: int = DEFAULT_VLLM_PORT,
    max_model_len: int = DEFAULT_VLLM_MAX_MODEL_LEN,
    gpu_memory_utilization: float = DEFAULT_VLLM_GPU_MEM_UTIL,
    chat_template: str = THINKING_TOGGLE_TEMPLATE,
    dtype: str = "bfloat16",
    tensor_parallel_size: int = 1,
    enable_lora: bool = False,
    max_lora_rank: int | None = None,
    max_loras: int | None = None,
    max_cpu_loras: int | None = None,
    lora_modules: Sequence[tuple[str, str]] = (),
) -> list[str]:
    """Build a ``vllm serve`` command configured for Thinking-OFF Gemma-4 serving."""
    validate_model_source(model, label="model")
    validate_safe_name(served_model_name, label="served_model_name")
    validate_container_path(chat_template, label="chat_template")
    if port < 1 or port > 65535:
        raise ValueError(f"port must be in 1..65535, got {port}")
    if max_model_len < 1024:
        raise ValueError(f"max_model_len must be >= 1024, got {max_model_len}")
    if not (0.1 <= gpu_memory_utilization <= 0.98):
        raise ValueError(
            f"gpu_memory_utilization must be in [0.1, 0.98], got {gpu_memory_utilization}"
        )
    if dtype not in VALID_MERGE_DTYPES:
        raise ValueError(f"Unsupported dtype {dtype!r}; expected one of {VALID_MERGE_DTYPES}")
    if tensor_parallel_size < 1:
        raise ValueError(f"tensor_parallel_size must be >= 1, got {tensor_parallel_size}")
    if enable_lora:
        if max_lora_rank is None or max_lora_rank < 1:
            raise ValueError(f"max_lora_rank must be >= 1 when enable_lora=True, got {max_lora_rank}")
        if max_loras is not None and max_loras < 1:
            raise ValueError(f"max_loras must be >= 1, got {max_loras}")
        if max_cpu_loras is not None and max_cpu_loras < 1:
            raise ValueError(f"max_cpu_loras must be >= 1, got {max_cpu_loras}")

    cmd = [
        "vllm",
        "serve",
        model,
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
    if tensor_parallel_size > 1:
        cmd.extend(["--tensor-parallel-size", str(tensor_parallel_size)])
    if enable_lora:
        assert max_lora_rank is not None
        cmd.extend(["--enable-lora", "--max-lora-rank", str(max_lora_rank)])
        if max_loras is not None:
            cmd.extend(["--max-loras", str(max_loras)])
        if max_cpu_loras is not None:
            cmd.extend(["--max-cpu-loras", str(max_cpu_loras)])
        if lora_modules:
            cmd.append("--lora-modules")
            for mod_name, mod_path in lora_modules:
                validate_safe_name(mod_name, label="lora module name")
                validate_container_path(mod_path, label="lora module path")
                cmd.append(f"{mod_name}={mod_path}")
    return cmd


def build_vllm_lora_probe_and_wait_lines(
    *,
    serve_cmd: Sequence[str],
    log_path: str,
    candidate_tags: Sequence[str],
    port: int = DEFAULT_VLLM_PORT,
    timeout_s: int = 600,
    poll_interval_s: int = 3,
    python_bin: str = "python3",
) -> list[str]:
    """Launch multi-LoRA ``vllm serve``, wait for readiness, and smoke-check each LoRA adapter.

    Sets ``LORA_SERVE_OK=1`` only if vLLM starts cleanly AND every LoRA adapter answers a
    1-request ``/v1/chat/completions`` probe (``max_tokens=8``) with HTTP 200 and non-empty text.
    Otherwise stops vLLM, prints the diagnostic log tail, and leaves ``LORA_SERVE_OK=0`` so the
    caller can fall back cleanly to local BF16 folding without triggering ``set -e`` exit.
    """
    if timeout_s < 1:
        raise ValueError(f"timeout_s must be >= 1, got {timeout_s}")
    if poll_interval_s < 1:
        raise ValueError(f"poll_interval_s must be >= 1, got {poll_interval_s}")
    max_iters = max(1, (timeout_s + poll_interval_s - 1) // poll_interval_s)
    models_url = f"http://127.0.0.1:{port}/v1/models"
    chat_url = f"http://127.0.0.1:{port}/v1/chat/completions"
    ready_code = (
        f"import urllib.request; "
        f"r = urllib.request.urlopen({json.dumps(models_url)}, timeout=3); "
        f"assert r.status == 200"
    )
    smoke_code = "\n".join(
        [
            "import json, sys, urllib.error, urllib.request",
            f"url = {json.dumps(chat_url)}",
            f"tags = {json.dumps(list(candidate_tags))}",
            "for tag in tags:",
            '    body = json.dumps({"model": tag, "messages": [{"role": "user", "content": "Say OK"}], "max_tokens": 8, "temperature": 0.0}).encode("utf-8")',
            '    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"})',
            "    try:",
            "        with urllib.request.urlopen(req, timeout=120) as resp:",
            "            payload = json.loads(resp.read().decode('utf-8'))",
            "            text = payload['choices'][0]['message'].get('content') or ''",
            "            assert resp.status == 200 and len(text.strip()) > 0, f'Empty LoRA reply for {tag}: {payload}'",
            "            print(f'LoRA smoke OK for {tag}: {text.strip()[:40]!r}', flush=True)",
            "    except urllib.error.HTTPError as exc:",
            "        detail = exc.read().decode('utf-8', errors='replace')[:500]",
            "        print(f'LoRA smoke HTTP {exc.code} for {tag}: {detail}', file=sys.stderr, flush=True)",
            "        sys.exit(1)",
            "    except Exception as exc:",
            "        print(f'LoRA smoke failed for {tag}: {exc}', file=sys.stderr, flush=True)",
            "        sys.exit(1)",
        ]
    )
    ready_cmd = shlex.join([python_bin, "-c", ready_code])
    smoke_cmd = shlex.join([python_bin, "-c", smoke_code])
    quoted_log = shlex.quote(log_path)
    return [
        f"{shlex.join(serve_cmd)} > {quoted_log} 2>&1 &",
        "VLLM_PID=$!",
        "VLLM_READY=0",
        "LORA_SERVE_OK=0",
        f"for _ in $(seq 1 {max_iters}); do",
        '  if ! kill -0 "${VLLM_PID}" 2>/dev/null; then',
        f'    echo "vLLM --enable-lora exited prematurely (log: {log_path}); will fall back to local fold" >&2',
        f"    tail -n 120 {quoted_log} >&2 || true",
        '    VLLM_PID=""',
        "    break",
        "  fi",
        f"  if {ready_cmd} 2>/dev/null; then",
        "    VLLM_READY=1",
        "    break",
        "  fi",
        f"  sleep {poll_interval_s}",
        "done",
        'if [ "${VLLM_READY}" = "1" ]; then',
        f"  if {smoke_cmd}; then",
        "    LORA_SERVE_OK=1",
        "  else",
        f'    echo "vLLM --enable-lora smoke probe failed (log: {log_path}); will fall back to local fold" >&2',
        f"    tail -n 120 {quoted_log} >&2 || true",
        "    stop_vllm",
        "  fi",
        "else",
        '  if [ -n "${VLLM_PID}" ]; then',
        f'    echo "vLLM --enable-lora timed out after {timeout_s}s (log: {log_path}); will fall back to local fold" >&2',
        f"    tail -n 120 {quoted_log} >&2 || true",
        "    stop_vllm",
        "  fi",
        "fi",
    ]


def build_lora_sweep_summary_command(
    *,
    run_dir: str,
    candidates: Sequence[tuple[str, str, float]],
    mode_file: str = "/tmp/lora_sweep_mode.txt",
    staged_root: str = "/tmp/lora_sweep",
    suites: Sequence[str] = ("standard", "hard"),
    python_bin: str = "python3",
) -> list[str]:
    """Build an in-container command printing a delimited JSON summary for ``eval_lora_sweep``."""
    run_dir_json = json.dumps(run_dir)
    cands_json = json.dumps(
        [{"tag": tag, "adapter_dir": adir, "alpha_scale": scale} for tag, adir, scale in candidates]
    )
    mode_file_json = json.dumps(mode_file)
    staged_root_json = json.dumps(staged_root)
    suites_json = json.dumps(list(suites))
    code = "\n".join(
        [
            "import json",
            "from pathlib import Path",
            f"run_dir = Path({run_dir_json})",
            f"candidates = {cands_json}",
            f"mode_path = Path({mode_file_json})",
            f"staged_root = Path({staged_root_json})",
            f"suites = {suites_json}",
            'serving_mode = mode_path.read_text(encoding="utf-8").strip() if mode_path.is_file() else "unknown"',
            'summary = {"run_dir": str(run_dir), "serving_mode": serving_mode, "candidates": {}}',
            "for cand in candidates:",
            '    tag = cand["tag"]',
            '    meta_path = staged_root / tag / "lora_scale_meta.json"',
            '    scale_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}',
            '    entry = {"adapter_dir": cand["adapter_dir"], "alpha_scale": cand["alpha_scale"], "scale_meta": scale_meta, "suites": {}}',
            "    for suite in suites:",
            '        p = run_dir / tag / f"{suite}_report.json"',
            "        if not p.is_file():",
            "            continue",
            '        rep = json.loads(p.read_text(encoding="utf-8"))',
            '        entry["suites"][suite] = {',
            '            "overall": rep.get("overall", {}),',
            '            "by_opt_level": rep.get("by_opt_level", {}),',
            '            "by_category": rep.get("by_category", {}),',
            '            "status_counts": rep.get("status_counts", {}),',
            '            "finish_reason_counts": rep.get("finish_reason_counts", {}),',
            '            "api_errors": rep.get("api_errors", 0),',
            "        }",
            '    summary["candidates"][tag] = entry',
            "rendered = json.dumps(summary, indent=2, sort_keys=True)",
            '(run_dir / "summary.json").write_text(rendered + "\\n", encoding="utf-8")',
            'print("=== LORA_SWEEP_SUMMARY_START ===", flush=True)',
            "print(rendered, flush=True)",
            'print("=== LORA_SWEEP_SUMMARY_END ===", flush=True)',
        ]
    )
    return [python_bin, "-c", code]


def build_vllm_start_and_wait_lines(
    *,
    serve_cmd: Sequence[str],
    log_path: str,
    port: int = DEFAULT_VLLM_PORT,
    timeout_s: int = 600,
    poll_interval_s: int = 3,
    python_bin: str = "python3",
) -> list[str]:
    """Launch ``vllm serve`` in the background and poll ``/v1/models`` until healthy or fail fast."""
    if timeout_s < 1:
        raise ValueError(f"timeout_s must be >= 1, got {timeout_s}")
    if poll_interval_s < 1:
        raise ValueError(f"poll_interval_s must be >= 1, got {poll_interval_s}")
    max_iters = max(1, (timeout_s + poll_interval_s - 1) // poll_interval_s)
    models_url = f"http://127.0.0.1:{port}/v1/models"
    probe_code = (
        f"import urllib.request; "
        f"r = urllib.request.urlopen({json.dumps(models_url)}, timeout=3); "
        f"assert r.status == 200"
    )
    probe_cmd = shlex.join([python_bin, "-c", probe_code])
    quoted_log = shlex.quote(log_path)
    return [
        f"{shlex.join(serve_cmd)} > {quoted_log} 2>&1 &",
        "VLLM_PID=$!",
        "VLLM_READY=0",
        f"for _ in $(seq 1 {max_iters}); do",
        '  if ! kill -0 "${VLLM_PID}" 2>/dev/null; then',
        f'    echo "vLLM exited prematurely (log: {log_path})" >&2',
        f"    tail -n 120 {quoted_log} >&2 || true",
        "    exit 1",
        "  fi",
        f"  if {probe_cmd} 2>/dev/null; then",
        "    VLLM_READY=1",
        "    break",
        "  fi",
        f"  sleep {poll_interval_s}",
        "done",
        'if [ "${VLLM_READY}" != "1" ]; then',
        f'  echo "vLLM did not become ready within {timeout_s}s (log: {log_path})" >&2',
        f"  tail -n 120 {quoted_log} >&2 || true",
        "  exit 1",
        "fi",
    ]


def build_eval_baseline_command(
    *,
    dataset: str,
    model_name: str,
    output_json: str,
    output_md: str,
    output_predictions: str,
    base_url: str = f"http://127.0.0.1:{DEFAULT_VLLM_PORT}/v1",
    temperature: float = 0.0,
    max_tokens: int = DEFAULT_VLLM_MAX_TOKENS,
    concurrency: int = DEFAULT_VLLM_CONCURRENCY,
    timeout_s: float = 300.0,
    limit: int | None = None,
    resume: bool = True,
    python_bin: str = "python3",
) -> list[str]:
    """Build the in-container ``scripts.eval_baseline.evaluate`` module command."""
    if temperature < 0.0:
        raise ValueError(f"temperature must be >= 0.0, got {temperature}")
    if max_tokens < 1:
        raise ValueError(f"max_tokens must be >= 1, got {max_tokens}")
    if concurrency < 1:
        raise ValueError(f"concurrency must be >= 1, got {concurrency}")
    if limit is not None and limit < 1:
        raise ValueError(f"limit must be >= 1, got {limit}")

    cmd = [
        python_bin,
        "-m",
        "scripts.eval_baseline.evaluate",
        "--dataset",
        dataset,
        "--mode",
        "openai_api",
        "--base-url",
        base_url,
        "--model",
        model_name,
        "--temperature",
        str(temperature),
        "--max-tokens",
        str(max_tokens),
        "--concurrency",
        str(concurrency),
        "--timeout",
        str(timeout_s),
        "--output-json",
        output_json,
        "--output-md",
        output_md,
        "--output-predictions",
        output_predictions,
    ]
    if resume:
        cmd.append("--resume")
    if limit is not None:
        cmd.extend(["--limit", str(limit)])
    return cmd


def build_eval_summary_command(
    *,
    run_dir: str,
    model_tags: Sequence[str],
    suites: Sequence[str] = ("standard", "hard"),
    python_bin: str = "python3",
) -> list[str]:
    """Build an in-container command printing a delimited JSON summary + SFT-vs-Base deltas."""
    run_dir_json = json.dumps(run_dir)
    tags_json = json.dumps(list(model_tags))
    suites_json = json.dumps(list(suites))
    code = "\n".join(
        [
            "import json",
            "from pathlib import Path",
            f"run_dir = Path({run_dir_json})",
            f"tags = {tags_json}",
            f"suites = {suites_json}",
            "metric_keys = (",
            '    "compile_rate",',
            '    "zero_warning_rate",',
            '    "ghidra_clean_rate",',
            '    "compiled_and_clean_rate",',
            '    "pass_rate",',
            '    "mean_reward",',
            '    "truncation_rate",',
            '    "format_error_rate",',
            ")",
            'summary = {"run_dir": str(run_dir), "models": {}, "deltas": {}}',
            "for tag in tags:",
            '    summary["models"][tag] = {}',
            "    for suite in suites:",
            '        p = run_dir / tag / f"{suite}_report.json"',
            "        if not p.is_file():",
            "            continue",
            '        rep = json.loads(p.read_text(encoding="utf-8"))',
            '        summary["models"][tag][suite] = {',
            '            "overall": rep.get("overall", {}),',
            '            "by_opt_level": rep.get("by_opt_level", {}),',
            '            "status_counts": rep.get("status_counts", {}),',
            '            "finish_reason_counts": rep.get("finish_reason_counts", {}),',
            '            "api_errors": rep.get("api_errors", 0),',
            "        }",
            'if "sft" in summary["models"] and "base" in summary["models"]:',
            "    deltas = {}",
            "    for suite in suites:",
            '        sft_s = summary["models"]["sft"].get(suite)',
            '        base_s = summary["models"]["base"].get(suite)',
            "        if not (sft_s and base_s):",
            "            continue",
            "        ov_delta = {}",
            "        for k in metric_keys:",
            '            sv = sft_s["overall"].get(k)',
            '            bv = base_s["overall"].get(k)',
            "            if isinstance(sv, (int, float)) and isinstance(bv, (int, float)):",
            "                ov_delta[k] = round(sv - bv, 6)",
            "        opt_delta = {}",
            '        for opt in sorted(set(sft_s["by_opt_level"]) & set(base_s["by_opt_level"])):',
            "            opt_delta[opt] = {}",
            "            for k in metric_keys:",
            '                sv = sft_s["by_opt_level"][opt].get(k)',
            '                bv = base_s["by_opt_level"][opt].get(k)',
            "                if isinstance(sv, (int, float)) and isinstance(bv, (int, float)):",
            "                    opt_delta[opt][k] = round(sv - bv, 6)",
            '        deltas[suite] = {"overall": ov_delta, "by_opt_level": opt_delta}',
            '    summary["deltas"]["sft_minus_base"] = deltas',
            "rendered = json.dumps(summary, indent=2, sort_keys=True)",
            '(run_dir / "summary.json").write_text(rendered + "\\n", encoding="utf-8")',
            'print("=== HOLDOUT_EVAL_SUMMARY_START ===", flush=True)',
            "print(rendered, flush=True)",
            'print("=== HOLDOUT_EVAL_SUMMARY_END ===", flush=True)',
        ]
    )
    return [python_bin, "-c", code]


def build_materialize_tasks_command(
    *,
    hub_dataset: str = DEFAULT_HUB_TRAIN_REPO,
    hub_dataset_config: str = DEFAULT_ROLLOUT_TASKS_CONFIG,
    dest_path: str = "/tmp/decompile_tasks_env_grpo.jsonl",
    python_bin: str = "python3",
) -> list[str]:
    """Build an in-container command materializing all splits of a Hub task config to JSONL."""
    validate_hub_repo_id(hub_dataset, label="hub_dataset")
    validate_safe_name(hub_dataset_config, label="hub_dataset_config")
    ds_json = json.dumps(hub_dataset)
    cfg_json = json.dumps(hub_dataset_config)
    dest_json = json.dumps(dest_path)
    code = "\n".join(
        [
            "import json",
            "from pathlib import Path",
            "from datasets import load_dataset",
            f"ds_dict = load_dataset({ds_json}, {cfg_json})",
            f"dest = Path({dest_json})",
            "dest.parent.mkdir(parents=True, exist_ok=True)",
            "count = 0",
            "splits = sorted(ds_dict.keys())",
            'with dest.open("w", encoding="utf-8") as fh:',
            "    for split_name in splits:",
            "        for row in ds_dict[split_name]:",
            '            fh.write(json.dumps(dict(row)) + "\\n")',
            "            count += 1",
            'assert count > 0, f"Materialized 0 tasks from {splits}"',
            'print(f"Materialized {count} tasks from splits {splits} -> {dest}", flush=True)',
        ]
    )
    return [python_bin, "-c", code]


def build_vllm_thinking_probe_command(
    *,
    model_name: str,
    port: int = DEFAULT_VLLM_PORT,
    python_bin: str = "python3",
) -> list[str]:
    """Fail-fast startup probe asserting Thinking-ON vLLM emits intact thought delimiters."""
    url_json = json.dumps(f"http://127.0.0.1:{port}/v1/chat/completions")
    model_json = json.dumps(model_name)
    code = "\n".join(
        [
            "import json, urllib.request",
            "payload = {",
            f"    'model': {model_json},",
            "    'messages': [",
            "        {'role': 'system', 'content': 'You are a C compiler expert.'},",
            "        {'role': 'user', 'content': 'What is 17 * 23?'},",
            "    ],",
            "    'temperature': 0.0,",
            "    'max_tokens': 512,",
            "    'skip_special_tokens': False,",
            "    'chat_template_kwargs': {'enable_thinking': True},",
            "}",
            f"req = urllib.request.Request({url_json}, data=json.dumps(payload).encode('utf-8'), headers={{'Content-Type': 'application/json'}}, method='POST')",
            "with urllib.request.urlopen(req, timeout=120) as resp:",
            "    data = json.loads(resp.read().decode('utf-8'))",
            "content = data['choices'][0]['message'].get('content') or ''",
            "assert '<|channel>thought' in content, f'Missing <|channel>thought in probe: {content[:200]!r}'",
            "assert '<channel|>' in content, f'Missing <channel|> in probe: {content[:200]!r}'",
            "assert '<turn|>' not in content, f'Unexpected trailing <turn|> in probe: {content[-120:]!r}'",
            "print('Thinking-ON vLLM probe PASSED (intact <|channel>thought ... <channel|>, no trailing <turn|>)', flush=True)",
        ]
    )
    return [python_bin, "-c", code]


def build_student_rollouts_command(
    *,
    tasks_path: str,
    output_path: str,
    model_name: str,
    base_url: str = f"http://127.0.0.1:{DEFAULT_VLLM_PORT}/v1",
    n_samples: int = 6,
    temperature: float = 1.0,
    top_p: float = DEFAULT_ROLLOUT_TOP_P,
    top_k: int = DEFAULT_ROLLOUT_TOP_K,
    max_tokens: int = DEFAULT_VLLM_MAX_TOKENS,
    concurrency: int = DEFAULT_ROLLOUT_CONCURRENCY,
    run_timeout: float = DEFAULT_ROLLOUT_RUN_TIMEOUT,
    limit: int | None = None,
    resume: bool = True,
    batch_n: bool = False,
    skip_special_tokens: bool | None = None,
    enable_thinking: bool | None = None,
    python_bin: str = "python3",
) -> list[str]:
    """Build the in-container ``scripts.train_prep.generate_rollouts --mode student`` command."""
    if n_samples < 1:
        raise ValueError(f"n_samples must be >= 1, got {n_samples}")
    if temperature < 0.0:
        raise ValueError(f"temperature must be >= 0.0, got {temperature}")
    if not (0.0 < top_p <= 1.0):
        raise ValueError(f"top_p must be in (0.0, 1.0], got {top_p}")
    if top_k < 0:
        raise ValueError(f"top_k must be >= 0, got {top_k}")
    if max_tokens < 1:
        raise ValueError(f"max_tokens must be >= 1, got {max_tokens}")
    if concurrency < 1:
        raise ValueError(f"concurrency must be >= 1, got {concurrency}")
    if run_timeout <= 0.0:
        raise ValueError(f"run_timeout must be > 0.0, got {run_timeout}")
    if limit is not None and limit < 1:
        raise ValueError(f"limit must be >= 1, got {limit}")

    cmd = [
        python_bin,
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
    if batch_n:
        cmd.append("--student-batch-n")
    if skip_special_tokens is True:
        cmd.append("--student-skip-special-tokens")
    elif skip_special_tokens is False:
        cmd.append("--no-student-skip-special-tokens")
    if enable_thinking is True:
        cmd.append("--student-enable-thinking")
    elif enable_thinking is False:
        cmd.append("--no-student-enable-thinking")
    if limit is not None:
        cmd.extend(["--limit", str(limit)])
    return cmd


def build_rollout_summary_command(
    *,
    rollout_dir: str,
    rollouts_path: str,
    python_bin: str = "python3",
) -> list[str]:
    """Build an in-container command writing ``summary.json`` and printing rollout + variance stats."""
    rollout_dir_json = json.dumps(rollout_dir)
    rollouts_path_json = json.dumps(rollouts_path)
    code = "\n".join(
        [
            "import json",
            "from collections import Counter, defaultdict",
            "from pathlib import Path",
            f"rollout_dir = Path({rollout_dir_json})",
            f"rollouts_path = Path({rollouts_path_json})",
            "records = []",
            "if rollouts_path.is_file():",
            '    for line in rollouts_path.read_text(encoding="utf-8").splitlines():',
            "        s = line.strip()",
            "        if s:",
            "            records.append(json.loads(s))",
            "def _norm_fr(rec):",
            '    raw = rec.get("finish_reason")',
            "    if isinstance(raw, str) and raw.strip():",
            "        return raw.strip()",
            "    return None",
            "def _is_pass(rec):",
            '    if rec.get("api_error"):',
            "        return False",
            '    if _norm_fr(rec) == "length":',
            "        return False",
            '    tot = int(rec.get("total_cases") or 0)',
            '    passed = int(rec.get("passed_cases") or 0)',
            '    return rec.get("status") == "ok" and tot > 0 and passed == tot',
            "def _summarize_slice(rows):",
            "    n = len(rows)",
            "    groups = defaultdict(list)",
            "    for r in rows:",
            '        groups[(str(r.get("func_id", "")), str(r.get("opt_level", "")))].append(r)',
            "    t = len(groups)",
            "    if n == 0:",
            "        return {",
            '            "total_rollouts": 0,',
            '            "total_tasks": 0,',
            '            "compile_rate": 0.0,',
            '            "pass_at_1": 0.0,',
            '            "pass_at_k": 0.0,',
            '            "perfect_clean_rate": 0.0,',
            '            "mean_reward": 0.0,',
            '            "truncation_rate": 0.0,',
            '            "format_error_rate": 0.0,',
            '            "api_errors": 0,',
            "        }",
            '    compiled = sum(1 for r in rows if bool(r.get("compiled")))',
            "    passed = sum(1 for r in rows if _is_pass(r))",
            "    pass_tasks = sum(1 for grp in groups.values() if any(_is_pass(r) for r in grp))",
            '    perfect = sum(1 for r in rows if bool(r.get("perfect_clean")))',
            '    mean_rew = sum(float(r.get("reward") or 0.0) for r in rows) / n',
            '    trunc = sum(1 for r in rows if _norm_fr(r) == "length")',
            '    fmt_err = sum(1 for r in rows if r.get("status") == "format_error")',
            '    api_err = sum(1 for r in rows if bool(r.get("api_error")))',
            "    return {",
            '        "total_rollouts": n,',
            '        "total_tasks": t,',
            '        "compile_rate": round(compiled / n, 6),',
            '        "pass_at_1": round(passed / n, 6),',
            '        "pass_at_k": round(pass_tasks / t, 6) if t else 0.0,',
            '        "perfect_clean_rate": round(perfect / n, 6),',
            '        "mean_reward": round(mean_rew, 6),',
            '        "truncation_rate": round(trunc / n, 6),',
            '        "format_error_rate": round(fmt_err / n, 6),',
            '        "api_errors": api_err,',
            "    }",
            "def _group_variance(rows):",
            "    groups = defaultdict(list)",
            "    for r in rows:",
            '        groups[(str(r.get("func_id", "")), str(r.get("opt_level", "")))].append(r)',
            "    total_tasks = len(groups)",
            "    nonzero = 0",
            "    perfect_mixed = 0",
            "    partial_mixed = 0",
            "    all_pass = 0",
            "    all_fail_zero = 0",
            "    for grp in groups.values():",
            '        rews = [float(r.get("reward") or 0.0) for r in grp]',
            "        lo = min(rews)",
            "        hi = max(rews)",
            "        spread = hi - lo",
            "        if len(rews) >= 2 and spread > 1e-6:",
            "            nonzero += 1",
            "            if hi >= 1.0 - 1e-6:",
            "                perfect_mixed += 1",
            "            else:",
            "                partial_mixed += 1",
            "        elif all(_is_pass(r) for r in grp) or lo >= 1.0 - 1e-6:",
            "            all_pass += 1",
            "        else:",
            "            all_fail_zero += 1",
            "    return {",
            '        "total_tasks": total_tasks,',
            '        "nonzero_variance_tasks": nonzero,',
            '        "nonzero_variance_rate": round(nonzero / total_tasks, 6) if total_tasks else 0.0,',
            '        "perfect_and_mixed_tasks": perfect_mixed,',
            '        "partial_only_mixed_tasks": partial_mixed,',
            '        "all_pass_tasks": all_pass,',
            '        "all_fail_zero_var_tasks": all_fail_zero,',
            "    }",
            "by_opt_rows = defaultdict(list)",
            "status_counts = Counter()",
            "finish_reason_counts = Counter()",
            "for r in records:",
            '    opt = str(r.get("opt_level") or "unknown")',
            "    by_opt_rows[opt].append(r)",
            '    status_counts[str(r.get("status") or "unknown")] += 1',
            "    fr = _norm_fr(r)",
            '    finish_reason_counts[fr if fr is not None else "unknown"] += 1',
            "summary = {",
            '    "rollout_dir": str(rollout_dir),',
            '    "rollouts_path": str(rollouts_path),',
            '    "overall": _summarize_slice(records),',
            '    "by_opt_level": {opt: _summarize_slice(by_opt_rows[opt]) for opt in sorted(by_opt_rows)},',
            '    "status_counts": dict(sorted(status_counts.items())),',
            '    "finish_reason_counts": dict(sorted(finish_reason_counts.items())),',
            '    "group_variance": _group_variance(records),',
            "}",
            "rollout_dir.mkdir(parents=True, exist_ok=True)",
            "rendered = json.dumps(summary, indent=2, sort_keys=True)",
            '(rollout_dir / "summary.json").write_text(rendered + "\\n", encoding="utf-8")',
            'print("=== ROLLOUT_SUMMARY_START ===", flush=True)',
            "print(rendered, flush=True)",
            'print("=== ROLLOUT_SUMMARY_END ===", flush=True)',
        ]
    )
    return [python_bin, "-c", code]


def _build_vllm_container_script(
    *,
    mode: str,
    nproc: int,
    repo_url: str,
    branch: str,
    sft_model: str,
    served_sft_name: str,
    base_model: str,
    include_base: bool,
    eval_dataset: str,
    model: str,
    served_model_name: str,
    chat_template: str,
    hf_home: str,
    run_id: str | None,
    hub_dataset: str,
    hub_dataset_config: str | None,
    n_samples: int,
    max_model_len: int,
    max_tokens: int,
    temperature: float | None,
    top_p: float,
    top_k: int,
    run_timeout: float,
    concurrency: int,
    gpu_memory_utilization: float,
    limit: int | None,
    lora_candidates: Sequence[tuple[str, str, float]] | None = None,
    max_lora_rank: int = DEFAULT_LORA_SWEEP_MAX_RANK,
    batch_n: bool = False,
    skip_special_tokens: bool | None = None,
    thinking_on: bool = False,
) -> str:
    """Build the POSIX bash script for vLLM-backed eval and rollout jobs."""
    if max_tokens >= max_model_len:
        raise ValueError(
            f"max_tokens ({max_tokens}) must be smaller than max_model_len ({max_model_len})"
        )
    resolved_chat_template = validate_container_path(chat_template, label="chat_template")
    resolved_hf_home = validate_container_path(hf_home, label="hf_home")

    if mode == "eval_holdout":
        resolved_run_id = validate_safe_name(run_id or DEFAULT_EVAL_RUN_ID, label="run_id")
        validate_model_source(sft_model, label="sft_model")
        validate_safe_name(served_sft_name, label="served_sft_name")
        if include_base:
            validate_model_source(base_model, label="base_model")
        validate_hub_repo_id(eval_dataset, label="eval_dataset")
        resolved_temp = 0.0 if temperature is None else temperature

        run_dir = f"{BUCKET_MOUNT}/eval_holdout/{resolved_run_id}"
        models: list[tuple[str, str, str]] = [
            ("sft", sft_model, served_sft_name),
        ]
        if include_base:
            models.append(("base", base_model, DEFAULT_VLLM_SERVED_BASE_NAME))

        lines: list[str] = [
            f"mkdir -p {shlex.quote(resolved_hf_home)} {shlex.quote(run_dir)} /tmp/hf_datasets",
            *build_vllm_bootstrap_commands(),
            *build_git_sync_commands(repo_url=repo_url, branch=branch, python_bin="python3"),
            f"cd {shlex.quote(REMOTE_PROJECT_DIR)}",
            *build_vllm_trap_lines(),
        ]
        for tag, model_src, served_name in models:
            model_out_dir = f"{run_dir}/{tag}"
            lines.append(f"mkdir -p {shlex.quote(model_out_dir)}")
            serve_cmd = build_vllm_serve_command(
                model=model_src,
                served_model_name=served_name,
                port=DEFAULT_VLLM_PORT,
                max_model_len=max_model_len,
                gpu_memory_utilization=gpu_memory_utilization,
                chat_template=resolved_chat_template,
                tensor_parallel_size=nproc,
            )
            lines.extend(
                build_vllm_start_and_wait_lines(
                    serve_cmd=serve_cmd,
                    log_path=f"/tmp/vllm_{tag}.log",
                    port=DEFAULT_VLLM_PORT,
                    timeout_s=600,
                )
            )
            for suite in ("standard", "hard"):
                eval_cmd = build_eval_baseline_command(
                    dataset=f"{eval_dataset}:{suite}",
                    model_name=served_name,
                    output_json=f"{model_out_dir}/{suite}_report.json",
                    output_md=f"{model_out_dir}/{suite}_report.md",
                    output_predictions=f"{model_out_dir}/{suite}_predictions.jsonl",
                    temperature=resolved_temp,
                    max_tokens=max_tokens,
                    concurrency=concurrency,
                    limit=limit,
                    resume=True,
                )
                lines.append(shlex.join(eval_cmd))
            lines.append("stop_vllm")

        summary_cmd = build_eval_summary_command(
            run_dir=run_dir,
            model_tags=[tag for tag, _, _ in models],
            suites=("standard", "hard"),
        )
        lines.append(shlex.join(summary_cmd))
        return "\n".join(lines)

    if mode == "eval_lora_sweep":
        resolved_run_id = validate_safe_name(run_id or DEFAULT_LORA_SWEEP_RUN_ID, label="run_id")
        validate_model_source(base_model, label="base_model")
        validate_hub_repo_id(eval_dataset, label="eval_dataset")
        resolved_candidates = validate_lora_sweep_candidates(
            lora_candidates if lora_candidates is not None else DEFAULT_LORA_SWEEP_CANDIDATES
        )
        if max_lora_rank < 1:
            raise ValueError(f"max_lora_rank must be >= 1, got {max_lora_rank}")
        resolved_temp = 0.0 if temperature is None else temperature

        run_dir = f"{BUCKET_MOUNT}/eval_holdout/{resolved_run_id}"
        staged_root = "/tmp/lora_sweep"
        mode_file = "/tmp/lora_sweep_mode.txt"
        fold_helper = f"{REMOTE_PROJECT_DIR}/scripts/train/fold_lora_local.py"

        lines = [
            f"mkdir -p {shlex.quote(resolved_hf_home)} {shlex.quote(run_dir)} {shlex.quote(staged_root)} /tmp/hf_datasets",
            *build_vllm_bootstrap_commands(),
            *build_git_sync_commands(repo_url=repo_url, branch=branch, python_bin="python3"),
            f"cd {shlex.quote(REMOTE_PROJECT_DIR)}",
            *build_vllm_trap_lines(),
        ]

        lora_modules: list[tuple[str, str]] = []
        for tag, cand_adapter_dir, alpha_scale in resolved_candidates:
            staged_dir = f"{staged_root}/{tag}"
            lora_modules.append((tag, staged_dir))
            lines.append(f"mkdir -p {shlex.quote(f'{run_dir}/{tag}')}")
            prep_cmd = [
                "python3",
                fold_helper,
                "--prepare-scaled-adapter",
                "--adapter-dir",
                cand_adapter_dir,
                "--output-dir",
                staged_dir,
                "--alpha-scale",
                f"{alpha_scale:g}",
            ]
            lines.append(shlex.join(prep_cmd))

        lora_serve_cmd = build_vllm_serve_command(
            model=base_model,
            served_model_name=DEFAULT_VLLM_SERVED_BASE_NAME,
            port=DEFAULT_VLLM_PORT,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            chat_template=resolved_chat_template,
            tensor_parallel_size=nproc,
            enable_lora=True,
            max_lora_rank=max_lora_rank,
            max_loras=len(resolved_candidates),
            max_cpu_loras=len(resolved_candidates),
            lora_modules=lora_modules,
        )
        lines.extend(
            build_vllm_lora_probe_and_wait_lines(
                serve_cmd=lora_serve_cmd,
                log_path="/tmp/vllm_lora_sweep.log",
                candidate_tags=[tag for tag, _, _ in resolved_candidates],
                port=DEFAULT_VLLM_PORT,
                timeout_s=600,
            )
        )

        lines.append('if [ "${LORA_SERVE_OK}" = "1" ]; then')
        lines.append(f'  echo "lora_multi_adapter" > {shlex.quote(mode_file)}')
        lines.append('  echo "=== PRIMARY: Serving all LoRA sweep candidates via vLLM --enable-lora ==="')
        for tag, _, _ in resolved_candidates:
            cand_out_dir = f"{run_dir}/{tag}"
            for suite in ("standard", "hard"):
                eval_cmd = build_eval_baseline_command(
                    dataset=f"{eval_dataset}:{suite}",
                    model_name=tag,
                    output_json=f"{cand_out_dir}/{suite}_report.json",
                    output_md=f"{cand_out_dir}/{suite}_report.md",
                    output_predictions=f"{cand_out_dir}/{suite}_predictions.jsonl",
                    temperature=resolved_temp,
                    max_tokens=max_tokens,
                    concurrency=concurrency,
                    limit=limit,
                    resume=True,
                )
                lines.append(f"  {shlex.join(eval_cmd)}")
        lines.append("  stop_vllm")
        lines.append("else")
        lines.append(f'  echo "local_fold_fallback" > {shlex.quote(mode_file)}')
        lines.append(
            '  echo "=== FALLBACK: vLLM --enable-lora unavailable; folding each candidate in /tmp ==="'
        )
        for tag, _, _ in resolved_candidates:
            staged_dir = f"{staged_root}/{tag}"
            merged_dir = f"/tmp/merged_{tag}"
            cand_out_dir = f"{run_dir}/{tag}"
            fold_cmd = [
                "python3",
                fold_helper,
                "--fold-to-merged",
                "--base-model-dir",
                base_model,
                "--adapter-dir",
                staged_dir,
                "--output-dir",
                merged_dir,
            ]
            fallback_serve_cmd = build_vllm_serve_command(
                model=merged_dir,
                served_model_name=tag,
                port=DEFAULT_VLLM_PORT,
                max_model_len=max_model_len,
                gpu_memory_utilization=gpu_memory_utilization,
                chat_template=resolved_chat_template,
                tensor_parallel_size=nproc,
            )
            lines.append(f"  rm -rf {shlex.quote(merged_dir)}")
            lines.append(f"  {shlex.join(fold_cmd)}")
            for wait_line in build_vllm_start_and_wait_lines(
                serve_cmd=fallback_serve_cmd,
                log_path=f"/tmp/vllm_{tag}.log",
                port=DEFAULT_VLLM_PORT,
                timeout_s=600,
            ):
                lines.append(f"  {wait_line}")
            for suite in ("standard", "hard"):
                eval_cmd = build_eval_baseline_command(
                    dataset=f"{eval_dataset}:{suite}",
                    model_name=tag,
                    output_json=f"{cand_out_dir}/{suite}_report.json",
                    output_md=f"{cand_out_dir}/{suite}_report.md",
                    output_predictions=f"{cand_out_dir}/{suite}_predictions.jsonl",
                    temperature=resolved_temp,
                    max_tokens=max_tokens,
                    concurrency=concurrency,
                    limit=limit,
                    resume=True,
                )
                lines.append(f"  {shlex.join(eval_cmd)}")
            lines.append("  stop_vllm")
            lines.append(f"  rm -rf {shlex.quote(merged_dir)}")
        lines.append("fi")

        summary_cmd = build_lora_sweep_summary_command(
            run_dir=run_dir,
            candidates=resolved_candidates,
            mode_file=mode_file,
            staged_root=staged_root,
            suites=("standard", "hard"),
        )
        lines.append(shlex.join(summary_cmd))
        lines.append(f"rm -rf {shlex.quote(staged_root)} {shlex.quote(mode_file)}")
        return "\n".join(lines)

    resolved_run_id = validate_safe_name(run_id or DEFAULT_ROLLOUT_RUN_ID, label="run_id")
    validate_model_source(model, label="model")
    validate_safe_name(served_model_name, label="served_model_name")
    resolved_cfg = hub_dataset_config or DEFAULT_ROLLOUT_TASKS_CONFIG
    resolved_temp = 1.0 if temperature is None else temperature
    effective_chat_template = (
        THINKING_ON_TEMPLATE
        if (thinking_on and chat_template == THINKING_TOGGLE_TEMPLATE)
        else resolved_chat_template
    )
    effective_skip_special = (
        False
        if (thinking_on and skip_special_tokens is None)
        else skip_special_tokens
    )
    is_thinking_on = thinking_on or effective_chat_template == THINKING_ON_TEMPLATE

    rollout_dir = f"{BUCKET_MOUNT}/rollouts/{resolved_run_id}"
    tasks_path = "/tmp/decompile_tasks_env_grpo.jsonl"
    output_path = f"{rollout_dir}/rollouts_student.jsonl"

    serve_cmd = build_vllm_serve_command(
        model=model,
        served_model_name=served_model_name,
        port=DEFAULT_VLLM_PORT,
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_memory_utilization,
        chat_template=effective_chat_template,
        tensor_parallel_size=nproc,
    )
    materialize_cmd = build_materialize_tasks_command(
        hub_dataset=hub_dataset,
        hub_dataset_config=resolved_cfg,
        dest_path=tasks_path,
    )
    rollout_cmd = build_student_rollouts_command(
        tasks_path=tasks_path,
        output_path=output_path,
        model_name=served_model_name,
        n_samples=n_samples,
        temperature=resolved_temp,
        top_p=top_p,
        top_k=top_k,
        max_tokens=max_tokens,
        concurrency=concurrency,
        run_timeout=run_timeout,
        limit=limit,
        resume=True,
        batch_n=batch_n,
        skip_special_tokens=effective_skip_special,
        enable_thinking=True if is_thinking_on else None,
    )
    summary_cmd = build_rollout_summary_command(
        rollout_dir=rollout_dir,
        rollouts_path=output_path,
    )
    probe_lines = (
        [
            shlex.join(
                build_vllm_thinking_probe_command(
                    model_name=served_model_name,
                    port=DEFAULT_VLLM_PORT,
                )
            )
        ]
        if is_thinking_on
        else []
    )
    lines = [
        f"mkdir -p {shlex.quote(resolved_hf_home)} {shlex.quote(rollout_dir)} /tmp/hf_datasets",
        *build_vllm_bootstrap_commands(),
        *build_git_sync_commands(repo_url=repo_url, branch=branch, python_bin="python3"),
        f"cd {shlex.quote(REMOTE_PROJECT_DIR)}",
        *build_vllm_trap_lines(),
        shlex.join(materialize_cmd),
        *build_vllm_start_and_wait_lines(
            serve_cmd=serve_cmd,
            log_path="/tmp/vllm_student.log",
            port=DEFAULT_VLLM_PORT,
            timeout_s=600,
        ),
        *probe_lines,
        shlex.join(rollout_cmd),
        "stop_vllm",
        shlex.join(summary_cmd),
    ]
    return "\n".join(lines)


def build_container_script(
    *,
    mode: str,
    variant: str = "lora",
    flavor: str = DEFAULT_FLAVOR,
    repo_url: str = DEFAULT_REPO_URL,
    branch: str = DEFAULT_BRANCH,
    output_name: str | None = None,
    max_steps: int = 3,
    merge_lora: bool = True,
    merged_name: str | None = None,
    merge_dtype: str = "bfloat16",
    merge_streaming: bool = True,
    lora_alpha_scale: float = 1.0,
    adapter_dir: str = DEFAULT_MERGE_ADAPTER_DIR,
    save_to_bucket: bool = False,
    report_to: str = "none",
    overwrite_output_dir: bool = False,
    push_to_hub: bool = False,
    hub_model_id: str | None = None,
    hub_dataset: str = DEFAULT_HUB_TRAIN_REPO,
    hub_dataset_config: str | None = None,
    config_path: str | None = None,
    model_name_or_path: str | None = None,
    extra_overrides: Sequence[str] = (),
    sft_model: str = DEFAULT_SFT_MODEL,
    served_sft_name: str = DEFAULT_VLLM_SERVED_SFT_NAME,
    base_model: str = DEFAULT_BASE_MODEL,
    include_base: bool = True,
    eval_dataset: str = DEFAULT_EVAL_DATASET_REPO,
    model: str = DEFAULT_SFT_MODEL,
    served_model_name: str = DEFAULT_VLLM_SERVED_SFT_NAME,
    chat_template: str = THINKING_TOGGLE_TEMPLATE,
    hf_home: str = DEFAULT_HF_HOME,
    run_id: str | None = None,
    n_samples: int = 6,
    max_model_len: int | None = None,
    max_tokens: int = DEFAULT_VLLM_MAX_TOKENS,
    temperature: float | None = None,
    top_p: float = DEFAULT_ROLLOUT_TOP_P,
    top_k: int = DEFAULT_ROLLOUT_TOP_K,
    run_timeout: float = DEFAULT_ROLLOUT_RUN_TIMEOUT,
    concurrency: int | None = None,
    gpu_memory_utilization: float = DEFAULT_VLLM_GPU_MEM_UTIL,
    limit: int | None = None,
    lora_candidates: Sequence[tuple[str, str, float]] | None = None,
    max_lora_rank: int = DEFAULT_LORA_SWEEP_MAX_RANK,
    batch_n: bool = False,
    skip_special_tokens: bool | None = None,
    thinking_on: bool = False,
) -> str:
    """Build the POSIX bash script executed inside the HF Jobs Halo container."""
    validate_mode(mode)
    _, nproc = resolve_flavor_spec(flavor, mode=mode)
    if mode == "merge_and_push":
        validate_container_path(adapter_dir, label="adapter_dir")
        validate_lora_alpha_scale(lora_alpha_scale)
        if push_to_hub and not hub_model_id:
            raise ValueError("--push-to-hub requires --hub-model-id '<owner>/<name>'")
        if hub_model_id and not push_to_hub:
            raise ValueError("--hub-model-id requires --push-to-hub to confirm private Hub upload")
        if hub_model_id:
            validate_hub_repo_id(hub_model_id, label="hub_model_id")
        resolved_merged_name = merged_name or DEFAULT_OFFLINE_GRPO_MERGED_NAME
        validate_safe_name(resolved_merged_name, label="merged_name")
        lines = [
            f"mkdir -p {BUCKET_MOUNT}/hf {BUCKET_MOUNT}/checkpoints /tmp/hf_datasets",
            *build_git_sync_commands(repo_url=repo_url, branch=branch),
            build_resolve_latest_checkpoint_line(adapter_dir),
            'echo "Resolved adapter checkpoint: ${LATEST_CKPT}"',
            *build_local_merge_and_export_lines(
                merged_name=resolved_merged_name,
                dtype=merge_dtype,
                streaming=merge_streaming,
                lora_alpha_scale=lora_alpha_scale,
                push_to_hub=push_to_hub,
                hub_model_id=hub_model_id,
                commit_message="Upload merged Gemma-4 E4B LoRA checkpoint from HF Jobs",
                save_to_bucket=save_to_bucket,
            ),
        ]
        return "\n".join(lines)

    if mode in VLLM_MODES:
        if push_to_hub or hub_model_id:
            raise ValueError(f"{mode} does not support pushing checkpoints to Hugging Face Hub")
        resolved_max_model_len = (
            max_model_len
            if max_model_len is not None
            else (
                DEFAULT_VLLM_MAX_MODEL_LEN
                if mode in {"eval_holdout", "eval_lora_sweep"}
                else DEFAULT_ROLLOUT_MAX_MODEL_LEN
            )
        )
        resolved_concurrency = (
            concurrency
            if concurrency is not None
            else (
                DEFAULT_VLLM_CONCURRENCY
                if mode in {"eval_holdout", "eval_lora_sweep"}
                else DEFAULT_ROLLOUT_CONCURRENCY
            )
        )
        return _build_vllm_container_script(
            mode=mode,
            nproc=nproc,
            repo_url=repo_url,
            branch=branch,
            sft_model=sft_model,
            served_sft_name=served_sft_name,
            base_model=base_model,
            include_base=include_base,
            eval_dataset=eval_dataset,
            model=model,
            served_model_name=served_model_name,
            chat_template=chat_template,
            hf_home=hf_home,
            run_id=run_id,
            hub_dataset=hub_dataset,
            hub_dataset_config=hub_dataset_config,
            n_samples=n_samples,
            max_model_len=resolved_max_model_len,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            run_timeout=run_timeout,
            concurrency=resolved_concurrency,
            gpu_memory_utilization=gpu_memory_utilization,
            limit=limit,
            lora_candidates=lora_candidates,
            max_lora_rank=max_lora_rank,
            batch_n=batch_n,
            skip_special_tokens=skip_special_tokens,
            thinking_on=thinking_on,
        )

    clean_report_to = validate_report_to(report_to)
    force_sdpa = flavor.startswith("rtx-pro-6000")

    if mode in OFFLINE_GRPO_MODES:
        resolved_hf_home = validate_container_path(hf_home, label="hf_home")
        base_config_path = (
            validate_config_path(config_path, label="config_path")
            if config_path is not None
            else OFFLINE_GRPO_CONFIG
        )
        yaml_repo, yaml_cfg, yaml_out_name, yaml_model = _load_local_yaml_defaults(base_config_path)
        resolved_model_name_or_path = model_name_or_path or yaml_model or DEFAULT_BASE_MODEL
        resolved_hub_dataset = (
            yaml_repo
            if (hub_dataset == DEFAULT_HUB_TRAIN_REPO and yaml_repo is not None)
            else hub_dataset
        )
        resolved_hub_config = (
            hub_dataset_config or yaml_cfg or DEFAULT_OFFLINE_GRPO_DATASET_CONFIG
        )
        if mode == "smoke_offline_grpo" and (push_to_hub or hub_model_id):
            raise ValueError(
                "smoke_offline_grpo does not support pushing checkpoints to Hugging Face Hub"
            )
        if push_to_hub and not hub_model_id:
            raise ValueError("--push-to-hub requires --hub-model-id '<owner>/<name>'")
        if hub_model_id and not push_to_hub:
            raise ValueError("--hub-model-id requires --push-to-hub to confirm private Hub upload")
        if hub_model_id:
            validate_hub_repo_id(hub_model_id, label="hub_model_id")

        if output_name:
            resolved_out_name = output_name
        elif mode == "smoke_offline_grpo":
            if (
                config_path is not None
                and yaml_out_name
                and yaml_out_name != DEFAULT_OFFLINE_GRPO_OUTPUT_NAME
            ):
                resolved_out_name = f"smoke-{yaml_out_name}"
            else:
                resolved_out_name = DEFAULT_OFFLINE_GRPO_SMOKE_OUTPUT_NAME
        else:
            resolved_out_name = yaml_out_name or DEFAULT_OFFLINE_GRPO_OUTPUT_NAME
        resolved_merged_name = merged_name or DEFAULT_OFFLINE_GRPO_MERGED_NAME
        validate_safe_name(resolved_out_name, label="output_name")
        validate_safe_name(resolved_merged_name, label="merged_name")

        out_dir = f"{BUCKET_MOUNT}/checkpoints/{resolved_out_name}"
        launch_config_path = base_config_path
        lines: list[str] = [
            f"mkdir -p {shlex.quote(resolved_hf_home)} {BUCKET_MOUNT}/checkpoints /tmp/hf_datasets",
            *build_git_sync_commands(repo_url=repo_url, branch=branch),
            shlex.join(
                build_hub_dataset_check_command(
                    hub_dataset=resolved_hub_dataset,
                    hub_dataset_config=resolved_hub_config,
                )
            ),
        ]
        if yaml_repo is not None and yaml_cfg is not None:
            needs_dataset_override = (
                resolved_hub_dataset != yaml_repo or resolved_hub_config != yaml_cfg
            )
        else:
            needs_dataset_override = (
                resolved_hub_dataset != DEFAULT_HUB_TRAIN_REPO or hub_dataset_config is not None
            )
        if needs_dataset_override:
            launch_config_path = "/tmp/halo_offline_grpo_dataset.yaml"
            lines.append(
                shlex.join(
                    build_yaml_dataset_override_command(
                        base_config_path=base_config_path,
                        dest_config_path=launch_config_path,
                        dataset_spec=f"{resolved_hub_dataset}:{resolved_hub_config}",
                    )
                )
            )

        if mode == "smoke_offline_grpo":
            if max_steps < 1:
                raise ValueError(f"max_steps must be >= 1, got {max_steps}")
            grpo_cmd = build_offline_grpo_launch_command(
                output_dir=out_dir,
                config_path=launch_config_path,
                model_name_or_path=resolved_model_name_or_path,
                nproc=nproc,
                max_steps=max_steps,
                report_to=clean_report_to,
                overwrite_output_dir=True,
                force_sdpa=force_sdpa,
                extra_overrides=extra_overrides,
            )
            lines.append("df -h /tmp /outputs || true")
            lines.append(shlex.join(grpo_cmd))
            lines.append("df -h /tmp /outputs || true")
            lines.append(build_resolve_latest_checkpoint_line(out_dir))
            lines.append('echo "Smoke Offline GRPO checkpoint verified at ${LATEST_CKPT}"')
            return "\n".join(lines)

        grpo_cmd = build_offline_grpo_launch_command(
            output_dir=out_dir,
            config_path=launch_config_path,
            model_name_or_path=resolved_model_name_or_path,
            nproc=nproc,
            max_steps=None,
            report_to=clean_report_to,
            overwrite_output_dir=overwrite_output_dir,
            force_sdpa=force_sdpa,
            extra_overrides=extra_overrides,
        )
        lines.append(shlex.join(grpo_cmd))
        lines.append(build_resolve_latest_checkpoint_line(out_dir))
        lines.append('echo "Resolved latest Offline GRPO checkpoint: ${LATEST_CKPT}"')

        if merge_lora:
            lines.extend(
                build_local_merge_and_export_lines(
                    merged_name=resolved_merged_name,
                    dtype=merge_dtype,
                    streaming=True,
                    push_to_hub=push_to_hub,
                    hub_model_id=hub_model_id,
                    commit_message="Upload Gemma-4 E4B Offline GRPO checkpoint from HF Jobs",
                    save_to_bucket=save_to_bucket,
                )
            )
        elif push_to_hub and hub_model_id:
            commit_msg = "Upload Gemma-4 E4B Offline GRPO checkpoint from HF Jobs"
            push_cmd = build_private_hub_push_command(
                folder_path="__UPLOAD_DIR__",
                hub_model_id=hub_model_id,
                commit_message=commit_msg,
            )
            push_line = shlex.join(push_cmd).replace("__UPLOAD_DIR__", '"${LATEST_CKPT}"')
            lines.append(push_line)

        return "\n".join(lines)

    validate_variant(variant)
    resolved_hf_home = validate_container_path(hf_home, label="hf_home")
    resolved_sft_config = (
        validate_config_path(config_path, label="config_path")
        if config_path is not None
        else SFT_CONFIGS[variant]
    )
    yaml_repo, yaml_cfg, yaml_out_name, _yaml_model = _load_local_yaml_defaults(resolved_sft_config)
    resolved_hub_dataset = (
        yaml_repo
        if (hub_dataset == DEFAULT_HUB_TRAIN_REPO and yaml_repo is not None)
        else hub_dataset
    )
    resolved_hub_config = hub_dataset_config or yaml_cfg or DEFAULT_HUB_TRAIN_CONFIG
    if mode == "smoke_sft" and (push_to_hub or hub_model_id):
        raise ValueError("smoke_sft does not support pushing checkpoints to Hugging Face Hub")
    if push_to_hub and not hub_model_id:
        raise ValueError("--push-to-hub requires --hub-model-id '<owner>/<name>'")
    if hub_model_id and not push_to_hub:
        raise ValueError("--hub-model-id requires --push-to-hub to confirm private Hub upload")
    if hub_model_id:
        validate_hub_repo_id(hub_model_id, label="hub_model_id")

    if output_name:
        resolved_out_name = output_name
    elif config_path is not None and yaml_out_name:
        resolved_out_name = f"smoke-{yaml_out_name}" if mode == "smoke_sft" else yaml_out_name
    else:
        resolved_out_name = (
            "smoke-sft-gemma4-e4b" if mode == "smoke_sft" else f"sft-gemma4-e4b-{variant}"
        )
    resolved_merged_name = merged_name or DEFAULT_MERGED_NAME
    validate_safe_name(resolved_out_name, label="output_name")
    validate_safe_name(resolved_merged_name, label="merged_name")

    out_dir = f"{BUCKET_MOUNT}/checkpoints/{resolved_out_name}"

    lines = [
        f"mkdir -p {shlex.quote(resolved_hf_home)} {BUCKET_MOUNT}/checkpoints /tmp/hf_datasets",
        *build_git_sync_commands(repo_url=repo_url, branch=branch),
    ]

    if mode == "smoke_sft":
        if max_steps < 1:
            raise ValueError(f"max_steps must be >= 1, got {max_steps}")
        lines.append(
            shlex.join(
                build_hub_dataset_check_command(
                    hub_dataset=resolved_hub_dataset,
                    hub_dataset_config=resolved_hub_config,
                )
            )
        )
        sft_cmd = build_sft_launch_command(
            variant=variant,
            output_dir=out_dir,
            config_path=resolved_sft_config,
            nproc=nproc,
            max_steps=max_steps,
            report_to=clean_report_to,
            overwrite_output_dir=True,
            force_sdpa=force_sdpa,
            extra_overrides=extra_overrides,
        )
        lines.append(shlex.join(sft_cmd))
        lines.append(build_resolve_latest_checkpoint_line(out_dir))
        lines.append('echo "Smoke checkpoint verified at ${LATEST_CKPT}"')
        return "\n".join(lines)

    if config_path is not None:
        lines.append(
            shlex.join(
                build_hub_dataset_check_command(
                    hub_dataset=resolved_hub_dataset,
                    hub_dataset_config=resolved_hub_config,
                )
            )
        )
    sft_cmd = build_sft_launch_command(
        variant=variant,
        output_dir=out_dir,
        config_path=resolved_sft_config,
        nproc=nproc,
        max_steps=None,
        report_to=clean_report_to,
        overwrite_output_dir=overwrite_output_dir,
        force_sdpa=force_sdpa,
        extra_overrides=extra_overrides,
    )
    lines.append(shlex.join(sft_cmd))
    lines.append(build_resolve_latest_checkpoint_line(out_dir))
    lines.append('echo "Resolved latest SFT checkpoint: ${LATEST_CKPT}"')

    if variant == "lora" and merge_lora:
        lines.extend(
            build_local_merge_and_export_lines(
                merged_name=resolved_merged_name,
                dtype=merge_dtype,
                streaming=True,
                push_to_hub=push_to_hub,
                hub_model_id=hub_model_id,
                commit_message=f"Upload Gemma-4 E4B SFT ({variant}) checkpoint from HF Jobs",
                save_to_bucket=save_to_bucket,
            )
        )
    elif push_to_hub and hub_model_id:
        commit_msg = f"Upload Gemma-4 E4B SFT ({variant}) checkpoint from HF Jobs"
        push_cmd = build_private_hub_push_command(
            folder_path="__UPLOAD_DIR__",
            hub_model_id=hub_model_id,
            commit_message=commit_msg,
        )
        push_line = shlex.join(push_cmd).replace("__UPLOAD_DIR__", '"${LATEST_CKPT}"')
        lines.append(push_line)

    return "\n".join(lines)


def build_hf_job_command(
    *,
    mode: str,
    variant: str = "lora",
    flavor: str = DEFAULT_FLAVOR,
    bucket: str = DEFAULT_BUCKET,
    repo_url: str = DEFAULT_REPO_URL,
    branch: str = DEFAULT_BRANCH,
    use_github_secret: bool = True,
    timeout: str | None = None,
    job_name: str | None = None,
    output_name: str | None = None,
    max_steps: int = 3,
    merge_lora: bool = True,
    merged_name: str | None = None,
    merge_dtype: str = "bfloat16",
    merge_streaming: bool = True,
    lora_alpha_scale: float = 1.0,
    adapter_dir: str = DEFAULT_MERGE_ADAPTER_DIR,
    save_to_bucket: bool = False,
    report_to: str = "none",
    overwrite_output_dir: bool = False,
    push_to_hub: bool = False,
    hub_model_id: str | None = None,
    hub_dataset: str = DEFAULT_HUB_TRAIN_REPO,
    hub_dataset_config: str | None = None,
    config_path: str | None = None,
    model_name_or_path: str | None = None,
    extra_overrides: Sequence[str] = (),
    sft_model: str = DEFAULT_SFT_MODEL,
    served_sft_name: str = DEFAULT_VLLM_SERVED_SFT_NAME,
    base_model: str = DEFAULT_BASE_MODEL,
    include_base: bool = True,
    eval_dataset: str = DEFAULT_EVAL_DATASET_REPO,
    model: str = DEFAULT_SFT_MODEL,
    served_model_name: str = DEFAULT_VLLM_SERVED_SFT_NAME,
    chat_template: str = THINKING_TOGGLE_TEMPLATE,
    hf_home: str = DEFAULT_HF_HOME,
    run_id: str | None = None,
    n_samples: int = 6,
    max_model_len: int | None = None,
    max_tokens: int = DEFAULT_VLLM_MAX_TOKENS,
    temperature: float | None = None,
    top_p: float = DEFAULT_ROLLOUT_TOP_P,
    top_k: int = DEFAULT_ROLLOUT_TOP_K,
    run_timeout: float = DEFAULT_ROLLOUT_RUN_TIMEOUT,
    concurrency: int | None = None,
    gpu_memory_utilization: float = DEFAULT_VLLM_GPU_MEM_UTIL,
    limit: int | None = None,
    lora_candidates: Sequence[tuple[str, str, float]] | None = None,
    max_lora_rank: int = DEFAULT_LORA_SWEEP_MAX_RANK,
    batch_n: bool = False,
    skip_special_tokens: bool | None = None,
    thinking_on: bool = False,
    detach: bool = True,
    ssh: bool = False,
    hf_cli: str = "hf",
) -> list[str]:
    """Build the full ``hf jobs run`` argv list for launching an E4B/26B job on Hugging Face Jobs."""
    validate_mode(mode)
    train_image, _ = resolve_flavor_spec(flavor, mode=mode)
    validate_hub_repo_id(bucket, label="bucket")
    resolved_timeout = validate_timeout(timeout or DEFAULT_TIMEOUTS[mode])
    resolved_hf_home = validate_container_path(hf_home, label="hf_home")

    if mode == "merge_and_push":
        image = train_image
        container_env = dict(DEFAULT_CONTAINER_ENV)
        clean_report_to = "none"
        default_name = f"halo-e4b-merge-{flavor}"
    elif mode in VLLM_MODES:
        image = HALO_VLLM_IMAGE
        container_env = dict(VLLM_CONTAINER_ENV)
        container_env["HF_HOME"] = resolved_hf_home
        clean_report_to = "none"
        if mode == "eval_holdout":
            default_name = f"halo-e4b-eval-{flavor}"
        elif mode == "eval_lora_sweep":
            default_name = f"halo-e4b-lora-sweep-{flavor}"
        else:
            default_name = f"halo-e4b-rollouts-{flavor}"
    elif mode in OFFLINE_GRPO_MODES:
        image = train_image
        container_env = dict(DEFAULT_CONTAINER_ENV)
        container_env["HF_HOME"] = resolved_hf_home
        clean_report_to = validate_report_to(report_to)
        default_name = (
            f"halo-e4b-smoke-offline-grpo-{flavor}"
            if mode == "smoke_offline_grpo"
            else f"halo-e4b-offline-grpo-{flavor}"
        )
    else:
        validate_variant(variant)
        image = train_image
        container_env = dict(DEFAULT_CONTAINER_ENV)
        container_env["HF_HOME"] = resolved_hf_home
        clean_report_to = validate_report_to(report_to)
        default_name = (
            f"halo-e4b-smoke-{variant}-{flavor}"
            if mode == "smoke_sft"
            else f"halo-e4b-sft-{variant}-{flavor}"
        )

    resolved_job_name = job_name or default_name
    validate_safe_name(resolved_job_name, label="job_name")

    script = build_container_script(
        mode=mode,
        variant=variant,
        flavor=flavor,
        repo_url=repo_url,
        branch=branch,
        output_name=output_name,
        max_steps=max_steps,
        merge_lora=merge_lora,
        merged_name=merged_name,
        merge_dtype=merge_dtype,
        merge_streaming=merge_streaming,
        lora_alpha_scale=lora_alpha_scale,
        adapter_dir=adapter_dir,
        save_to_bucket=save_to_bucket,
        report_to=clean_report_to,
        overwrite_output_dir=overwrite_output_dir,
        push_to_hub=push_to_hub,
        hub_model_id=hub_model_id,
        hub_dataset=hub_dataset,
        hub_dataset_config=hub_dataset_config,
        config_path=config_path,
        model_name_or_path=model_name_or_path,
        extra_overrides=extra_overrides,
        sft_model=sft_model,
        served_sft_name=served_sft_name,
        base_model=base_model,
        include_base=include_base,
        eval_dataset=eval_dataset,
        model=model,
        served_model_name=served_model_name,
        chat_template=chat_template,
        hf_home=resolved_hf_home,
        run_id=run_id,
        n_samples=n_samples,
        max_model_len=max_model_len,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        run_timeout=run_timeout,
        concurrency=concurrency,
        gpu_memory_utilization=gpu_memory_utilization,
        limit=limit,
        lora_candidates=lora_candidates,
        max_lora_rank=max_lora_rank,
        batch_n=batch_n,
        skip_special_tokens=skip_special_tokens,
        thinking_on=thinking_on,
    )

    cmd: list[str] = [hf_cli, "jobs", "run"]
    if detach:
        cmd.append("--detach")
    if ssh:
        cmd.append("--ssh")
    cmd.extend(
        [
            "--name",
            resolved_job_name,
            "--flavor",
            flavor,
            "--timeout",
            resolved_timeout,
            "--secrets",
            "HF_TOKEN",
        ]
    )
    if use_github_secret:
        cmd.extend(["--secrets", "GITHUB_TOKEN"])
    if "wandb" in clean_report_to.split(","):
        cmd.extend(["--secrets", "WANDB_API_KEY"])

    for key, value in container_env.items():
        cmd.extend(["-e", f"{key}={value}"])

    cmd.extend(
        [
            "-v",
            f"hf://buckets/{bucket}:{BUCKET_MOUNT}",
            image,
            "--",
            "bash",
            "-euo",
            "pipefail",
            "-c",
            script,
        ]
    )
    return cmd


def format_command(cmd: Sequence[str]) -> str:
    """Render an argv sequence into a copy-pasteable POSIX command string."""
    return shlex.join(cmd)


def run_hf_job(
    cmd: Sequence[str],
    *,
    dry_run: bool = False,
    runner: Callable[..., Any] | None = None,
    stream: TextIO | None = None,
) -> int:
    """Print the command in dry-run mode or execute ``hf jobs run`` via ``subprocess.run``."""
    out = stream if stream is not None else sys.stdout
    rendered = format_command(cmd)
    if dry_run:
        out.write(f"[DRY-RUN] {rendered}\n")
        return 0
    out.write(f"Submitting HF Job: {rendered}\n")
    exec_fn = runner if runner is not None else subprocess.run
    proc = exec_fn(list(cmd), check=False)
    return int(proc.returncode)


def _add_common_job_arguments(
    parser: argparse.ArgumentParser,
    *,
    flavor_choices: Sequence[str] = tuple(FLAVOR_SPECS),
) -> None:
    """Register HF Jobs arguments shared across all subcommands."""
    parser.add_argument(
        "--flavor",
        choices=tuple(flavor_choices),
        default=DEFAULT_FLAVOR,
        help=f"HF Jobs hardware flavor (default: {DEFAULT_FLAVOR}).",
    )
    parser.add_argument(
        "--bucket",
        default=DEFAULT_BUCKET,
        help=f"Private HF Storage Bucket '<owner>/<name>' mounted at {BUCKET_MOUNT} (default: {DEFAULT_BUCKET}).",
    )
    parser.add_argument(
        "--repo-url",
        default=DEFAULT_REPO_URL,
        help=f"HTTPS git repository holding projects/gemma_decompile (default: {DEFAULT_REPO_URL}).",
    )
    parser.add_argument(
        "--branch",
        default=DEFAULT_BRANCH,
        help=f"Git branch to clone inside the container (default: {DEFAULT_BRANCH}).",
    )
    parser.add_argument(
        "--no-github-secret",
        action="store_true",
        help="Omit '--secrets GITHUB_TOKEN' (only use with a public --repo-url).",
    )
    parser.add_argument(
        "--timeout",
        default=None,
        help=(
            "HF Jobs timeout duration "
            "(defaults: 30m smoke_sft/smoke_offline_grpo, 4h train_sft_e4b/train_offline_grpo_e4b, "
            "1h eval_holdout, 2h collect_student_rollouts)."
        ),
    )
    parser.add_argument(
        "--job-name",
        default=None,
        help="Optional HF Jobs display name (default: auto-generated from mode and flavor).",
    )
    parser.add_argument(
        "--no-detach",
        action="store_true",
        help="Keep 'hf jobs run' attached instead of passing --detach.",
    )
    parser.add_argument(
        "--ssh",
        action="store_true",
        help="Pass --ssh to 'hf jobs run' for interactive debugging.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the exact 'hf jobs run' command and exit without submitting.",
    )


def _add_shared_arguments(parser: argparse.ArgumentParser) -> None:
    """Register CLI arguments shared across ``smoke_sft`` and ``train_sft_e4b``."""
    _add_common_job_arguments(parser)
    parser.add_argument(
        "--variant",
        choices=VALID_VARIANTS,
        default="lora",
        help="E4B SFT recipe variant (default: lora).",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Optional explicit Halo SFT/RFT YAML config path (overrides --variant default).",
    )
    parser.add_argument(
        "--hf-home",
        default=DEFAULT_HF_HOME,
        help=f"Container HF_HOME cache directory (default: {DEFAULT_HF_HOME}; pass /tmp/hf for 0 GB bucket cache).",
    )
    parser.add_argument(
        "--output-name",
        default=None,
        help=f"Checkpoint directory name under {BUCKET_MOUNT}/checkpoints/.",
    )
    parser.add_argument(
        "--report-to",
        default="none",
        help="Halo logging backend (default: none; adds '--secrets WANDB_API_KEY' if wandb enabled).",
    )
    parser.add_argument(
        "--extra-override",
        action="append",
        default=[],
        help="Extra Halo '--key=value' override (repeatable, e.g. --extra-override=--dataloader_num_workers=0).",
    )


def _add_offline_grpo_shared_arguments(parser: argparse.ArgumentParser) -> None:
    """Register CLI arguments shared across ``smoke_offline_grpo`` and ``train_offline_grpo_e4b``."""
    _add_common_job_arguments(parser)
    parser.add_argument(
        "--config",
        default=None,
        help=(
            "Halo Offline GRPO YAML config path (relative to /workspace or absolute; "
            f"default: {OFFLINE_GRPO_CONFIG})."
        ),
    )
    parser.add_argument(
        "--model-name-or-path",
        default=None,
        help=(
            "Base/policy model Hub ID or container path "
            f"(default: inferred from --config YAML, else {DEFAULT_BASE_MODEL})."
        ),
    )
    parser.add_argument(
        "--hf-home",
        default=DEFAULT_HF_HOME,
        help=f"Container HF_HOME cache directory (default: {DEFAULT_HF_HOME}; pass /tmp/hf for 0 GB bucket cache).",
    )
    parser.add_argument(
        "--hub-dataset",
        default=DEFAULT_HUB_TRAIN_REPO,
        help=f"Hub dataset repo holding Offline GRPO groups (default: {DEFAULT_HUB_TRAIN_REPO}).",
    )
    parser.add_argument(
        "--hub-dataset-config",
        "--dataset-config",
        dest="hub_dataset_config",
        default=None,
        help=(
            "Hub dataset config holding Offline GRPO groups "
            f"(default: inferred from --config YAML, else {DEFAULT_OFFLINE_GRPO_DATASET_CONFIG})."
        ),
    )
    parser.add_argument(
        "--output-name",
        default=None,
        help=f"Checkpoint directory name under {BUCKET_MOUNT}/checkpoints/.",
    )
    parser.add_argument(
        "--report-to",
        default="none",
        help="Halo logging backend (default: none; adds '--secrets WANDB_API_KEY' if wandb enabled).",
    )
    parser.add_argument(
        "--extra-override",
        action="append",
        default=[],
        help="Extra Halo '--key=value' override (repeatable, e.g. --extra-override=--kl_beta=0.04).",
    )


def _add_vllm_arguments(
    parser: argparse.ArgumentParser,
    *,
    default_temperature: float,
    default_max_model_len: int = DEFAULT_VLLM_MAX_MODEL_LEN,
    default_concurrency: int = DEFAULT_VLLM_CONCURRENCY,
) -> None:
    """Register vLLM serving and client arguments shared by ``eval_holdout`` and ``collect_student_rollouts``."""
    _add_common_job_arguments(parser)
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=default_max_model_len,
        help=f"vLLM --max-model-len context length (default: {default_max_model_len}).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_VLLM_MAX_TOKENS,
        help=f"Maximum generation tokens per completion (default: {DEFAULT_VLLM_MAX_TOKENS}).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=default_temperature,
        help=f"Sampling temperature (default: {default_temperature}).",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=default_concurrency,
        help=f"Concurrent OpenAI API requests against local vLLM (default: {default_concurrency}).",
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=DEFAULT_VLLM_GPU_MEM_UTIL,
        help=f"vLLM --gpu-memory-utilization fraction (default: {DEFAULT_VLLM_GPU_MEM_UTIL}).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on tasks/rows processed (useful for quick smoke checks).",
    )


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for launching E4B jobs on Hugging Face Jobs."""
    parser = argparse.ArgumentParser(
        prog="projects/gemma_decompile/scripts/train/run_hf_job.py",
        description=(
            "Launch Gemma-4 E4B Halo 1.3.0 SFT, vLLM Holdout Evaluation, and Student Rollout jobs "
            "on Hugging Face Jobs ('hf jobs run') using prebuilt Amazon ECR images and a private "
            "HF Storage Bucket."
        ),
    )
    subparsers = parser.add_subparsers(dest="mode", required=True, metavar="MODE")

    smoke_parser = subparsers.add_parser(
        "smoke_sft",
        help="Run a quick 3-step E4B SFT smoke test verifying Hub dataset read and bucket checkpoint save.",
    )
    _add_shared_arguments(smoke_parser)
    smoke_parser.add_argument(
        "--max-steps",
        type=int,
        default=3,
        help="Number of smoke training steps (default: 3).",
    )
    smoke_parser.add_argument(
        "--hub-dataset",
        default=DEFAULT_HUB_TRAIN_REPO,
        help=f"Hub dataset repo verified during smoke preflight (default: {DEFAULT_HUB_TRAIN_REPO}).",
    )
    smoke_parser.add_argument(
        "--hub-dataset-config",
        default=DEFAULT_HUB_TRAIN_CONFIG,
        help=f"Hub dataset config verified during smoke preflight (default: {DEFAULT_HUB_TRAIN_CONFIG}).",
    )

    train_parser = subparsers.add_parser(
        "train_sft_e4b",
        help="Run Stage-1 Gemma-4 E4B SFT (LoRA or Full FT) with optional LoRA merge and private Hub push.",
    )
    _add_shared_arguments(train_parser)
    train_parser.add_argument(
        "--merge-lora",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Merge Stage-1 LoRA adapters via merge_sft_lora.py after training (default: enabled for lora).",
    )
    train_parser.add_argument(
        "--merged-name",
        default=DEFAULT_MERGED_NAME,
        help=f"Merged checkpoint directory name under {BUCKET_MOUNT}/checkpoints/ (default: {DEFAULT_MERGED_NAME}).",
    )
    train_parser.add_argument(
        "--merge-dtype",
        choices=VALID_MERGE_DTYPES,
        default="bfloat16",
        help="Merged checkpoint tensor dtype (default: bfloat16).",
    )
    train_parser.add_argument(
        "--overwrite-output-dir",
        action="store_true",
        help="Pass --overwrite_output_dir=true to Halo SFT.",
    )
    train_parser.add_argument(
        "--push-to-hub",
        action="store_true",
        help="Upload the final (or merged) checkpoint to a PRIVATE Hugging Face Hub model repository.",
    )
    train_parser.add_argument(
        "--hub-model-id",
        default=None,
        help="Target private Hub model repo '<owner>/<name>' (required with --push-to-hub).",
    )

    eval_parser = subparsers.add_parser(
        "eval_holdout",
        help=(
            "Serve SFT (and optionally Base) Gemma-4 E4B via local vLLM 0.32.0 on HF Jobs and "
            "evaluate both standard (216 rows) and hard (24 rows) holdout suites."
        ),
    )
    _add_vllm_arguments(eval_parser, default_temperature=0.0)
    eval_parser.add_argument(
        "--sft-model",
        default=DEFAULT_SFT_MODEL,
        help=f"Fine-tuned model Hub ID or container path (default: {DEFAULT_SFT_MODEL}).",
    )
    eval_parser.add_argument(
        "--served-sft-name",
        default=DEFAULT_VLLM_SERVED_SFT_NAME,
        help=f"OpenAI served model identifier for --sft-model (default: {DEFAULT_VLLM_SERVED_SFT_NAME}).",
    )
    eval_parser.add_argument(
        "--base-model",
        default=DEFAULT_BASE_MODEL,
        help=f"Base reference model Hub ID or container path (default: {DEFAULT_BASE_MODEL}).",
    )
    eval_parser.add_argument(
        "--include-base",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Also evaluate --base-model under identical vLLM settings for apples-to-apples ablation (default: True).",
    )
    eval_parser.add_argument(
        "--eval-dataset",
        default=DEFAULT_EVAL_DATASET_REPO,
        help=f"HF Hub holdout evaluation dataset repo (default: {DEFAULT_EVAL_DATASET_REPO}).",
    )
    eval_parser.add_argument(
        "--chat-template",
        default=THINKING_TOGGLE_TEMPLATE,
        help=f"Container path to vLLM Jinja chat template (default: {THINKING_TOGGLE_TEMPLATE}).",
    )
    eval_parser.add_argument(
        "--hf-home",
        default=DEFAULT_HF_HOME,
        help=f"Container HF_HOME cache directory (default: {DEFAULT_HF_HOME}; pass /tmp/hf for 0 GB bucket cache).",
    )
    eval_parser.add_argument(
        "--run-id",
        default=DEFAULT_EVAL_RUN_ID,
        help=f"Output subdirectory under {BUCKET_MOUNT}/eval_holdout/ (default: {DEFAULT_EVAL_RUN_ID}).",
    )

    sweep_parser = subparsers.add_parser(
        "eval_lora_sweep",
        help=(
            "Evaluate multiple scaled E4B LoRA adapter candidates on holdout suites via vLLM "
            "--enable-lora with automatic /tmp local BF16 fold fallback."
        ),
    )
    _add_vllm_arguments(sweep_parser, default_temperature=0.0)
    sweep_parser.add_argument(
        "--base-model",
        default=DEFAULT_BASE_MODEL,
        help=f"Base model Hub ID or container path (default: {DEFAULT_BASE_MODEL}).",
    )
    sweep_parser.add_argument(
        "--eval-dataset",
        default=DEFAULT_EVAL_DATASET_REPO,
        help=f"HF Hub holdout evaluation dataset repo (default: {DEFAULT_EVAL_DATASET_REPO}).",
    )
    sweep_parser.add_argument(
        "--chat-template",
        default=THINKING_TOGGLE_TEMPLATE,
        help=f"Container path to vLLM Jinja chat template (default: {THINKING_TOGGLE_TEMPLATE}).",
    )
    sweep_parser.add_argument(
        "--hf-home",
        default=DEFAULT_HF_HOME,
        help=f"Container HF_HOME cache directory (default: {DEFAULT_HF_HOME}).",
    )
    sweep_parser.add_argument(
        "--max-lora-rank",
        type=int,
        default=DEFAULT_LORA_SWEEP_MAX_RANK,
        help=f"vLLM --max-lora-rank for primary LoRA serving (default: {DEFAULT_LORA_SWEEP_MAX_RANK}).",
    )
    sweep_parser.add_argument(
        "--candidate",
        action="append",
        default=None,
        help=(
            "Repeatable candidate spec 'tag=/container/adapter/path[@alpha_scale]' "
            "(default: 4 GRPO v2 E4B candidates: ckpt200, ckpt200_a05, ckpt277_a05, ckpt277_a035)."
        ),
    )
    sweep_parser.add_argument(
        "--run-id",
        default=DEFAULT_LORA_SWEEP_RUN_ID,
        help=f"Output subdirectory under {BUCKET_MOUNT}/eval_holdout/ (default: {DEFAULT_LORA_SWEEP_RUN_ID}).",
    )

    rollout_parser = subparsers.add_parser(
        "collect_student_rollouts",
        help=(
            "Materialize env_grpo tasks, serve Gemma-4 E4B via local vLLM 0.32.0 on HF Jobs, "
            "and collect K=6 verified Student rollouts into the Storage Bucket."
        ),
    )
    _add_vllm_arguments(
        rollout_parser,
        default_temperature=1.0,
        default_max_model_len=DEFAULT_ROLLOUT_MAX_MODEL_LEN,
        default_concurrency=DEFAULT_ROLLOUT_CONCURRENCY,
    )
    rollout_parser.add_argument(
        "--model",
        default=DEFAULT_SFT_MODEL,
        help=f"Student model Hub ID or container path to serve via vLLM (default: {DEFAULT_SFT_MODEL}).",
    )
    rollout_parser.add_argument(
        "--served-model-name",
        default=DEFAULT_VLLM_SERVED_SFT_NAME,
        help=f"OpenAI served model identifier for vLLM (default: {DEFAULT_VLLM_SERVED_SFT_NAME}).",
    )
    rollout_parser.add_argument(
        "--chat-template",
        default=THINKING_TOGGLE_TEMPLATE,
        help=f"Container path to vLLM Jinja chat template (default: {THINKING_TOGGLE_TEMPLATE}).",
    )
    rollout_parser.add_argument(
        "--hf-home",
        default=DEFAULT_HF_HOME,
        help=f"Container HF_HOME cache directory (default: {DEFAULT_HF_HOME}; pass /tmp/hf for 0 GB bucket cache).",
    )
    rollout_parser.add_argument(
        "--run-id",
        default=DEFAULT_ROLLOUT_RUN_ID,
        help=f"Output subdirectory under {BUCKET_MOUNT}/rollouts/ (default: {DEFAULT_ROLLOUT_RUN_ID}).",
    )
    rollout_parser.add_argument(
        "--hub-dataset",
        default=DEFAULT_HUB_TRAIN_REPO,
        help=f"Hub task dataset repo to materialize (default: {DEFAULT_HUB_TRAIN_REPO}).",
    )
    rollout_parser.add_argument(
        "--hub-dataset-config",
        default=DEFAULT_ROLLOUT_TASKS_CONFIG,
        help=f"Hub task dataset config to materialize (default: {DEFAULT_ROLLOUT_TASKS_CONFIG}).",
    )
    rollout_parser.add_argument(
        "--n-samples",
        type=int,
        default=6,
        help="Student completions sampled per task (default: 6).",
    )
    rollout_parser.add_argument(
        "--top-p",
        type=float,
        default=DEFAULT_ROLLOUT_TOP_P,
        help=f"Top-p nucleus sampling cutoff forwarded to generate_rollouts.py (default: {DEFAULT_ROLLOUT_TOP_P}).",
    )
    rollout_parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_ROLLOUT_TOP_K,
        help=f"Top-k sampling cutoff forwarded to generate_rollouts.py (default: {DEFAULT_ROLLOUT_TOP_K}).",
    )
    rollout_parser.add_argument(
        "--run-timeout",
        type=float,
        default=DEFAULT_ROLLOUT_RUN_TIMEOUT,
        help=f"CVerifier test binary run timeout seconds (default: {DEFAULT_ROLLOUT_RUN_TIMEOUT}).",
    )
    rollout_parser.add_argument(
        "--batch-n",
        action="store_true",
        help="Use 1 shared-prefill API call per task with n=K (--student-batch-n).",
    )
    rollout_parser.add_argument(
        "--skip-special-tokens",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override vLLM skip_special_tokens (use --no-skip-special-tokens for Thinking-ON).",
    )
    rollout_parser.add_argument(
        "--thinking-on",
        action="store_true",
        help=(
            "Shortcut enabling gemma4-text-thinking-on.jinja, skip_special_tokens=False, "
            "and a fail-fast Thinking-ON startup probe."
        ),
    )

    smoke_grpo_parser = subparsers.add_parser(
        "smoke_offline_grpo",
        help="Run a quick 3-step E4B Offline GRPO smoke test verifying Hub dataset read and bucket checkpoint save.",
    )
    _add_offline_grpo_shared_arguments(smoke_grpo_parser)
    smoke_grpo_parser.add_argument(
        "--max-steps",
        type=int,
        default=3,
        help="Number of smoke Offline GRPO training steps (default: 3).",
    )

    train_grpo_parser = subparsers.add_parser(
        "train_offline_grpo_e4b",
        help=(
            "Run Stage-2 Base-anchored Gemma-4 E4B Offline GRPO (LoRA) with optional streaming merge "
            "and private Hub push."
        ),
    )
    _add_offline_grpo_shared_arguments(train_grpo_parser)
    train_grpo_parser.add_argument(
        "--merge-lora",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Merge Stage-2 Offline GRPO LoRA adapters via merge_sft_lora.py --streaming (default: enabled).",
    )
    train_grpo_parser.add_argument(
        "--merged-name",
        default=DEFAULT_OFFLINE_GRPO_MERGED_NAME,
        help=(
            f"Merged checkpoint directory name under {BUCKET_MOUNT}/checkpoints/ "
            f"(default: {DEFAULT_OFFLINE_GRPO_MERGED_NAME})."
        ),
    )
    train_grpo_parser.add_argument(
        "--merge-dtype",
        choices=VALID_MERGE_DTYPES,
        default="bfloat16",
        help="Merged checkpoint tensor dtype (default: bfloat16).",
    )
    train_grpo_parser.add_argument(
        "--overwrite-output-dir",
        action="store_true",
        help="Pass --overwrite_output_dir=true to Halo Offline GRPO.",
    )
    train_grpo_parser.add_argument(
        "--push-to-hub",
        action="store_true",
        help="Upload the final (or merged) checkpoint to a PRIVATE Hugging Face Hub model repository.",
    )
    train_grpo_parser.add_argument(
        "--hub-model-id",
        default=None,
        help=(
            "Target private Hub model repo '<owner>/<name>' "
            f"(required with --push-to-hub, e.g. {DEFAULT_OFFLINE_GRPO_HUB_MODEL_ID})."
        ),
    )

    merge_parser = subparsers.add_parser(
        "merge_and_push",
        help=(
            "Merge an existing PEFT LoRA checkpoint in local POSIX /tmp (avoiding FUSE os.replace "
            "errors) and optionally upload privately to Hugging Face Hub."
        ),
    )
    _add_common_job_arguments(
        merge_parser,
        flavor_choices=(*FLAVOR_SPECS, *MERGE_EXTRA_FLAVORS),
    )
    merge_parser.add_argument(
        "--adapter-dir",
        default=DEFAULT_MERGE_ADAPTER_DIR,
        help=(
            "Container path to a PEFT checkpoint directory or parent directory containing "
            f"checkpoint-<N> subdirs (default: {DEFAULT_MERGE_ADAPTER_DIR})."
        ),
    )
    merge_parser.add_argument(
        "--merged-name",
        default=DEFAULT_OFFLINE_GRPO_MERGED_NAME,
        help=(
            "Merged directory name under /tmp (and /outputs/checkpoints/ when not pushing to Hub) "
            f"(default: {DEFAULT_OFFLINE_GRPO_MERGED_NAME})."
        ),
    )
    merge_parser.add_argument(
        "--dtype",
        dest="merge_dtype",
        choices=VALID_MERGE_DTYPES,
        default="bfloat16",
        help="Merged checkpoint tensor dtype (default: bfloat16).",
    )
    merge_parser.add_argument(
        "--streaming",
        dest="merge_streaming",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use Halo shard-by-shard streaming LoRA merge (default: True).",
    )
    merge_parser.add_argument(
        "--lora-alpha-scale",
        type=float,
        default=1.0,
        help="Optional multiplicative scale applied to lora_alpha before merging (default: 1.0).",
    )
    merge_parser.add_argument(
        "--push-to-hub",
        action="store_true",
        help="Upload the merged checkpoint from /tmp to a PRIVATE Hugging Face Hub model repository.",
    )
    merge_parser.add_argument(
        "--hub-model-id",
        default=None,
        help=(
            "Target private Hub model repo '<owner>/<name>' "
            f"(required with --push-to-hub, e.g. {DEFAULT_OFFLINE_GRPO_HUB_MODEL_ID})."
        ),
    )
    merge_parser.add_argument(
        "--save-to-bucket",
        action="store_true",
        help="Also copy clean non-temp merged files into /outputs/checkpoints/<merged_name> when pushing to Hub.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for launching Gemma-4 E4B/26B jobs on Hugging Face Jobs."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        raw_candidates = getattr(args, "candidate", None)
        parsed_candidates = (
            [parse_lora_sweep_candidate(spec) for spec in raw_candidates]
            if raw_candidates
            else None
        )
        cmd = build_hf_job_command(
            mode=args.mode,
            variant=getattr(args, "variant", "lora"),
            flavor=args.flavor,
            bucket=args.bucket,
            repo_url=args.repo_url,
            branch=args.branch,
            use_github_secret=not args.no_github_secret,
            timeout=args.timeout,
            job_name=args.job_name,
            output_name=getattr(args, "output_name", None),
            max_steps=getattr(args, "max_steps", 3),
            merge_lora=getattr(args, "merge_lora", True),
            merged_name=getattr(args, "merged_name", None),
            merge_dtype=getattr(args, "merge_dtype", "bfloat16"),
            merge_streaming=getattr(args, "merge_streaming", True),
            lora_alpha_scale=getattr(args, "lora_alpha_scale", 1.0),
            adapter_dir=getattr(args, "adapter_dir", DEFAULT_MERGE_ADAPTER_DIR),
            save_to_bucket=getattr(args, "save_to_bucket", False),
            report_to=getattr(args, "report_to", "none"),
            overwrite_output_dir=getattr(args, "overwrite_output_dir", False),
            push_to_hub=getattr(args, "push_to_hub", False),
            hub_model_id=getattr(args, "hub_model_id", None),
            hub_dataset=getattr(args, "hub_dataset", DEFAULT_HUB_TRAIN_REPO),
            hub_dataset_config=getattr(args, "hub_dataset_config", None),
            config_path=getattr(args, "config", None),
            model_name_or_path=getattr(args, "model_name_or_path", None),
            extra_overrides=getattr(args, "extra_override", ()),
            sft_model=getattr(args, "sft_model", DEFAULT_SFT_MODEL),
            served_sft_name=getattr(args, "served_sft_name", DEFAULT_VLLM_SERVED_SFT_NAME),
            base_model=getattr(args, "base_model", DEFAULT_BASE_MODEL),
            include_base=getattr(args, "include_base", True),
            eval_dataset=getattr(args, "eval_dataset", DEFAULT_EVAL_DATASET_REPO),
            model=getattr(args, "model", DEFAULT_SFT_MODEL),
            served_model_name=getattr(args, "served_model_name", DEFAULT_VLLM_SERVED_SFT_NAME),
            chat_template=getattr(args, "chat_template", THINKING_TOGGLE_TEMPLATE),
            hf_home=getattr(args, "hf_home", DEFAULT_HF_HOME),
            run_id=getattr(args, "run_id", None),
            n_samples=getattr(args, "n_samples", 6),
            max_model_len=getattr(args, "max_model_len", None),
            max_tokens=getattr(args, "max_tokens", DEFAULT_VLLM_MAX_TOKENS),
            temperature=getattr(args, "temperature", None),
            top_p=getattr(args, "top_p", DEFAULT_ROLLOUT_TOP_P),
            top_k=getattr(args, "top_k", DEFAULT_ROLLOUT_TOP_K),
            run_timeout=getattr(args, "run_timeout", DEFAULT_ROLLOUT_RUN_TIMEOUT),
            concurrency=getattr(args, "concurrency", None),
            gpu_memory_utilization=getattr(args, "gpu_memory_utilization", DEFAULT_VLLM_GPU_MEM_UTIL),
            limit=getattr(args, "limit", None),
            lora_candidates=parsed_candidates,
            max_lora_rank=getattr(args, "max_lora_rank", DEFAULT_LORA_SWEEP_MAX_RANK),
            batch_n=bool(getattr(args, "batch_n", False)),
            skip_special_tokens=getattr(args, "skip_special_tokens", None),
            thinking_on=bool(getattr(args, "thinking_on", False)),
            detach=not args.no_detach,
            ssh=args.ssh,
        )
    except ValueError as exc:
        parser.error(str(exc))
    return run_hf_job(cmd, dry_run=args.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
