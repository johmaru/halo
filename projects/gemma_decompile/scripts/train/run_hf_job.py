#!/usr/bin/env python
"""Launch Gemma-4 E4B SFT jobs on Hugging Face Jobs using prebuilt Halo 1.3.0 images.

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
import re
import shlex
import subprocess
import sys
from collections.abc import Callable, Sequence
from typing import Any, TextIO
from urllib.parse import urlparse

HALO_HOPPER_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
HALO_BLACKWELL_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"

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
DEFAULT_MERGED_NAME = "sft-gemma4-e4b-merged"
HUB_UPLOAD_IGNORE_PATTERNS: tuple[str, ...] = (
    ".tmp*",
    "*/.tmp*",
    "*.tmp",
    ".fuse_hidden*",
    "*/.fuse_hidden*",
)

VALID_MODES: tuple[str, ...] = ("smoke_sft", "train_sft_e4b")
VALID_VARIANTS: tuple[str, ...] = ("lora", "full")
VALID_MERGE_DTYPES: tuple[str, ...] = ("bfloat16", "float16", "float32")
VALID_REPORT_TO: frozenset[str] = frozenset({"none", "wandb", "tensorboard", "clearml", "all"})

SFT_CONFIGS: dict[str, str] = {
    "lora": f"{LOCAL_PROJECT_DIR}/configs/halo/sft_gemma4_e4b_lora.yaml",
    "full": f"{LOCAL_PROJECT_DIR}/configs/halo/sft_gemma4_e4b_full.yaml",
}

DEFAULT_TIMEOUTS: dict[str, str] = {
    "smoke_sft": "30m",
    "train_sft_e4b": "4h",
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

_BRANCH_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]*$")
_HUB_REPO_RE = re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$")
_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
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


def resolve_flavor_spec(flavor: str) -> tuple[str, int]:
    """Return ``(halo_image, nproc)`` for a supported Hugging Face Jobs hardware flavor."""
    if flavor not in FLAVOR_SPECS:
        valid = ", ".join(FLAVOR_SPECS)
        raise ValueError(f"Unsupported HF Jobs flavor {flavor!r}; expected one of: {valid}")
    return FLAVOR_SPECS[flavor]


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


def validate_timeout(timeout: str) -> str:
    """Validate an HF Jobs timeout duration such as ``30m`` or ``4h``."""
    if not _TIMEOUT_RE.fullmatch(timeout):
        raise ValueError(f"Invalid timeout {timeout!r}; expected e.g. '30m', '2h', '6h'")
    return timeout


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
) -> list[str]:
    """Build shell lines to sparsely clone ``projects/gemma_decompile`` into ``/workspace``.

    Reads ``GITHUB_TOKEN`` inside the container via Python's ``os.environ`` (never shell
    ``$GITHUB_TOKEN`` / ``${GITHUB_TOKEN}``, which ``hf jobs run`` expands client-side into
    the Job spec) and passes an ephemeral ``http.extraHeader`` via ``GIT_CONFIG_*`` env vars
    so tokens never appear in Job specs, CLI arguments, URLs, logs, or ``.git/config``.
    """
    validate_repo_url(repo_url)
    validate_branch(branch)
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
        shlex.join(["python", "-c", code]),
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
    nproc: int = 1,
    max_steps: int | None = None,
    report_to: str = "none",
    overwrite_output_dir: bool = False,
    force_sdpa: bool = False,
    extra_overrides: Sequence[str] = (),
) -> list[str]:
    """Build the in-container ``halo launch sft`` command for Gemma-4 E4B."""
    validate_variant(variant)
    clean_report_to = validate_report_to(report_to)
    overrides = validate_extra_overrides(extra_overrides)
    if nproc < 1:
        raise ValueError(f"nproc must be >= 1, got {nproc}")
    if max_steps is not None and max_steps < 1:
        raise ValueError(f"max_steps must be >= 1, got {max_steps}")

    config_path = SFT_CONFIGS[variant]
    cmd = ["halo", "launch", "sft", config_path]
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
) -> list[str]:
    """Build the in-container ``merge_sft_lora.py`` command for Stage-1 LoRA merging.

    Defaults to ``--streaming`` so Halo folds LoRA weights shard-by-shard using only a zero-RAM
    meta shell (avoiding full-model RAM spikes and sub-model attention quirks).
    """
    if dtype not in VALID_MERGE_DTYPES:
        raise ValueError(f"Unsupported merge dtype {dtype!r}; expected one of {VALID_MERGE_DTYPES}")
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
    merged_name: str = DEFAULT_MERGED_NAME,
    merge_dtype: str = "bfloat16",
    report_to: str = "none",
    overwrite_output_dir: bool = False,
    push_to_hub: bool = False,
    hub_model_id: str | None = None,
    hub_dataset: str = DEFAULT_HUB_TRAIN_REPO,
    hub_dataset_config: str = DEFAULT_HUB_TRAIN_CONFIG,
    extra_overrides: Sequence[str] = (),
) -> str:
    """Build the POSIX bash script executed inside the HF Jobs Halo container."""
    validate_mode(mode)
    validate_variant(variant)
    _, nproc = resolve_flavor_spec(flavor)
    clean_report_to = validate_report_to(report_to)
    if mode == "smoke_sft" and (push_to_hub or hub_model_id):
        raise ValueError("smoke_sft does not support pushing checkpoints to Hugging Face Hub")
    if push_to_hub and not hub_model_id:
        raise ValueError("--push-to-hub requires --hub-model-id '<owner>/<name>'")
    if hub_model_id and not push_to_hub:
        raise ValueError("--hub-model-id requires --push-to-hub to confirm private Hub upload")
    if hub_model_id:
        validate_hub_repo_id(hub_model_id, label="hub_model_id")

    resolved_out_name = output_name or (
        "smoke-sft-gemma4-e4b" if mode == "smoke_sft" else f"sft-gemma4-e4b-{variant}"
    )
    validate_safe_name(resolved_out_name, label="output_name")
    validate_safe_name(merged_name, label="merged_name")

    out_dir = f"{BUCKET_MOUNT}/checkpoints/{resolved_out_name}"
    force_sdpa = flavor.startswith("rtx-pro-6000")

    lines: list[str] = [
        f"mkdir -p {BUCKET_MOUNT}/hf {BUCKET_MOUNT}/checkpoints /tmp/hf_datasets",
        *build_git_sync_commands(repo_url=repo_url, branch=branch),
    ]

    if mode == "smoke_sft":
        if max_steps < 1:
            raise ValueError(f"max_steps must be >= 1, got {max_steps}")
        lines.append(
            shlex.join(
                build_hub_dataset_check_command(
                    hub_dataset=hub_dataset,
                    hub_dataset_config=hub_dataset_config,
                )
            )
        )
        sft_cmd = build_sft_launch_command(
            variant=variant,
            output_dir=out_dir,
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

    sft_cmd = build_sft_launch_command(
        variant=variant,
        output_dir=out_dir,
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

    upload_dir_shell_expr = '"${LATEST_CKPT}"'
    if variant == "lora" and merge_lora:
        merged_dir = f"{BUCKET_MOUNT}/checkpoints/{merged_name}"
        merge_cmd = build_merge_lora_command(
            adapter_dir="__LATEST_CKPT__",
            output_dir=merged_dir,
            dtype=merge_dtype,
        )
        merge_line = shlex.join(merge_cmd).replace("__LATEST_CKPT__", '"${LATEST_CKPT}"')
        lines.append(merge_line)
        upload_dir_shell_expr = shlex.quote(merged_dir)

    if push_to_hub and hub_model_id:
        commit_msg = f"Upload Gemma-4 E4B SFT ({variant}) checkpoint from HF Jobs"
        push_cmd = build_private_hub_push_command(
            folder_path="__UPLOAD_DIR__",
            hub_model_id=hub_model_id,
            commit_message=commit_msg,
        )
        push_line = shlex.join(push_cmd).replace("__UPLOAD_DIR__", upload_dir_shell_expr)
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
    merged_name: str = DEFAULT_MERGED_NAME,
    merge_dtype: str = "bfloat16",
    report_to: str = "none",
    overwrite_output_dir: bool = False,
    push_to_hub: bool = False,
    hub_model_id: str | None = None,
    hub_dataset: str = DEFAULT_HUB_TRAIN_REPO,
    hub_dataset_config: str = DEFAULT_HUB_TRAIN_CONFIG,
    extra_overrides: Sequence[str] = (),
    detach: bool = True,
    ssh: bool = False,
    hf_cli: str = "hf",
) -> list[str]:
    """Build the full ``hf jobs run`` argv list for launching an E4B job on Hugging Face Jobs."""
    validate_mode(mode)
    validate_variant(variant)
    image, _ = resolve_flavor_spec(flavor)
    validate_hub_repo_id(bucket, label="bucket")
    clean_report_to = validate_report_to(report_to)
    resolved_timeout = validate_timeout(timeout or DEFAULT_TIMEOUTS[mode])
    resolved_job_name = job_name or (
        f"halo-e4b-smoke-{variant}-{flavor}"
        if mode == "smoke_sft"
        else f"halo-e4b-sft-{variant}-{flavor}"
    )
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
        report_to=clean_report_to,
        overwrite_output_dir=overwrite_output_dir,
        push_to_hub=push_to_hub,
        hub_model_id=hub_model_id,
        hub_dataset=hub_dataset,
        hub_dataset_config=hub_dataset_config,
        extra_overrides=extra_overrides,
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

    for key, value in DEFAULT_CONTAINER_ENV.items():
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


def _add_shared_arguments(parser: argparse.ArgumentParser) -> None:
    """Register CLI arguments shared across ``smoke_sft`` and ``train_sft_e4b``."""
    parser.add_argument(
        "--variant",
        choices=VALID_VARIANTS,
        default="lora",
        help="E4B SFT recipe variant (default: lora).",
    )
    parser.add_argument(
        "--flavor",
        choices=tuple(FLAVOR_SPECS),
        default=DEFAULT_FLAVOR,
        help=f"HF Jobs GPU flavor (default: {DEFAULT_FLAVOR}).",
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
        help="HF Jobs timeout duration (defaults: 30m for smoke_sft, 4h for train_sft_e4b).",
    )
    parser.add_argument(
        "--job-name",
        default=None,
        help="Optional HF Jobs display name (default: auto-generated from mode/variant/flavor).",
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


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for launching E4B jobs on Hugging Face Jobs."""
    parser = argparse.ArgumentParser(
        prog="projects/gemma_decompile/scripts/train/run_hf_job.py",
        description=(
            "Launch Gemma-4 E4B Halo 1.3.0 SFT jobs on Hugging Face Jobs ('hf jobs run') "
            "using prebuilt Amazon ECR images and a private HF Storage Bucket."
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
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for launching Gemma-4 E4B jobs on Hugging Face Jobs."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        cmd = build_hf_job_command(
            mode=args.mode,
            variant=args.variant,
            flavor=args.flavor,
            bucket=args.bucket,
            repo_url=args.repo_url,
            branch=args.branch,
            use_github_secret=not args.no_github_secret,
            timeout=args.timeout,
            job_name=args.job_name,
            output_name=args.output_name,
            max_steps=getattr(args, "max_steps", 3),
            merge_lora=getattr(args, "merge_lora", True),
            merged_name=getattr(args, "merged_name", DEFAULT_MERGED_NAME),
            merge_dtype=getattr(args, "merge_dtype", "bfloat16"),
            report_to=args.report_to,
            overwrite_output_dir=getattr(args, "overwrite_output_dir", False),
            push_to_hub=getattr(args, "push_to_hub", False),
            hub_model_id=getattr(args, "hub_model_id", None),
            hub_dataset=getattr(args, "hub_dataset", DEFAULT_HUB_TRAIN_REPO),
            hub_dataset_config=getattr(args, "hub_dataset_config", DEFAULT_HUB_TRAIN_CONFIG),
            extra_overrides=args.extra_override,
            detach=not args.no_detach,
            ssh=args.ssh,
        )
    except ValueError as exc:
        parser.error(str(exc))
    return run_hf_job(cmd, dry_run=args.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
