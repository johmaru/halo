"""CPU unit tests for the Hugging Face Jobs E4B launcher (``run_hf_job.py``)."""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import pytest
import yaml
from scripts.train import modal_halo, run_hf_job

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _extract_secret_names(cmd: list[str]) -> list[str]:
    """Return every secret name passed via ``--secrets <NAME>`` in an ``hf jobs run`` argv."""
    secrets: list[str] = []
    for idx, token in enumerate(cmd):
        if token == "--secrets" and idx + 1 < len(cmd):
            secrets.append(cmd[idx + 1])
    return secrets


def _extract_env_map(cmd: list[str]) -> dict[str, str]:
    """Return ``KEY -> VALUE`` pairs passed via ``-e KEY=VALUE`` in an ``hf jobs run`` argv."""
    env_map: dict[str, str] = {}
    for idx, token in enumerate(cmd):
        if token == "-e" and idx + 1 < len(cmd):
            key, _, val = cmd[idx + 1].partition("=")
            env_map[key] = val
    return env_map


def test_smoke_sft_command_construction_defaults() -> None:
    cmd = run_hf_job.build_hf_job_command(mode="smoke_sft")

    assert cmd[:4] == ["hf", "jobs", "run", "--detach"]
    assert "--flavor" in cmd and cmd[cmd.index("--flavor") + 1] == "h200"
    assert "--timeout" in cmd and cmd[cmd.index("--timeout") + 1] == "30m"
    assert "--name" in cmd and cmd[cmd.index("--name") + 1] == "halo-e4b-smoke-lora-h200"
    assert "-v" in cmd and cmd[cmd.index("-v") + 1] == "hf://buckets/johmaru/halo-runs:/outputs"
    assert run_hf_job.HALO_HOPPER_IMAGE in cmd

    secrets = _extract_secret_names(cmd)
    assert secrets == ["HF_TOKEN", "GITHUB_TOKEN"]
    assert "WANDB_API_KEY" not in secrets

    env_map = _extract_env_map(cmd)
    assert env_map["HF_HOME"] == "/outputs/hf"
    assert env_map["HF_DATASETS_CACHE"] == "/tmp/hf_datasets"
    assert env_map["TMPDIR"] == "/tmp"
    assert env_map["HALO_DATASET_NUM_PROC"] == "1"
    assert env_map["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"
    assert env_map["HALO_IN_CONTAINER"] == "1"
    assert (
        env_map["PYTHONPATH"]
        == "/workspace/projects/gemma_decompile/scripts/train/halo_compat:/workspace:/workspace/projects/gemma_decompile/src"
    )

    sep_idx = cmd.index("--")
    assert cmd[sep_idx + 1 : sep_idx + 5] == ["bash", "-euo", "pipefail", "-c"]
    script = cmd[sep_idx + 5]

    assert "set -x" not in script
    assert "/outputs/tmp" not in script
    assert "/outputs/hf/datasets" not in script
    assert "/tmp/hf_datasets" in script
    assert "https://github.com/johmaru/halo-private.git" in script
    assert '"work"' in script
    assert '"sparse-checkout", "set", proj' in script
    assert 'os.environ.get("GITHUB_TOKEN", "")' in script
    assert "GIT_CONFIG_KEY_0" in script
    assert 'load_dataset_builder("johmaru/gemma-decompile-halo", "sft")' in script
    assert "halo launch sft projects/gemma_decompile/configs/halo/sft_gemma4_e4b_lora.yaml --" in script
    assert "--output_dir=/outputs/checkpoints/smoke-sft-gemma4-e4b" in script
    assert "--report_to=none" in script
    assert "--max_steps=3" in script
    assert "--save_steps=3" in script
    assert "--eval_steps=3" in script
    assert "--overwrite_output_dir=true" in script
    assert "LATEST_CKPT=$(" in script
    assert 'Path("/outputs/checkpoints/smoke-sft-gemma4-e4b")' in script
    assert 'Smoke checkpoint verified at ${LATEST_CKPT}' in script
    assert "merge_sft_lora.py" not in script
    assert "upload_folder" not in script


def test_smoke_sft_blackwell_and_multigpu_flavors() -> None:
    blackwell_cmd = run_hf_job.build_hf_job_command(
        mode="smoke_sft",
        flavor="rtx-pro-6000",
        max_steps=5,
        hub_dataset="johmaru/gemma-decompile-halo",
        hub_dataset_config="sft",
    )
    assert run_hf_job.HALO_BLACKWELL_IMAGE in blackwell_cmd
    blackwell_script = blackwell_cmd[-1]
    assert "--attn_implementation=sdpa" in blackwell_script
    assert "--max_steps=5" in blackwell_script
    assert "--nproc" not in blackwell_script

    multi_cmd = run_hf_job.build_hf_job_command(
        mode="smoke_sft",
        flavor="h200x4",
        extra_overrides=("--dataloader_num_workers=0",),
    )
    assert run_hf_job.HALO_HOPPER_IMAGE in multi_cmd
    multi_script = multi_cmd[-1]
    assert "--nproc 4" in multi_script
    assert "--dataloader_num_workers=0" in multi_script


def test_train_sft_e4b_lora_with_merge_and_optional_private_hub_push() -> None:
    cmd_no_push = run_hf_job.build_hf_job_command(
        mode="train_sft_e4b",
        variant="lora",
        merge_lora=True,
    )
    assert "--timeout" in cmd_no_push and cmd_no_push[cmd_no_push.index("--timeout") + 1] == "4h"
    script_no_push = cmd_no_push[-1]
    assert "projects/gemma_decompile/configs/halo/sft_gemma4_e4b_lora.yaml" in script_no_push
    assert "--output_dir=/outputs/checkpoints/sft-gemma4-e4b-lora" in script_no_push
    assert "--report_to=none" in script_no_push
    assert "--max_steps=" not in script_no_push
    assert "LATEST_CKPT=$(" in script_no_push
    assert 'Path("/outputs/checkpoints/sft-gemma4-e4b-lora")' in script_no_push
    assert "/workspace/projects/gemma_decompile/scripts/train/merge_sft_lora.py" in script_no_push
    assert '--adapter-dir "${LATEST_CKPT}"' in script_no_push
    assert "--output-dir /tmp/sft-gemma4-e4b-merged" in script_no_push
    assert "--output-dir /outputs/checkpoints/sft-gemma4-e4b-merged" not in script_no_push
    assert "--halo-dir /workspace" in script_no_push
    assert "--streaming" in script_no_push
    assert "shutil.copyfile(p, target)" in script_no_push
    assert "/outputs/checkpoints/sft-gemma4-e4b-merged" in script_no_push
    assert "rm -rf /tmp/sft-gemma4-e4b-merged" in script_no_push
    assert "upload_folder" not in script_no_push

    cmd_push_merged = run_hf_job.build_hf_job_command(
        mode="train_sft_e4b",
        variant="lora",
        merge_lora=True,
        push_to_hub=True,
        hub_model_id="johmaru/gemma4-e4b-decompile-sft-merged",
    )
    script_push_merged = cmd_push_merged[-1]
    assert "--output-dir /tmp/sft-gemma4-e4b-merged" in script_push_merged
    assert (
        'create_repo(repo_id="johmaru/gemma4-e4b-decompile-sft-merged", repo_type="model", private=True, exist_ok=True)'
        in script_push_merged
    )
    assert "upload_folder(folder_path=folder," in script_push_merged
    assert (
        'ignore_patterns=[".tmp*", "*/.tmp*", "*.tmp", ".fuse_hidden*", "*/.fuse_hidden*"]'
        in script_push_merged
    )
    assert " /tmp/sft-gemma4-e4b-merged\n" in script_push_merged
    assert "shutil.copyfile(p, target)" not in script_push_merged
    assert script_push_merged.rstrip().endswith("rm -rf /tmp/sft-gemma4-e4b-merged")

    cmd_push_adapter = run_hf_job.build_hf_job_command(
        mode="train_sft_e4b",
        variant="lora",
        merge_lora=False,
        push_to_hub=True,
        hub_model_id="johmaru/gemma4-e4b-decompile-sft-lora",
    )
    script_push_adapter = cmd_push_adapter[-1]
    assert "merge_sft_lora.py" not in script_push_adapter
    assert "private=True" in script_push_adapter
    assert script_push_adapter.rstrip().endswith('"${LATEST_CKPT}"')


def test_train_sft_e4b_full_variant_skips_merge_and_supports_private_push() -> None:
    cmd = run_hf_job.build_hf_job_command(
        mode="train_sft_e4b",
        variant="full",
        flavor="h200x2",
        merge_lora=True,
        overwrite_output_dir=True,
        push_to_hub=True,
        hub_model_id="johmaru/gemma4-e4b-decompile-sft-full",
        report_to="wandb",
        use_github_secret=False,
        detach=False,
        ssh=True,
    )
    assert "--detach" not in cmd
    assert "--ssh" in cmd
    secrets = _extract_secret_names(cmd)
    assert secrets == ["HF_TOKEN", "WANDB_API_KEY"]

    script = cmd[-1]
    assert "projects/gemma_decompile/configs/halo/sft_gemma4_e4b_full.yaml" in script
    assert "--nproc 2" in script
    assert "--output_dir=/outputs/checkpoints/sft-gemma4-e4b-full" in script
    assert "--report_to=wandb" in script
    assert "--overwrite_output_dir=true" in script
    assert "LATEST_CKPT=$(" in script
    assert 'Path("/outputs/checkpoints/sft-gemma4-e4b-full")' in script
    assert "merge_sft_lora.py" not in script
    assert "private=True" in script
    assert script.rstrip().endswith('"${LATEST_CKPT}"')


def test_latest_checkpoint_resolver_handles_numeric_steps_direct_and_missing(tmp_path: Path) -> None:
    code = run_hf_job.build_resolve_latest_checkpoint_code(str(tmp_path))

    # Empty output_dir must fail loudly.
    proc_empty = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc_empty.returncode != 0
    assert "No valid checkpoint found" in proc_empty.stderr

    # Numeric step sorting: checkpoint-100 must beat checkpoint-50 (and incomplete checkpoint-200 is ignored).
    for name, has_marker in (("checkpoint-50", True), ("checkpoint-100", True), ("checkpoint-200", False)):
        ckpt_dir = tmp_path / name
        ckpt_dir.mkdir()
        if has_marker:
            (ckpt_dir / "adapter_config.json").write_text("{}", encoding="utf-8")

    proc_steps = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc_steps.returncode == 0
    assert Path(proc_steps.stdout.strip()) == tmp_path / "checkpoint-100"

    # Direct checkpoint directory fallback when no checkpoint-<N> subdirectories exist.
    direct_dir = tmp_path / "direct_only"
    direct_dir.mkdir()
    (direct_dir / "config.json").write_text("{}", encoding="utf-8")
    code_direct = run_hf_job.build_resolve_latest_checkpoint_code(str(direct_dir))
    proc_direct = subprocess.run([sys.executable, "-c", code_direct], capture_output=True, text=True, check=False)
    assert proc_direct.returncode == 0
    assert Path(proc_direct.stdout.strip()) == direct_dir


def test_dry_run_skips_subprocess_and_never_leaks_secrets(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    sentinel_hf = "hf_SUPER_SECRET_TOKEN_12345"
    sentinel_gh = "ghp_SUPER_SECRET_GITHUB_67890"
    sentinel_wb = "wandb_SUPER_SECRET_KEY_ABCDE"
    monkeypatch.setenv("HF_TOKEN", sentinel_hf)
    monkeypatch.setenv("GITHUB_TOKEN", sentinel_gh)
    monkeypatch.setenv("WANDB_API_KEY", sentinel_wb)

    called: list[Any] = []

    def _forbid_run(*args: Any, **kwargs: Any) -> Any:
        called.append((args, kwargs))
        raise AssertionError("subprocess.run must not be called in --dry-run mode")

    monkeypatch.setattr(subprocess, "run", _forbid_run)

    rc = run_hf_job.main(
        [
            "train_sft_e4b",
            "--variant",
            "lora",
            "--report-to",
            "wandb",
            "--push-to-hub",
            "--hub-model-id",
            "johmaru/gemma4-e4b-sft-private",
            "--dry-run",
        ]
    )
    assert rc == 0
    assert called == []

    captured = capsys.readouterr()
    assert captured.out.startswith("[DRY-RUN] hf jobs run ")
    assert "--secrets HF_TOKEN" in captured.out
    assert "--secrets GITHUB_TOKEN" in captured.out
    assert "--secrets WANDB_API_KEY" in captured.out
    for secret in (sentinel_hf, sentinel_gh, sentinel_wb):
        assert secret not in captured.out
        assert secret not in captured.err


def test_hf_job_command_never_exposes_or_expands_secret_env_vars(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sentinel_gh = "gho_SECRET_TEST_12345"
    sentinel_hf = "hf_SECRET_TEST_12345"
    sentinel_wb = "wandb_SECRET_TEST_12345"
    sentinel_pypath = "/local/host/pythonpath/must_not_expand"
    monkeypatch.setenv("GITHUB_TOKEN", sentinel_gh)
    monkeypatch.setenv("HF_TOKEN", sentinel_hf)
    monkeypatch.setenv("WANDB_API_KEY", sentinel_wb)
    monkeypatch.setenv("PYTHONPATH", sentinel_pypath)

    commands = [
        run_hf_job.build_hf_job_command(mode="smoke_sft", variant="lora"),
        run_hf_job.build_hf_job_command(
            mode="train_sft_e4b",
            variant="lora",
            report_to="wandb",
            push_to_hub=True,
            hub_model_id="johmaru/gemma4-e4b-private",
        ),
        run_hf_job.build_hf_job_command(mode="eval_holdout"),
        run_hf_job.build_hf_job_command(mode="eval_lora_sweep"),
        run_hf_job.build_hf_job_command(mode="collect_student_rollouts"),
        run_hf_job.build_hf_job_command(mode="smoke_offline_grpo"),
        run_hf_job.build_hf_job_command(
            mode="train_offline_grpo_e4b",
            report_to="wandb",
            push_to_hub=True,
            hub_model_id="johmaru/gemma4-e4b-decompile-grpo-merged",
        ),
        run_hf_job.build_hf_job_command(
            mode="merge_and_push",
            adapter_dir="/outputs/checkpoints/offline-grpo-gemma4-e4b-lora/checkpoint-591",
            merged_name="offline-grpo-gemma4-e4b-merged",
            push_to_hub=True,
            hub_model_id="johmaru/gemma4-e4b-decompile-grpo-merged",
        ),
    ]
    assert len(commands) == len(run_hf_job.VALID_MODES) == 8
    forbidden_substrings = (
        "$GITHUB_TOKEN",
        "${GITHUB_TOKEN}",
        "${GITHUB_TOKEN:-}",
        "$HF_TOKEN",
        "${HF_TOKEN}",
        "$WANDB_API_KEY",
        "${WANDB_API_KEY}",
        "$PYTHONPATH",
        "${PYTHONPATH}",
        sentinel_gh,
        sentinel_hf,
        sentinel_wb,
        sentinel_pypath,
    )
    for cmd in commands:
        rendered = run_hf_job.format_command(cmd)
        for forbidden in forbidden_substrings:
            assert forbidden not in rendered
        for arg in cmd:
            for forbidden in forbidden_substrings:
                assert forbidden not in arg
            # Simulate client-side $VAR / ${VAR} expansion done by `hf jobs run`.
            assert os.path.expandvars(arg) == arg
        script = cmd[-1]
        shell_vars = set(re.findall(r"\$\{?[A-Za-z_][A-Za-z0-9_]*\}?", script))
        assert shell_vars <= {"${LATEST_CKPT}", "${VLLM_PID}", "${VLLM_READY}", "${LORA_SERVE_OK}"}


def test_private_hub_push_command_compiles_and_passes_ignore_patterns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected_patterns = [
        ".tmp*",
        "*/.tmp*",
        "*.tmp",
        ".fuse_hidden*",
        "*/.fuse_hidden*",
    ]
    assert list(run_hf_job.HUB_UPLOAD_IGNORE_PATTERNS) == expected_patterns
    assert run_hf_job.HUB_UPLOAD_IGNORE_PATTERNS == modal_halo.HUB_UPLOAD_IGNORE_PATTERNS

    cmd = run_hf_job.build_private_hub_push_command(
        folder_path="/outputs/checkpoints/sft-gemma4-e4b-merged",
        hub_model_id="johmaru/gemma4-e4b-decompile-sft-merged",
        commit_message="Upload Stage-1 SFT merged checkpoint",
    )
    assert cmd[:2] == ["python", "-c"]
    assert cmd[3] == "/outputs/checkpoints/sft-gemma4-e4b-merged"
    code = cmd[2]
    compile(code, "<hub-push>", "exec")

    calls: dict[str, Any] = {}

    class _FakeHfApi:
        def create_repo(self, **kwargs: Any) -> None:
            calls["create_repo"] = kwargs

        def upload_folder(self, **kwargs: Any) -> None:
            calls["upload_folder"] = kwargs

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(HfApi=_FakeHfApi))
    monkeypatch.setattr(sys, "argv", ["<hub-push>", cmd[3]])
    exec(code, {})

    assert calls["create_repo"] == {
        "repo_id": "johmaru/gemma4-e4b-decompile-sft-merged",
        "repo_type": "model",
        "private": True,
        "exist_ok": True,
    }
    assert calls["upload_folder"] == {
        "folder_path": "/outputs/checkpoints/sft-gemma4-e4b-merged",
        "repo_id": "johmaru/gemma4-e4b-decompile-sft-merged",
        "repo_type": "model",
        "commit_message": "Upload Stage-1 SFT merged checkpoint",
        "ignore_patterns": expected_patterns,
    }


def test_git_sync_snippet_compiles_and_sets_ephemeral_git_config_env(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    lines = run_hf_job.build_git_sync_commands(
        repo_url="https://github.com/johmaru/halo-private.git",
        branch="work",
    )
    assert len(lines) == 2
    argv = shlex.split(lines[0])
    assert argv[:2] == ["python", "-c"]
    code = argv[2]
    compile(code, "<git-sync>", "exec")

    recorded_calls: list[tuple[list[str], dict[str, str]]] = []

    def _fake_run(cmd: list[str], *, check: bool = False, env: dict[str, str] | None = None) -> None:
        assert check is True
        assert env is not None
        recorded_calls.append((cmd, dict(env)))
        if cmd[:2] == ["git", "clone"]:
            dest_proj = Path(cmd[-1]) / run_hf_job.LOCAL_PROJECT_DIR
            dest_proj.mkdir(parents=True, exist_ok=True)
            (dest_proj / "marker.txt").write_text("ok", encoding="utf-8")

    monkeypatch.setenv("GITHUB_TOKEN", "gho_SECRET_TEST_12345")
    monkeypatch.setattr(subprocess, "run", _fake_run)
    dest_dir = tmp_path / "workspace" / run_hf_job.LOCAL_PROJECT_DIR
    tmp_clone = tmp_path / "halo-repo"
    patched_code = code.replace('"/tmp/halo-repo"', repr(str(tmp_clone))).replace(
        f'"{run_hf_job.REMOTE_PROJECT_DIR}"', repr(str(dest_dir))
    )
    exec(patched_code, {})

    assert len(recorded_calls) == 2
    clone_cmd, clone_env = recorded_calls[0]
    assert clone_cmd[:3] == ["git", "clone", "--depth"]
    assert clone_env["GIT_TERMINAL_PROMPT"] == "0"
    assert clone_env["GIT_CONFIG_COUNT"] == "1"
    assert clone_env["GIT_CONFIG_KEY_0"] == "http.extraHeader"
    assert clone_env["GIT_CONFIG_VALUE_0"].startswith("AUTHORIZATION: basic ")
    assert "gho_SECRET_TEST_12345" not in " ".join(clone_cmd)
    assert (dest_dir / "marker.txt").read_text(encoding="utf-8") == "ok"
    assert not tmp_clone.exists()


def test_non_dry_run_executes_subprocess_and_propagates_exit_code(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    captured_calls: list[tuple[list[str], bool]] = []

    def _fake_run(cmd: list[str], *, check: bool = False) -> subprocess.CompletedProcess[str]:
        captured_calls.append((cmd, check))
        return subprocess.CompletedProcess(args=cmd, returncode=7)

    monkeypatch.setattr(subprocess, "run", _fake_run)
    rc = run_hf_job.main(["smoke_sft", "--variant", "lora", "--max-steps", "3"])
    assert rc == 7
    assert len(captured_calls) == 1
    invoked_cmd, invoked_check = captured_calls[0]
    assert invoked_check is False
    assert invoked_cmd[:3] == ["hf", "jobs", "run"]
    assert "--max_steps=3" in invoked_cmd[-1]
    assert "Submitting HF Job:" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"mode": "invalid_mode"}, "Unsupported mode"),
        ({"mode": "smoke_sft", "variant": "qlora"}, "Unsupported variant"),
        ({"mode": "smoke_sft", "flavor": "a100"}, "Unsupported HF Jobs flavor"),
        ({"mode": "smoke_sft", "branch": "../evil"}, "Invalid git branch"),
        ({"mode": "smoke_sft", "branch": "work; rm -rf /"}, "Invalid git branch"),
        ({"mode": "smoke_sft", "branch": "-leading-dash"}, "Invalid git branch"),
        ({"mode": "smoke_sft", "branch": "bad.lock"}, "Invalid git branch"),
        ({"mode": "smoke_sft", "repo_url": "http://github.com/johmaru/halo-private.git"}, "Invalid --repo-url"),
        (
            {"mode": "smoke_sft", "repo_url": "https://ghp_secret@github.com/johmaru/halo-private.git"},
            "Do not embed credentials",
        ),
        ({"mode": "smoke_sft", "bucket": "invalid-bucket-no-owner"}, "Invalid bucket"),
        ({"mode": "smoke_sft", "timeout": "forever"}, "Invalid timeout"),
        ({"mode": "smoke_sft", "max_steps": 0}, "max_steps must be >= 1"),
        ({"mode": "smoke_sft", "report_to": "none,wandb"}, "cannot be combined"),
        ({"mode": "smoke_sft", "extra_overrides": ("--hub_token=hf_abc",)}, "disallowed"),
        ({"mode": "smoke_sft", "extra_overrides": ("--hub-token=hf_abc",)}, "disallowed"),
        ({"mode": "smoke_sft", "extra_overrides": ("--push-to-hub=true",)}, "disallowed"),
        ({"mode": "smoke_sft", "extra_overrides": ("--hub-private-repo=false",)}, "disallowed"),
        ({"mode": "smoke_sft", "push_to_hub": True, "hub_model_id": "johmaru/m"}, "smoke_sft does not support"),
        ({"mode": "train_sft_e4b", "push_to_hub": True}, "--push-to-hub requires --hub-model-id"),
        ({"mode": "train_sft_e4b", "hub_model_id": "johmaru/m"}, "--hub-model-id requires --push-to-hub"),
        ({"mode": "train_sft_e4b", "push_to_hub": True, "hub_model_id": "badrepo"}, "Invalid hub_model_id"),
        ({"mode": "eval_holdout", "push_to_hub": True, "hub_model_id": "johmaru/m"}, "eval_holdout does not support"),
        ({"mode": "eval_holdout", "sft_model": "bad model; rm -rf /"}, "Invalid sft_model"),
        ({"mode": "eval_holdout", "base_model": "relative/bad/path"}, "Invalid base_model"),
        ({"mode": "eval_holdout", "run_id": "../escape"}, "Invalid run_id"),
        ({"mode": "eval_holdout", "max_model_len": 8192, "max_tokens": 8192}, "must be smaller than max_model_len"),
        ({"mode": "eval_holdout", "gpu_memory_utilization": 1.05}, "gpu_memory_utilization"),
        ({"mode": "eval_holdout", "temperature": -0.1}, "temperature must be >= 0.0"),
        ({"mode": "collect_student_rollouts", "n_samples": 0}, "n_samples must be >= 1"),
        ({"mode": "collect_student_rollouts", "model": "bad;cmd"}, "Invalid model"),
        ({"mode": "collect_student_rollouts", "top_p": 0.0}, "top_p must be in"),
        ({"mode": "collect_student_rollouts", "top_p": 1.2}, "top_p must be in"),
        ({"mode": "collect_student_rollouts", "top_k": -1}, "top_k must be >= 0"),
        ({"mode": "collect_student_rollouts", "run_timeout": 0.0}, "run_timeout must be > 0.0"),
        ({"mode": "collect_student_rollouts", "chat_template": "relative/template.jinja"}, "Invalid chat_template"),
        ({"mode": "collect_student_rollouts", "hf_home": "relative/hf"}, "Invalid hf_home"),
        ({"mode": "smoke_offline_grpo", "hf_home": "/tmp/../etc"}, "Invalid hf_home"),
        ({"mode": "train_offline_grpo_e4b", "hf_home": "relative/hf"}, "Invalid hf_home"),
        (
            {"mode": "smoke_offline_grpo", "push_to_hub": True, "hub_model_id": "johmaru/m"},
            "smoke_offline_grpo does not support",
        ),
        ({"mode": "smoke_offline_grpo", "max_steps": 0}, "max_steps must be >= 1"),
        ({"mode": "smoke_offline_grpo", "model_name_or_path": "bad;model"}, "Invalid model_name_or_path"),
        ({"mode": "smoke_offline_grpo", "config_path": "../evil.yaml"}, "Invalid config_path"),
        ({"mode": "train_offline_grpo_e4b", "config_path": "bad;cmd.yaml"}, "Invalid config_path"),
        ({"mode": "train_offline_grpo_e4b", "config_path": "not_yaml.txt"}, "Invalid config_path"),
        ({"mode": "train_offline_grpo_e4b", "push_to_hub": True}, "--push-to-hub requires --hub-model-id"),
        ({"mode": "train_offline_grpo_e4b", "hub_model_id": "johmaru/m"}, "--hub-model-id requires --push-to-hub"),
        (
            {"mode": "train_offline_grpo_e4b", "push_to_hub": True, "hub_model_id": "badrepo"},
            "Invalid hub_model_id",
        ),
        (
            {"mode": "merge_and_push", "adapter_dir": "relative/path"},
            "Invalid adapter_dir",
        ),
        (
            {"mode": "merge_and_push", "adapter_dir": "/outputs/../etc/passwd"},
            "Invalid adapter_dir",
        ),
        ({"mode": "merge_and_push", "push_to_hub": True}, "--push-to-hub requires --hub-model-id"),
        ({"mode": "merge_and_push", "hub_model_id": "johmaru/m"}, "--hub-model-id requires --push-to-hub"),
        (
            {"mode": "merge_and_push", "push_to_hub": True, "hub_model_id": "badrepo"},
            "Invalid hub_model_id",
        ),
    ],
)
def test_validation_rejects_invalid_arguments(kwargs: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        run_hf_job.build_hf_job_command(**kwargs)


@pytest.mark.parametrize(
    "argv",
    [
        ["unknown_mode"],
        ["smoke_sft", "--variant", "invalid"],
        ["smoke_sft", "--branch", "bad;branch"],
        ["train_sft_e4b", "--push-to-hub"],
        ["train_sft_e4b", "--hub-model-id", "johmaru/private-model"],
        ["eval_holdout", "--run-id", "../bad"],
        ["eval_holdout", "--max-model-len", "4096", "--max-tokens", "8192"],
        ["collect_student_rollouts", "--n-samples", "0"],
        ["collect_student_rollouts", "--top-p", "1.5"],
        ["collect_student_rollouts", "--run-timeout", "0"],
        ["collect_student_rollouts", "--chat-template", "relative/template.jinja"],
        ["collect_student_rollouts", "--hf-home", "relative/hf"],
        ["smoke_offline_grpo", "--hf-home", "../escape"],
        ["train_offline_grpo_e4b", "--hf-home", "relative/hf"],
        ["smoke_offline_grpo", "--max-steps", "0"],
        ["smoke_offline_grpo", "--config", "../evil.yaml"],
        ["train_offline_grpo_e4b", "--config", "bad;cmd.yaml"],
        ["train_offline_grpo_e4b", "--push-to-hub"],
        ["train_offline_grpo_e4b", "--hub-model-id", "johmaru/private-grpo"],
        ["merge_and_push", "--adapter-dir", "relative/ckpt"],
        ["merge_and_push", "--push-to-hub"],
        ["merge_and_push", "--hub-model-id", "johmaru/private-merged"],
    ],
)
def test_cli_rejects_invalid_arguments_cleanly(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        run_hf_job.main(argv)
    assert exc_info.value.code != 0


def test_eval_holdout_command_construction_defaults_and_no_base() -> None:
    cmd = run_hf_job.build_hf_job_command(mode="eval_holdout")

    assert cmd[:4] == ["hf", "jobs", "run", "--detach"]
    assert cmd[cmd.index("--flavor") + 1] == "h200"
    assert cmd[cmd.index("--timeout") + 1] == "1h"
    assert cmd[cmd.index("--name") + 1] == "halo-e4b-eval-h200"
    assert cmd[cmd.index("-v") + 1] == "hf://buckets/johmaru/halo-runs:/outputs"
    assert run_hf_job.HALO_VLLM_IMAGE in cmd
    assert run_hf_job.HALO_HOPPER_IMAGE not in cmd

    secrets = _extract_secret_names(cmd)
    assert secrets == ["HF_TOKEN", "GITHUB_TOKEN"]
    assert "WANDB_API_KEY" not in secrets

    env_map = _extract_env_map(cmd)
    assert env_map["HF_HOME"] == "/outputs/hf"
    assert env_map["HF_DATASETS_CACHE"] == "/tmp/hf_datasets"
    assert env_map["TMPDIR"] == "/tmp"
    assert env_map["HALO_IN_CONTAINER"] == "1"
    assert (
        env_map["PYTHONPATH"]
        == "/opt/vllm_patches:/opt/nccl_compat:/workspace/projects/gemma_decompile:/workspace/projects/gemma_decompile/src:/workspace"
    )
    assert "halo_compat" not in env_map["PYTHONPATH"]

    script = cmd[-1]
    assert "cd /workspace/projects/gemma_decompile" in script
    assert "apt-get update && apt-get install -y --no-install-recommends clang libc6-dev git" in script
    assert 'python3 -m pip install --no-cache-dir "datasets>=3.0"' in script
    assert script.index("apt-get install") < script.index("sparse-checkout")
    assert not re.search(r"(^|[\s;])python\s+-[cm]", script, flags=re.MULTILINE)
    assert "python3 -c" in script
    assert "trap stop_vllm EXIT" in script
    assert 'kill -0 "${VLLM_PID}"' in script
    assert "http://127.0.0.1:8000/v1/models" in script
    assert "tail -n 120 /tmp/vllm_sft.log" in script
    assert "tail -n 120 /tmp/vllm_base.log" in script
    assert "vllm serve johmaru/gemma4-e4b-decompile-sft-merged" in script
    assert "vllm serve google/gemma-4-E4B-it" in script
    assert "--dtype bfloat16" in script
    assert "--max-model-len 24576" in script
    assert "--gpu-memory-utilization 0.90" in script
    assert "--enable-prefix-caching" in script
    assert (
        "--chat-template /workspace/projects/gemma_decompile/configs/halo/templates/gemma4-text-thinking-toggle.jinja"
        in script
    )
    assert "python3 -m scripts.eval_baseline.evaluate" in script
    assert "--dataset johmaru/gemma-decompile-eval:standard" in script
    assert "--dataset johmaru/gemma-decompile-eval:hard" in script
    assert "--mode openai_api" in script
    assert "--base-url http://127.0.0.1:8000/v1" in script
    assert "--temperature 0.0" in script
    assert "--max-tokens 8192" in script
    assert "--concurrency 32" in script
    assert "--resume" in script
    assert "/outputs/eval_holdout/sft-e4b-holdout/sft/standard_report.json" in script
    assert "/outputs/eval_holdout/sft-e4b-holdout/sft/hard_predictions.jsonl" in script
    assert "/outputs/eval_holdout/sft-e4b-holdout/base/standard_report.json" in script
    assert "/outputs/eval_holdout/sft-e4b-holdout/base/hard_report.md" in script
    assert "=== HOLDOUT_EVAL_SUMMARY_START ===" in script
    assert "=== HOLDOUT_EVAL_SUMMARY_END ===" in script

    cmd_sft_only = run_hf_job.build_hf_job_command(
        mode="eval_holdout",
        include_base=False,
        run_id="sft-only-check",
        limit=10,
    )
    script_sft_only = cmd_sft_only[-1]
    assert "vllm serve johmaru/gemma4-e4b-decompile-sft-merged" in script_sft_only
    assert "google/gemma-4-E4B-it" not in script_sft_only
    assert "/outputs/eval_holdout/sft-only-check/sft/standard_report.json" in script_sft_only
    assert "--limit 10" in script_sft_only


def test_collect_student_rollouts_command_construction() -> None:
    cmd = run_hf_job.build_hf_job_command(mode="collect_student_rollouts")

    assert cmd[:4] == ["hf", "jobs", "run", "--detach"]
    assert cmd[cmd.index("--flavor") + 1] == "h200"
    assert cmd[cmd.index("--timeout") + 1] == "2h"
    assert cmd[cmd.index("--name") + 1] == "halo-e4b-rollouts-h200"
    assert run_hf_job.HALO_VLLM_IMAGE in cmd

    env_map = _extract_env_map(cmd)
    assert (
        env_map["PYTHONPATH"]
        == "/opt/vllm_patches:/opt/nccl_compat:/workspace/projects/gemma_decompile:/workspace/projects/gemma_decompile/src:/workspace"
    )
    assert "halo_compat" not in env_map["PYTHONPATH"]

    script = cmd[-1]
    assert "cd /workspace/projects/gemma_decompile" in script
    assert "apt-get update && apt-get install -y --no-install-recommends clang libc6-dev git" in script
    assert 'python3 -m pip install --no-cache-dir "datasets>=3.0"' in script
    assert not re.search(r"(^|[\s;])python\s+-[cm]", script, flags=re.MULTILINE)
    assert 'load_dataset("johmaru/gemma-decompile-halo", "env_grpo")' in script
    assert "/tmp/decompile_tasks_env_grpo.jsonl" in script
    assert "vllm serve johmaru/gemma4-e4b-decompile-sft-merged" in script
    assert "--max-model-len 32768" in script
    assert "--dtype bfloat16" in script
    assert "--enable-prefix-caching" in script
    assert "tail -n 120 /tmp/vllm_student.log" in script
    assert "python3 -m scripts.train_prep.generate_rollouts" in script
    assert "--mode student" in script
    assert "--student-n-samples 6" in script
    assert "--student-temperature 1.0" in script
    assert "--student-top-p 0.95" in script
    assert "--student-top-k 64" in script
    assert "--student-max-tokens 8192" in script
    assert "--student-base-url http://127.0.0.1:8000/v1" in script
    assert "--student-model gemma-4-e4b-sft-merged" in script
    assert "--student-output /outputs/rollouts/sft-e4b-student/rollouts_student.jsonl" in script
    assert "--concurrency 64" in script
    assert "--run-timeout 2.0" in script
    assert "--resume" in script
    assert "=== ROLLOUT_SUMMARY_START ===" in script
    assert "=== ROLLOUT_SUMMARY_END ===" in script
    assert "/outputs/rollouts/sft-e4b-student" in script

    cmd_base = run_hf_job.build_hf_job_command(
        mode="collect_student_rollouts",
        model="google/gemma-4-E4B-it",
        served_model_name="gemma-4-e4b-base",
        run_id="base-e4b-student",
        top_p=0.9,
        top_k=40,
        run_timeout=3.0,
    )
    script_base = cmd_base[-1]
    assert "vllm serve google/gemma-4-E4B-it" in script_base
    assert "--student-model gemma-4-e4b-base" in script_base
    assert "--student-top-p 0.9" in script_base
    assert "--student-top-k 40" in script_base
    assert "--run-timeout 3.0" in script_base
    assert "/outputs/rollouts/base-e4b-student/rollouts_student.jsonl" in script_base


def test_rollout_summary_snippet_executes_and_computes_metrics_and_group_variance(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rollout_dir = tmp_path / "base-e4b-student"
    rollout_dir.mkdir(parents=True)
    rollouts_path = rollout_dir / "rollouts_student.jsonl"
    fake_records = [
        # Task 1 (O1): perfect_and_mixed (1 perfect + 1 partial fail)
        {
            "func_id": "f1",
            "opt_level": "O1",
            "sample_index": 0,
            "reward": 1.0,
            "perfect_clean": True,
            "status": "ok",
            "compiled": True,
            "passed_cases": 5,
            "total_cases": 5,
            "finish_reason": "stop",
            "api_error": "",
        },
        {
            "func_id": "f1",
            "opt_level": "O1",
            "sample_index": 1,
            "reward": 0.4,
            "perfect_clean": False,
            "status": "test_failed",
            "compiled": True,
            "passed_cases": 1,
            "total_cases": 5,
            "finish_reason": "stop",
            "api_error": "",
        },
        # Task 2 (O2): partial_only_mixed (0.7 vs 0.0 format_error)
        {
            "func_id": "f2",
            "opt_level": "O2",
            "sample_index": 0,
            "reward": 0.7,
            "perfect_clean": False,
            "status": "test_failed",
            "compiled": True,
            "passed_cases": 2,
            "total_cases": 4,
            "finish_reason": "stop",
            "api_error": "",
        },
        {
            "func_id": "f2",
            "opt_level": "O2",
            "sample_index": 1,
            "reward": 0.0,
            "perfect_clean": False,
            "status": "format_error",
            "compiled": False,
            "passed_cases": 0,
            "total_cases": 4,
            "finish_reason": "stop",
            "api_error": "",
        },
        # Task 3 (O2): all_pass (both pass with 1.0)
        {
            "func_id": "f3",
            "opt_level": "O2",
            "sample_index": 0,
            "reward": 1.0,
            "perfect_clean": True,
            "status": "ok",
            "compiled": True,
            "passed_cases": 3,
            "total_cases": 3,
            "finish_reason": "stop",
            "api_error": "",
        },
        {
            "func_id": "f3",
            "opt_level": "O2",
            "sample_index": 1,
            "reward": 1.0,
            "perfect_clean": True,
            "status": "ok",
            "compiled": True,
            "passed_cases": 3,
            "total_cases": 3,
            "finish_reason": "stop",
            "api_error": "",
        },
        # Task 4 (O3): all_fail_zero_var (1 truncated length + 1 compile_error, both reward 0.0)
        {
            "func_id": "f4",
            "opt_level": "O3",
            "sample_index": 0,
            "reward": 0.0,
            "perfect_clean": False,
            "status": "ok",
            "compiled": True,
            "passed_cases": 2,
            "total_cases": 2,
            "finish_reason": "length",
            "api_error": "",
        },
        {
            "func_id": "f4",
            "opt_level": "O3",
            "sample_index": 1,
            "reward": 0.0,
            "perfect_clean": False,
            "status": "compile_error",
            "compiled": False,
            "passed_cases": 0,
            "total_cases": 2,
            "finish_reason": "stop",
            "api_error": "",
        },
    ]
    rollouts_path.write_text(
        "\n".join(json.dumps(r) for r in fake_records) + "\n",
        encoding="utf-8",
    )

    summary_cmd = run_hf_job.build_rollout_summary_command(
        rollout_dir=str(rollout_dir),
        rollouts_path=str(rollouts_path),
    )
    assert summary_cmd[:2] == ["python3", "-c"]
    compile(summary_cmd[2], "<rollout-summary>", "exec")
    exec(summary_cmd[2], {})

    out = capsys.readouterr().out
    assert "=== ROLLOUT_SUMMARY_START ===" in out
    assert "=== ROLLOUT_SUMMARY_END ===" in out
    payload = out.split("=== ROLLOUT_SUMMARY_START ===", 1)[1].split(
        "=== ROLLOUT_SUMMARY_END ===", 1
    )[0]
    parsed = json.loads(payload)
    assert (rollout_dir / "summary.json").is_file()
    assert json.loads((rollout_dir / "summary.json").read_text(encoding="utf-8")) == parsed

    ov = parsed["overall"]
    assert ov["total_rollouts"] == 8
    assert ov["total_tasks"] == 4
    assert ov["compile_rate"] == pytest.approx(6 / 8)
    assert ov["pass_at_1"] == pytest.approx(3 / 8)  # truncated f4 sample must NOT count as pass
    assert ov["pass_at_k"] == pytest.approx(2 / 4)  # f1 and f3 passed >=1
    assert ov["mean_reward"] == pytest.approx((1.0 + 0.4 + 0.7 + 0.0 + 1.0 + 1.0 + 0.0 + 0.0) / 8)
    assert ov["truncation_rate"] == pytest.approx(1 / 8)
    assert ov["format_error_rate"] == pytest.approx(1 / 8)

    assert sorted(parsed["by_opt_level"]) == ["O1", "O2", "O3"]
    assert parsed["by_opt_level"]["O1"]["pass_at_1"] == pytest.approx(0.5)
    assert parsed["by_opt_level"]["O1"]["pass_at_k"] == pytest.approx(1.0)
    assert parsed["by_opt_level"]["O2"]["pass_at_1"] == pytest.approx(0.5)
    assert parsed["by_opt_level"]["O2"]["pass_at_k"] == pytest.approx(0.5)
    assert parsed["by_opt_level"]["O3"]["pass_at_1"] == pytest.approx(0.0)
    assert parsed["by_opt_level"]["O3"]["truncation_rate"] == pytest.approx(0.5)

    assert parsed["status_counts"] == {
        "compile_error": 1,
        "format_error": 1,
        "ok": 4,
        "test_failed": 2,
    }
    assert parsed["finish_reason_counts"] == {"length": 1, "stop": 7}

    gv = parsed["group_variance"]
    assert gv == {
        "total_tasks": 4,
        "nonzero_variance_tasks": 2,
        "nonzero_variance_rate": 0.5,
        "perfect_and_mixed_tasks": 1,
        "partial_only_mixed_tasks": 1,
        "all_pass_tasks": 1,
        "all_fail_zero_var_tasks": 1,
    }


def test_smoke_offline_grpo_command_construction_defaults_and_flavors() -> None:
    cmd = run_hf_job.build_hf_job_command(mode="smoke_offline_grpo")

    assert cmd[:4] == ["hf", "jobs", "run", "--detach"]
    assert cmd[cmd.index("--flavor") + 1] == "h200"
    assert cmd[cmd.index("--timeout") + 1] == "30m"
    assert cmd[cmd.index("--name") + 1] == "halo-e4b-smoke-offline-grpo-h200"
    assert cmd[cmd.index("-v") + 1] == "hf://buckets/johmaru/halo-runs:/outputs"
    assert run_hf_job.HALO_HOPPER_IMAGE in cmd

    secrets = _extract_secret_names(cmd)
    assert secrets == ["HF_TOKEN", "GITHUB_TOKEN"]

    env_map = _extract_env_map(cmd)
    assert env_map["HF_HOME"] == "/outputs/hf"
    assert env_map["HF_DATASETS_CACHE"] == "/tmp/hf_datasets"
    assert env_map["TMPDIR"] == "/tmp"
    assert env_map["HALO_DATASET_NUM_PROC"] == "1"
    assert env_map["PYTHONPATH"].startswith(f"{run_hf_job.REMOTE_HALO_COMPAT_DIR}:")

    script = cmd[-1]
    assert 'load_dataset_builder("johmaru/gemma-decompile-halo", "offline_grpo")' in script
    assert (
        "halo launch grpo/offline projects/gemma_decompile/configs/halo/offline_grpo_gemma4_e4b_lora.yaml --"
        in script
    )
    assert "--model_name_or_path=google/gemma-4-E4B-it" in script
    assert "--dataset=" not in script
    assert "--output_dir=/outputs/checkpoints/smoke-offline-grpo-gemma4-e4b" in script
    assert "--report_to=none" in script
    assert "--max_steps=3" in script
    assert "--save_steps=3" in script
    assert "--eval_steps=3" in script
    assert "--overwrite_output_dir=true" in script
    assert "LATEST_CKPT=$(" in script
    assert 'Path("/outputs/checkpoints/smoke-offline-grpo-gemma4-e4b")' in script
    assert "Smoke Offline GRPO checkpoint verified at ${LATEST_CKPT}" in script
    assert "merge_sft_lora.py" not in script
    assert "upload_folder" not in script

    bw_cmd = run_hf_job.build_hf_job_command(
        mode="smoke_offline_grpo",
        flavor="rtx-pro-6000x2",
        max_steps=4,
    )
    assert run_hf_job.HALO_BLACKWELL_IMAGE in bw_cmd
    bw_script = bw_cmd[-1]
    assert "--nproc 2" in bw_script
    assert "--attn_implementation=sdpa" in bw_script
    assert "--max_steps=4" in bw_script


def test_train_offline_grpo_e4b_with_merge_and_optional_private_hub_push() -> None:
    cmd_default = run_hf_job.build_hf_job_command(mode="train_offline_grpo_e4b")
    assert cmd_default[cmd_default.index("--timeout") + 1] == "4h"
    assert cmd_default[cmd_default.index("--name") + 1] == "halo-e4b-offline-grpo-h200"
    assert run_hf_job.HALO_HOPPER_IMAGE in cmd_default

    env_map = _extract_env_map(cmd_default)
    assert env_map["PYTHONPATH"].startswith(f"{run_hf_job.REMOTE_HALO_COMPAT_DIR}:")
    assert env_map["TMPDIR"] == "/tmp"
    assert env_map["HF_DATASETS_CACHE"] == "/tmp/hf_datasets"
    assert env_map["HALO_DATASET_NUM_PROC"] == "1"

    script = cmd_default[-1]
    assert 'load_dataset_builder("johmaru/gemma-decompile-halo", "offline_grpo")' in script
    assert (
        "halo launch grpo/offline projects/gemma_decompile/configs/halo/offline_grpo_gemma4_e4b_lora.yaml --"
        in script
    )
    assert "--model_name_or_path=google/gemma-4-E4B-it" in script
    assert "--output_dir=/outputs/checkpoints/offline-grpo-gemma4-e4b-lora" in script
    assert "--max_steps=" not in script
    assert "LATEST_CKPT=$(" in script
    assert "/workspace/projects/gemma_decompile/scripts/train/merge_sft_lora.py" in script
    assert '--adapter-dir "${LATEST_CKPT}"' in script
    assert "--output-dir /tmp/offline-grpo-gemma4-e4b-merged" in script
    assert "--output-dir /outputs/checkpoints/offline-grpo-gemma4-e4b-merged" not in script
    assert "--streaming" in script
    assert "shutil.copyfile(p, target)" in script
    assert "/outputs/checkpoints/offline-grpo-gemma4-e4b-merged" in script
    assert "rm -rf /tmp/offline-grpo-gemma4-e4b-merged" in script
    assert "upload_folder" not in script

    cmd_push = run_hf_job.build_hf_job_command(
        mode="train_offline_grpo_e4b",
        overwrite_output_dir=True,
        merge_lora=True,
        push_to_hub=True,
        hub_model_id="johmaru/gemma4-e4b-decompile-grpo-merged",
    )
    script_push = cmd_push[-1]
    assert "--overwrite_output_dir=true" in script_push
    assert "--output-dir /tmp/offline-grpo-gemma4-e4b-merged" in script_push
    assert (
        'create_repo(repo_id="johmaru/gemma4-e4b-decompile-grpo-merged", repo_type="model", private=True, exist_ok=True)'
        in script_push
    )
    assert (
        'ignore_patterns=[".tmp*", "*/.tmp*", "*.tmp", ".fuse_hidden*", "*/.fuse_hidden*"]'
        in script_push
    )
    assert " /tmp/offline-grpo-gemma4-e4b-merged\n" in script_push
    assert "shutil.copyfile(p, target)" not in script_push
    assert script_push.rstrip().endswith("rm -rf /tmp/offline-grpo-gemma4-e4b-merged")

    cmd_no_merge = run_hf_job.build_hf_job_command(
        mode="train_offline_grpo_e4b",
        merge_lora=False,
        push_to_hub=True,
        hub_model_id="johmaru/gemma4-e4b-decompile-grpo-lora",
    )
    script_no_merge = cmd_no_merge[-1]
    assert "merge_sft_lora.py" not in script_no_merge
    assert "private=True" in script_no_merge
    assert script_no_merge.rstrip().endswith('"${LATEST_CKPT}"')


def test_eval_summary_and_materialize_snippets_execute_cleanly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # 1. Verify summary snippet reads report JSONs and computes SFT - Base deltas.
    run_dir = tmp_path / "eval_run"
    for tag, std_pass, hard_pass, std_trunc in (
        ("sft", 0.65, 0.25, 0.02),
        ("base", 0.40, 0.08, 0.05),
    ):
        (run_dir / tag).mkdir(parents=True)
        (run_dir / tag / "standard_report.json").write_text(
            json.dumps(
                {
                    "overall": {
                        "total": 216,
                        "compile_rate": 0.95,
                        "pass_rate": std_pass,
                        "mean_reward": std_pass + 0.1,
                        "truncation_rate": std_trunc,
                        "format_error_rate": 0.01,
                    },
                    "by_opt_level": {
                        "O3": {"total": 72, "compile_rate": 0.94, "pass_rate": std_pass, "mean_reward": 0.7}
                    },
                    "status_counts": {"passed": 100},
                    "finish_reason_counts": {"stop": 210, "length": 6},
                    "api_errors": 0,
                }
            ),
            encoding="utf-8",
        )
        (run_dir / tag / "hard_report.json").write_text(
            json.dumps(
                {
                    "overall": {
                        "total": 24,
                        "compile_rate": 0.90,
                        "pass_rate": hard_pass,
                        "mean_reward": hard_pass + 0.2,
                        "truncation_rate": 0.0,
                        "format_error_rate": 0.0,
                    },
                    "by_opt_level": {
                        "O3": {"total": 24, "compile_rate": 0.90, "pass_rate": hard_pass, "mean_reward": 0.5}
                    },
                    "status_counts": {"passed": 6},
                    "api_errors": 0,
                }
            ),
            encoding="utf-8",
        )

    summary_cmd = run_hf_job.build_eval_summary_command(
        run_dir=str(run_dir),
        model_tags=("sft", "base"),
    )
    assert summary_cmd[:2] == ["python3", "-c"]
    compile(summary_cmd[2], "<eval-summary>", "exec")
    exec(summary_cmd[2], {})
    out = capsys.readouterr().out
    assert "=== HOLDOUT_EVAL_SUMMARY_START ===" in out
    assert "=== HOLDOUT_EVAL_SUMMARY_END ===" in out
    payload = out.split("=== HOLDOUT_EVAL_SUMMARY_START ===", 1)[1].split(
        "=== HOLDOUT_EVAL_SUMMARY_END ===", 1
    )[0]
    parsed = json.loads(payload)
    assert parsed["deltas"]["sft_minus_base"]["standard"]["overall"]["pass_rate"] == pytest.approx(0.25)
    assert parsed["deltas"]["sft_minus_base"]["standard"]["overall"]["truncation_rate"] == pytest.approx(-0.03)
    assert parsed["deltas"]["sft_minus_base"]["hard"]["overall"]["pass_rate"] == pytest.approx(0.17)
    assert (run_dir / "summary.json").is_file()

    # 2. Verify task materialization snippet iterates all splits (including validation).
    dest_jsonl = tmp_path / "tasks.jsonl"

    def _fake_load_dataset(repo: str, cfg: str) -> dict[str, list[dict[str, Any]]]:
        assert repo == "johmaru/gemma-decompile-halo"
        assert cfg == "env_grpo"
        return {
            "train": [{"func_id": "f1", "opt_level": "O3"}],
            "validation": [{"func_id": "f2", "opt_level": "O2"}],
        }

    monkeypatch.setitem(sys.modules, "datasets", types.SimpleNamespace(load_dataset=_fake_load_dataset))
    mat_cmd = run_hf_job.build_materialize_tasks_command(dest_path=str(dest_jsonl))
    assert mat_cmd[:2] == ["python3", "-c"]
    compile(mat_cmd[2], "<materialize-tasks>", "exec")
    exec(mat_cmd[2], {})
    rows = [json.loads(line) for line in dest_jsonl.read_text(encoding="utf-8").splitlines()]
    assert [r["func_id"] for r in rows] == ["f1", "f2"]


def test_vllm_subcommands_cli_dry_run_never_leaks_secrets(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    sentinel_hf = "hf_VLLM_SECRET_999"
    sentinel_gh = "ghp_VLLM_SECRET_888"
    monkeypatch.setenv("HF_TOKEN", sentinel_hf)
    monkeypatch.setenv("GITHUB_TOKEN", sentinel_gh)

    for argv, expected_image in (
        (
            ["eval_holdout", "--no-include-base", "--run-id", "dry-eval", "--dry-run"],
            run_hf_job.HALO_VLLM_IMAGE,
        ),
        (
            ["collect_student_rollouts", "--n-samples", "6", "--run-id", "dry-rollouts", "--dry-run"],
            run_hf_job.HALO_VLLM_IMAGE,
        ),
        (
            ["smoke_offline_grpo", "--max-steps", "3", "--dry-run"],
            run_hf_job.HALO_HOPPER_IMAGE,
        ),
        (
            [
                "train_offline_grpo_e4b",
                "--merge-lora",
                "--overwrite-output-dir",
                "--push-to-hub",
                "--hub-model-id",
                "johmaru/gemma4-e4b-decompile-grpo-merged",
                "--dry-run",
            ],
            run_hf_job.HALO_HOPPER_IMAGE,
        ),
        (
            [
                "merge_and_push",
                "--adapter-dir",
                "/outputs/checkpoints/offline-grpo-gemma4-e4b-lora/checkpoint-591",
                "--merged-name",
                "offline-grpo-gemma4-e4b-merged",
                "--push-to-hub",
                "--hub-model-id",
                "johmaru/gemma4-e4b-decompile-grpo-merged",
                "--dry-run",
            ],
            run_hf_job.HALO_HOPPER_IMAGE,
        ),
    ):
        rc = run_hf_job.main(argv)
        assert rc == 0
        captured = capsys.readouterr()
        assert captured.out.startswith("[DRY-RUN] hf jobs run ")
        assert expected_image in captured.out
        assert sentinel_hf not in captured.out
        assert sentinel_gh not in captured.out
        assert sentinel_hf not in captured.err
        assert sentinel_gh not in captured.err


def test_referenced_sft_and_offline_grpo_configs_exist_and_align_with_hub_dataset() -> None:
    for variant, rel_path in run_hf_job.SFT_CONFIGS.items():
        cfg_path = PROJECT_ROOT.parent.parent / rel_path
        assert cfg_path.is_file(), f"Missing SFT config for {variant}: {cfg_path}"
        parsed = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        assert parsed["dataset"] == f"{run_hf_job.DEFAULT_HUB_TRAIN_REPO}:{run_hf_job.DEFAULT_HUB_TRAIN_CONFIG}"
        assert parsed["report_to"] == "none"

    grpo_cfg_path = PROJECT_ROOT.parent.parent / run_hf_job.OFFLINE_GRPO_CONFIG
    assert grpo_cfg_path.is_file(), f"Missing Offline GRPO config: {grpo_cfg_path}"
    grpo_parsed = yaml.safe_load(grpo_cfg_path.read_text(encoding="utf-8"))
    assert (
        grpo_parsed["dataset"]
        == f"{run_hf_job.DEFAULT_HUB_TRAIN_REPO}:{run_hf_job.DEFAULT_OFFLINE_GRPO_DATASET_CONFIG}"
    )
    assert grpo_parsed["model_name_or_path"] == run_hf_job.DEFAULT_BASE_MODEL
    assert grpo_parsed["report_to"] == "none"

    grpo_v2_cfg_path = PROJECT_ROOT.parent.parent / run_hf_job.OFFLINE_GRPO_V2_CONFIG
    assert grpo_v2_cfg_path.is_file(), f"Missing Offline GRPO v2 config: {grpo_v2_cfg_path}"
    grpo_v2_parsed = yaml.safe_load(grpo_v2_cfg_path.read_text(encoding="utf-8"))
    assert grpo_v2_parsed["dataset"] == f"{run_hf_job.DEFAULT_HUB_TRAIN_REPO}:offline_grpo_v2"
    assert grpo_v2_parsed["model_name_or_path"] == run_hf_job.DEFAULT_BASE_MODEL
    assert grpo_v2_parsed["advantage_method"] == "z_norm"
    assert grpo_v2_parsed["report_to"] == "none"

    grpo_26b_cfg_path = PROJECT_ROOT.parent.parent / run_hf_job.OFFLINE_GRPO_V2_26B_CONFIG
    assert grpo_26b_cfg_path.is_file(), f"Missing 26B Offline GRPO v2 config: {grpo_26b_cfg_path}"
    grpo_26b_parsed = yaml.safe_load(grpo_26b_cfg_path.read_text(encoding="utf-8"))
    assert grpo_26b_parsed["dataset"] == f"{run_hf_job.DEFAULT_HUB_TRAIN_REPO}:offline_grpo_26b_v2"
    assert grpo_26b_parsed["model_name_or_path"] == "google/gemma-4-26B-A4B-it"
    assert grpo_26b_parsed["expert_parallel_size"] == 1
    assert grpo_26b_parsed["moe_balancing"] == "none"
    assert grpo_26b_parsed["advantage_method"] == "z_norm"
    assert grpo_26b_parsed["report_to"] == "none"


def test_offline_grpo_v2_config_and_dataset_config_override_and_zero_secret_expansion(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    sentinel_gh = "gho_V2_SECRET_999"
    sentinel_hf = "hf_V2_SECRET_888"
    monkeypatch.setenv("GITHUB_TOKEN", sentinel_gh)
    monkeypatch.setenv("HF_TOKEN", sentinel_hf)

    # 1. train_offline_grpo_e4b with --config v2 infers dataset config 'offline_grpo_v2'
    #    and output_dir basename from YAML without rewriting a temp YAML.
    cmd_v2_infer = run_hf_job.build_hf_job_command(
        mode="train_offline_grpo_e4b",
        config_path=run_hf_job.OFFLINE_GRPO_V2_CONFIG,
        merged_name="offline-grpo-v2-gemma4-e4b-merged",
        push_to_hub=True,
        hub_model_id="johmaru/gemma4-e4b-decompile-grpo-v2-merged",
    )
    script_v2 = cmd_v2_infer[-1]
    assert 'load_dataset_builder("johmaru/gemma-decompile-halo", "offline_grpo_v2")' in script_v2
    assert (
        f"halo launch grpo/offline {run_hf_job.OFFLINE_GRPO_V2_CONFIG} --" in script_v2
    )
    assert "/tmp/halo_offline_grpo_dataset.yaml" not in script_v2
    assert "--output_dir=/outputs/checkpoints/offline-grpo-v2-gemma4-e4b-lora" in script_v2
    assert "--output-dir /tmp/offline-grpo-v2-gemma4-e4b-merged" in script_v2

    # 2. smoke_offline_grpo with --config v2 + explicit --dataset-config offline_grpo_v2.
    cmd_smoke_v2 = run_hf_job.build_hf_job_command(
        mode="smoke_offline_grpo",
        config_path=run_hf_job.OFFLINE_GRPO_V2_CONFIG,
        hub_dataset_config="offline_grpo_v2",
        max_steps=3,
    )
    script_smoke = cmd_smoke_v2[-1]
    assert 'load_dataset_builder("johmaru/gemma-decompile-halo", "offline_grpo_v2")' in script_smoke
    assert f"halo launch grpo/offline {run_hf_job.OFFLINE_GRPO_V2_CONFIG} --" in script_smoke
    assert "/tmp/halo_offline_grpo_dataset.yaml" not in script_smoke
    assert "--output_dir=/outputs/checkpoints/smoke-offline-grpo-v2-gemma4-e4b-lora" in script_smoke

    # 3. Explicit --dataset-config differing from YAML writes temp YAML override from base config.
    cmd_override = run_hf_job.build_hf_job_command(
        mode="train_offline_grpo_e4b",
        config_path=run_hf_job.OFFLINE_GRPO_V2_CONFIG,
        hub_dataset_config="offline_grpo_v2_alt",
    )
    script_override = cmd_override[-1]
    assert 'load_dataset_builder("johmaru/gemma-decompile-halo", "offline_grpo_v2_alt")' in script_override
    assert run_hf_job.OFFLINE_GRPO_V2_CONFIG in script_override
    assert "halo launch grpo/offline /tmp/halo_offline_grpo_dataset.yaml --" in script_override
    assert "johmaru/gemma-decompile-halo:offline_grpo_v2_alt" in script_override

    # 4. Zero client-side secret expansion across every generated argv token.
    for cmd in (cmd_v2_infer, cmd_smoke_v2, cmd_override):
        for arg in cmd:
            assert os.path.expandvars(arg) == arg
            assert "$GITHUB_TOKEN" not in arg and "${GITHUB_TOKEN}" not in arg
            assert "$HF_TOKEN" not in arg and "${HF_TOKEN}" not in arg
            assert sentinel_gh not in arg and sentinel_hf not in arg

    # 5. CLI accepts --config + --dataset-config offline_grpo_v2 on both subcommands in --dry-run.
    for sub_argv in (
        [
            "smoke_offline_grpo",
            "--config",
            run_hf_job.OFFLINE_GRPO_V2_CONFIG,
            "--dataset-config",
            "offline_grpo_v2",
            "--max-steps",
            "3",
            "--dry-run",
        ],
        [
            "train_offline_grpo_e4b",
            "--config",
            run_hf_job.OFFLINE_GRPO_V2_CONFIG,
            "--dataset-config",
            "offline_grpo_v2",
            "--merged-name",
            "offline-grpo-v2-gemma4-e4b-merged",
            "--push-to-hub",
            "--hub-model-id",
            "johmaru/gemma4-e4b-decompile-grpo-v2-merged",
            "--dry-run",
        ],
    ):
        rc = run_hf_job.main(sub_argv)
        assert rc == 0
        out = capsys.readouterr()
        assert run_hf_job.OFFLINE_GRPO_V2_CONFIG in out.out
        assert "offline_grpo_v2" in out.out
        assert sentinel_gh not in out.out and sentinel_hf not in out.out
        assert sentinel_gh not in out.err and sentinel_hf not in out.err


def test_merge_and_push_command_construction_and_flavors() -> None:
    cmd = run_hf_job.build_hf_job_command(
        mode="merge_and_push",
        adapter_dir="/outputs/checkpoints/offline-grpo-gemma4-e4b-lora/checkpoint-591",
        merged_name="offline-grpo-gemma4-e4b-merged",
        push_to_hub=True,
        hub_model_id="johmaru/gemma4-e4b-decompile-grpo-merged",
    )
    assert cmd[:4] == ["hf", "jobs", "run", "--detach"]
    assert cmd[cmd.index("--flavor") + 1] == "h200"
    assert cmd[cmd.index("--timeout") + 1] == "30m"
    assert cmd[cmd.index("--name") + 1] == "halo-e4b-merge-h200"
    assert run_hf_job.HALO_HOPPER_IMAGE in cmd

    secrets = _extract_secret_names(cmd)
    assert secrets == ["HF_TOKEN", "GITHUB_TOKEN"]

    env_map = _extract_env_map(cmd)
    assert env_map["TMPDIR"] == "/tmp"
    assert env_map["HF_HOME"] == "/outputs/hf"
    assert env_map["PYTHONPATH"].startswith(f"{run_hf_job.REMOTE_HALO_COMPAT_DIR}:")

    script = cmd[-1]
    assert "LATEST_CKPT=$(" in script
    assert 'Path("/outputs/checkpoints/offline-grpo-gemma4-e4b-lora/checkpoint-591")' in script
    assert "rm -rf /tmp/offline-grpo-gemma4-e4b-merged" in script
    assert "/workspace/projects/gemma_decompile/scripts/train/merge_sft_lora.py" in script
    assert '--adapter-dir "${LATEST_CKPT}"' in script
    assert "--output-dir /tmp/offline-grpo-gemma4-e4b-merged" in script
    assert "--dtype bfloat16" in script
    assert "--streaming" in script
    assert (
        'create_repo(repo_id="johmaru/gemma4-e4b-decompile-grpo-merged", repo_type="model", private=True, exist_ok=True)'
        in script
    )
    assert " /tmp/offline-grpo-gemma4-e4b-merged\n" in script
    assert "shutil.copyfile(p, target)" not in script
    assert script.rstrip().endswith("rm -rf /tmp/offline-grpo-gemma4-e4b-merged")

    # Non-push mode copies clean non-temp files into /outputs/checkpoints/<merged_name>, and supports extra merge flavors.
    cmd_bucket_only = run_hf_job.build_hf_job_command(
        mode="merge_and_push",
        flavor="l4x1",
        adapter_dir="/outputs/checkpoints/offline-grpo-gemma4-e4b-lora",
        merged_name="offline-grpo-gemma4-e4b-merged",
        merge_dtype="float16",
        merge_streaming=False,
        push_to_hub=False,
    )
    assert cmd_bucket_only[cmd_bucket_only.index("--flavor") + 1] == "l4x1"
    assert run_hf_job.HALO_HOPPER_IMAGE in cmd_bucket_only
    script_bucket = cmd_bucket_only[-1]
    assert "--dtype float16" in script_bucket
    assert "--streaming" not in script_bucket
    assert "upload_folder" not in script_bucket
    assert "shutil.copyfile(p, target)" in script_bucket
    assert "/outputs/checkpoints/offline-grpo-gemma4-e4b-merged" in script_bucket


def test_copy_clean_dir_snippet_skips_temp_files_without_os_replace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    src = tmp_path / "src_merged"
    dst = tmp_path / "dst_bucket"
    (src / "sub").mkdir(parents=True)
    (src / ".tmp_dir").mkdir(parents=True)
    (src / "config.json").write_text('{"ok": true}', encoding="utf-8")
    (src / "sub" / "nested.txt").write_text("hello", encoding="utf-8")
    (src / ".tmp12345").write_text("junk", encoding="utf-8")
    (src / "shard.tmp").write_text("junk", encoding="utf-8")
    (src / ".fuse_hidden0001").write_text("junk", encoding="utf-8")
    (src / "sub" / ".tmp_nested").write_text("junk", encoding="utf-8")
    (src / ".tmp_dir" / "inside.txt").write_text("junk", encoding="utf-8")

    cmd = run_hf_job.build_copy_clean_dir_command(
        src_dir="/tmp/src_merged",
        dest_dir="/outputs/checkpoints/dst_bucket",
    )
    assert cmd[:2] == ["python", "-c"]
    code = cmd[2]
    compile(code, "<copy-clean>", "exec")

    def _forbid_replace(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("os.replace must not be called when copying to FUSE")

    monkeypatch.setattr(os, "replace", _forbid_replace)
    patched = code.replace('"/tmp/src_merged"', repr(str(src))).replace(
        '"/outputs/checkpoints/dst_bucket"', repr(str(dst))
    )
    exec(patched, {})

    copied_rel = sorted(p.relative_to(dst).as_posix() for p in dst.rglob("*") if p.is_file())
    assert copied_rel == ["config.json", "sub/nested.txt"]
    assert (dst / "config.json").read_text(encoding="utf-8") == '{"ok": true}'
    assert (dst / "sub" / "nested.txt").read_text(encoding="utf-8") == "hello"


def test_eval_holdout_26b_chat_template_served_name_and_tmp_hf_home(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    sentinel_gh = "gho_26B_SECRET_999"
    sentinel_hf = "hf_26B_SECRET_888"
    monkeypatch.setenv("GITHUB_TOKEN", sentinel_gh)
    monkeypatch.setenv("HF_TOKEN", sentinel_hf)

    cmd = run_hf_job.build_hf_job_command(
        mode="eval_holdout",
        sft_model="google/gemma-4-26B-A4B-it",
        served_sft_name="gemma-4-26b-a4b-base",
        include_base=False,
        chat_template=run_hf_job.GEMMA4_26B_CHAT_TEMPLATE,
        hf_home="/tmp/hf",
        run_id="base-26b-a4b-holdout",
    )
    env_map = _extract_env_map(cmd)
    assert env_map["HF_HOME"] == "/tmp/hf"
    assert run_hf_job.HALO_VLLM_IMAGE in cmd

    script = cmd[-1]
    assert "mkdir -p /tmp/hf /outputs/eval_holdout/base-26b-a4b-holdout /tmp/hf_datasets" in script
    assert "/outputs/hf" not in script
    assert "vllm serve google/gemma-4-26B-A4B-it --served-model-name gemma-4-26b-a4b-base" in script
    assert (
        "--chat-template /workspace/projects/gemma_decompile/configs/halo/templates/gemma4-26b-chat.jinja"
        in script
    )
    assert "--model gemma-4-26b-a4b-base" in script
    assert "google/gemma-4-E4B-it" not in script

    for arg in cmd:
        assert os.path.expandvars(arg) == arg
        assert sentinel_gh not in arg and sentinel_hf not in arg

    # Verify CLI dry-run accepts the exact Job B flags cleanly.
    rc = run_hf_job.main(
        [
            "eval_holdout",
            "--sft-model",
            "google/gemma-4-26B-A4B-it",
            "--served-sft-name",
            "gemma-4-26b-a4b-base",
            "--no-include-base",
            "--chat-template",
            run_hf_job.GEMMA4_26B_CHAT_TEMPLATE,
            "--hf-home",
            "/tmp/hf",
            "--run-id",
            "base-26b-a4b-holdout",
            "--dry-run",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "HF_HOME=/tmp/hf" in out
    assert "gemma4-26b-chat.jinja" in out
    assert sentinel_gh not in out and sentinel_hf not in out

    # Verify local gemma4-26b-chat.jinja exists and renders Thinking-OFF closed thought channel.
    tmpl_path = PROJECT_ROOT / "configs" / "halo" / "templates" / "gemma4-26b-chat.jinja"
    assert tmpl_path.is_file()
    import jinja2  # noqa: PLC0415

    env = jinja2.Environment(autoescape=False, keep_trailing_newline=True)
    tmpl = env.from_string(tmpl_path.read_text(encoding="utf-8"))
    rendered = tmpl.render(
        messages=[
            {"role": "system", "content": "Follow C11."},
            {"role": "user", "content": "Decompile foo."},
        ],
        bos_token="<bos>",
        add_generation_prompt=True,
    )
    assert "<|think|>" not in rendered
    assert rendered.endswith("<|turn>model\n<|channel>thought\n<channel|>")


def test_eval_lora_sweep_primary_fallback_summary_and_zero_secrets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    sentinel_gh = "gho_SWEEP_SECRET_999"
    sentinel_hf = "hf_SWEEP_SECRET_888"
    monkeypatch.setenv("GITHUB_TOKEN", sentinel_gh)
    monkeypatch.setenv("HF_TOKEN", sentinel_hf)

    cmd = run_hf_job.build_hf_job_command(mode="eval_lora_sweep")
    assert cmd[:4] == ["hf", "jobs", "run", "--detach"]
    assert cmd[cmd.index("--flavor") + 1] == "h200"
    assert cmd[cmd.index("--timeout") + 1] == "90m"
    assert cmd[cmd.index("--name") + 1] == "halo-e4b-lora-sweep-h200"
    assert run_hf_job.HALO_VLLM_IMAGE in cmd

    env_map = _extract_env_map(cmd)
    assert env_map["HF_HOME"] == "/outputs/hf"
    assert env_map["PYTHONPATH"].startswith(run_hf_job.VLLM_IMAGE_BASE_PYTHONPATH)

    script = cmd[-1]
    assert not re.search(r"(^|[\s;])python\s+-[cm]", script, flags=re.MULTILINE)
    assert "fold_lora_local.py --prepare-scaled-adapter" in script
    assert "--alpha-scale 0.5" in script
    assert "--alpha-scale 0.35" in script
    assert "--enable-lora --max-lora-rank 64 --max-loras 4 --max-cpu-loras 4 --lora-modules" in script
    for tag in ("ckpt200", "ckpt200_a05", "ckpt277_a05", "ckpt277_a035"):
        assert f"{tag}=/tmp/lora_sweep/{tag}" in script
        assert f"/outputs/eval_holdout/grpo-v2-lora-sweep/{tag}/standard_report.json" in script
        assert f"/outputs/eval_holdout/grpo-v2-lora-sweep/{tag}/hard_report.json" in script
        assert f"--fold-to-merged --base-model-dir google/gemma-4-E4B-it --adapter-dir /tmp/lora_sweep/{tag} --output-dir /tmp/merged_{tag}" in script
        assert f"rm -rf /tmp/merged_{tag}" in script
    assert 'if [ "${LORA_SERVE_OK}" = "1" ]; then' in script
    assert "local_fold_fallback" in script
    assert "=== LORA_SWEEP_SUMMARY_START ===" in script
    assert "=== LORA_SWEEP_SUMMARY_END ===" in script

    for arg in cmd:
        assert os.path.expandvars(arg) == arg
        assert sentinel_gh not in arg and sentinel_hf not in arg

    # Execute the generated sweep summary snippet against fake reports.
    run_dir = tmp_path / "sweep_out"
    staged_root = tmp_path / "staged"
    mode_file = tmp_path / "mode.txt"
    mode_file.write_text("lora_multi_adapter\n", encoding="utf-8")
    fake_cands = [
        ("ckpt200", "/outputs/checkpoints/v2/checkpoint-200", 1.0),
        ("ckpt277_a05", "/outputs/checkpoints/v2/checkpoint-277", 0.5),
    ]
    for tag, _, scale in fake_cands:
        (run_dir / tag).mkdir(parents=True)
        (staged_root / tag).mkdir(parents=True)
        (staged_root / tag / "lora_scale_meta.json").write_text(
            json.dumps({"alpha_scale": scale, "lora_alpha": int(128 * scale), "r": 64}),
            encoding="utf-8",
        )
        (run_dir / tag / "standard_report.json").write_text(
            json.dumps({"overall": {"pass_rate": 0.6}, "by_opt_level": {}, "api_errors": 0}),
            encoding="utf-8",
        )
        (run_dir / tag / "hard_report.json").write_text(
            json.dumps({"overall": {"pass_rate": 0.25}, "by_opt_level": {}, "api_errors": 0}),
            encoding="utf-8",
        )

    summary_cmd = run_hf_job.build_lora_sweep_summary_command(
        run_dir=str(run_dir),
        candidates=fake_cands,
        mode_file=str(mode_file),
        staged_root=str(staged_root),
    )
    compile(summary_cmd[2], "<lora-sweep-summary>", "exec")
    exec(summary_cmd[2], {})
    out = capsys.readouterr().out
    payload = out.split("=== LORA_SWEEP_SUMMARY_START ===", 1)[1].split(
        "=== LORA_SWEEP_SUMMARY_END ===", 1
    )[0]
    parsed = json.loads(payload)
    assert parsed["serving_mode"] == "lora_multi_adapter"
    assert parsed["candidates"]["ckpt277_a05"]["scale_meta"]["lora_alpha"] == 64
    assert parsed["candidates"]["ckpt200"]["suites"]["standard"]["overall"]["pass_rate"] == 0.6
    assert (run_dir / "summary.json").is_file()


def test_merge_and_push_forwards_lora_alpha_scale_and_validates() -> None:
    cmd_scaled = run_hf_job.build_hf_job_command(
        mode="merge_and_push",
        adapter_dir="/outputs/checkpoints/offline-grpo-v2-gemma4-e4b-lora/checkpoint-277",
        merged_name="offline-grpo-v2-gemma4-e4b-a035-merged",
        lora_alpha_scale=0.35,
        push_to_hub=True,
        hub_model_id="johmaru/gemma4-e4b-decompile-grpo-v2-a035",
    )
    assert "--lora-alpha-scale 0.35" in cmd_scaled[-1]

    cmd_default = run_hf_job.build_hf_job_command(
        mode="merge_and_push",
        adapter_dir="/outputs/checkpoints/offline-grpo-v2-gemma4-e4b-lora/checkpoint-277",
        merged_name="offline-grpo-v2-gemma4-e4b-merged",
    )
    assert "--lora-alpha-scale" not in cmd_default[-1]

    with pytest.raises(ValueError, match="lora_alpha_scale"):
        run_hf_job.build_hf_job_command(
            mode="merge_and_push",
            lora_alpha_scale=0.0,
        )


def test_phase2_26b_rollouts_and_offline_grpo_chat_template_and_tmp_hf_home(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    sentinel_gh = "gho_P2_26B_SECRET_999"
    sentinel_hf = "hf_P2_26B_SECRET_888"
    monkeypatch.setenv("GITHUB_TOKEN", sentinel_gh)
    monkeypatch.setenv("HF_TOKEN", sentinel_hf)

    # 1. collect_student_rollouts supports --chat-template + --hf-home (defaults preserved).
    cmd_rollout_default = run_hf_job.build_hf_job_command(mode="collect_student_rollouts")
    assert _extract_env_map(cmd_rollout_default)["HF_HOME"] == "/outputs/hf"
    assert (
        f"--chat-template {run_hf_job.THINKING_TOGGLE_TEMPLATE}" in cmd_rollout_default[-1]
    )

    cmd_rollout_26b = run_hf_job.build_hf_job_command(
        mode="collect_student_rollouts",
        model="google/gemma-4-26B-A4B-it",
        served_model_name="gemma-4-26b-a4b-base",
        chat_template=run_hf_job.GEMMA4_26B_CHAT_TEMPLATE,
        hf_home="/tmp/hf",
        run_id="base-26b-a4b-student",
    )
    assert _extract_env_map(cmd_rollout_26b)["HF_HOME"] == "/tmp/hf"
    rollout_script = cmd_rollout_26b[-1]
    assert "mkdir -p /tmp/hf /outputs/rollouts/base-26b-a4b-student /tmp/hf_datasets" in rollout_script
    assert "/outputs/hf" not in rollout_script
    assert (
        f"--chat-template {run_hf_job.GEMMA4_26B_CHAT_TEMPLATE}" in rollout_script
    )
    assert "vllm serve google/gemma-4-26B-A4B-it --served-model-name gemma-4-26b-a4b-base" in rollout_script

    # 2. smoke_offline_grpo with 26B v2 config + --hf-home /tmp/hf (0 GB bucket cache).
    cmd_smoke_26b = run_hf_job.build_hf_job_command(
        mode="smoke_offline_grpo",
        config_path=run_hf_job.OFFLINE_GRPO_V2_26B_CONFIG,
        hf_home="/tmp/hf",
        max_steps=3,
    )
    assert _extract_env_map(cmd_smoke_26b)["HF_HOME"] == "/tmp/hf"
    smoke_script = cmd_smoke_26b[-1]
    assert "mkdir -p /tmp/hf /outputs/checkpoints /tmp/hf_datasets" in smoke_script
    assert "/outputs/hf" not in smoke_script
    assert 'load_dataset_builder("johmaru/gemma-decompile-halo", "offline_grpo_26b_v2")' in smoke_script
    assert f"halo launch grpo/offline {run_hf_job.OFFLINE_GRPO_V2_26B_CONFIG} --" in smoke_script
    assert "--model_name_or_path=google/gemma-4-26B-A4B-it" in smoke_script
    assert "--output_dir=/outputs/checkpoints/smoke-offline-grpo-v2-gemma4-26b-a4b-lora" in smoke_script

    # 3. train_offline_grpo_e4b with 26B v2 config + --hf-home /tmp/hf.
    cmd_train_26b = run_hf_job.build_hf_job_command(
        mode="train_offline_grpo_e4b",
        config_path=run_hf_job.OFFLINE_GRPO_V2_26B_CONFIG,
        hf_home="/tmp/hf",
        merge_lora=False,
    )
    assert _extract_env_map(cmd_train_26b)["HF_HOME"] == "/tmp/hf"
    train_script = cmd_train_26b[-1]
    assert "mkdir -p /tmp/hf /outputs/checkpoints /tmp/hf_datasets" in train_script
    assert "/outputs/hf" not in train_script
    assert 'load_dataset_builder("johmaru/gemma-decompile-halo", "offline_grpo_26b_v2")' in train_script
    assert "--model_name_or_path=google/gemma-4-26B-A4B-it" in train_script
    assert "--output_dir=/outputs/checkpoints/offline-grpo-v2-gemma4-26b-a4b-lora" in train_script

    # 4. Zero secret expansion across all generated argv tokens.
    for cmd in (cmd_rollout_26b, cmd_smoke_26b, cmd_train_26b):
        for arg in cmd:
            assert os.path.expandvars(arg) == arg
            assert sentinel_gh not in arg and sentinel_hf not in arg

    # 5. CLI dry-run accepts --chat-template and --hf-home on collect_student_rollouts and --hf-home on offline GRPO modes.
    for argv, expected_substrings in (
        (
            [
                "collect_student_rollouts",
                "--model",
                "google/gemma-4-26B-A4B-it",
                "--served-model-name",
                "gemma-4-26b-a4b-base",
                "--chat-template",
                run_hf_job.GEMMA4_26B_CHAT_TEMPLATE,
                "--hf-home",
                "/tmp/hf",
                "--run-id",
                "base-26b-a4b-student",
                "--dry-run",
            ],
            ("HF_HOME=/tmp/hf", "gemma4-26b-chat.jinja", "base-26b-a4b-student"),
        ),
        (
            [
                "smoke_offline_grpo",
                "--config",
                run_hf_job.OFFLINE_GRPO_V2_26B_CONFIG,
                "--hf-home",
                "/tmp/hf",
                "--max-steps",
                "3",
                "--dry-run",
            ],
            ("HF_HOME=/tmp/hf", "offline_grpo_v2_gemma4_26b_a4b_lora.yaml", "offline_grpo_26b_v2"),
        ),
        (
            [
                "train_offline_grpo_e4b",
                "--config",
                run_hf_job.OFFLINE_GRPO_V2_26B_CONFIG,
                "--hf-home",
                "/tmp/hf",
                "--no-merge-lora",
                "--dry-run",
            ],
            ("HF_HOME=/tmp/hf", "offline_grpo_v2_gemma4_26b_a4b_lora.yaml", "google/gemma-4-26B-A4B-it"),
        ),
    ):
        rc = run_hf_job.main(argv)
        assert rc == 0
        out = capsys.readouterr()
        for expected in expected_substrings:
            assert expected in out.out
        assert sentinel_gh not in out.out and sentinel_hf not in out.out
        assert sentinel_gh not in out.err and sentinel_hf not in out.err
