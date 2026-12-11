"""Unit tests for the safe Baseten truss train batch-job runner."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from scripts.train.baseten_runner import (
    build_training_project,
    upsert_telemetry_record,
    wrap_command_with_hard_timeout,
)


def test_wrap_command_with_hard_timeout_guards_billing() -> None:
    """Wrapped command must enforce POSIX timeout with TERM + KILL escalation."""
    wrapped = wrap_command_with_hard_timeout("echo hello\n", 3600)
    assert "timeout --signal=TERM --kill-after=60 3600 bash /tmp/run_baseten_job.sh" in wrapped
    assert "echo hello" in wrapped
    with pytest.raises(ValueError, match="max_runtime_seconds"):
        wrap_command_with_hard_timeout("echo hi", 30)


def test_build_training_project_uses_secret_references_and_rejects_plaintext() -> None:
    """HF_TOKEN and GITHUB_TOKEN must be SecretReference objects, never plaintext."""
    pytest.importorskip("truss_train")
    from truss_train import definitions  # noqa: PLC0415

    proj = build_training_project(
        project_name="halo-test",
        job_name="step2a-test",
        base_image="public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0",
        script_body="echo ok",
        accelerator="H200",
        gpu_count=1,
        max_runtime_seconds=1800,
    )
    env = proj.job.runtime.environment_variables
    assert isinstance(env["HF_TOKEN"], definitions.SecretReference)
    assert env["HF_TOKEN"].name == "hf_access_token"
    assert isinstance(env["GITHUB_TOKEN"], definitions.SecretReference)
    assert env["GITHUB_TOKEN"].name == "github_token"
    assert "timeout --signal=TERM --kill-after=60 1800" in proj.job.runtime.start_commands[0]

    with pytest.raises(ValueError, match="plaintext"):
        build_training_project(
            project_name="halo-test",
            job_name="bad",
            base_image="public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0",
            script_body="echo bad",
            extra_env={"HF_TOKEN": "hf_should_fail"},
        )


def test_upsert_telemetry_record_updates_in_place(tmp_path: Path) -> None:
    """Telemetry ledger must upsert by job_id without duplicating rows."""
    ledger = tmp_path / "baseten_telemetry.json"
    upsert_telemetry_record(ledger, {"job_id": "j1", "status": "SUBMITTED", "accelerator": "H200x1"})
    upsert_telemetry_record(ledger, {"job_id": "j1", "status": "COMPLETED", "wall_wait_s": 123.4})
    upsert_telemetry_record(ledger, {"job_id": "j2", "status": "SUBMITTED"})
    rows = json.loads(ledger.read_text(encoding="utf-8"))
    assert len(rows) == 2
    assert rows[0]["job_id"] == "j1"
    assert rows[0]["status"] == "COMPLETED"
    assert rows[0]["accelerator"] == "H200x1"
    assert rows[0]["wall_wait_s"] == 123.4
