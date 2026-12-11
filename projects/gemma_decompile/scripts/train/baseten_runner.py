"""Safe Baseten ``truss train`` batch-job runner for Halo Competition Phase 2.

Enforces three invariants on every Baseten job:
1. Zero plaintext secrets on disk or in job specs: authenticates in memory via
   ``BASETEN_API_KEY`` and injects ``HF_TOKEN`` / ``GITHUB_TOKEN`` solely through
   ``truss_train.definitions.SecretReference``.
2. Zero idle GPU billing: every container command runs inside a hard POSIX
   ``timeout --signal=TERM --kill-after=60 <max_runtime_seconds>`` guard so compute
   billing terminates cleanly on completion, error, or hard deadline.
3. Full telemetry auditability: records job ID, project ID, accelerator, status,
   timestamps, and elapsed seconds into a JSON ledger for ``partner_tracks: ["baseten"]``.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

DEFAULT_PROJECT_NAME = "halo-gemma4-decompile"
DEFAULT_BASE_URL = "https://app.baseten.co"
DEFAULT_TELEMETRY_PATH = Path(
    "projects/gemma_decompile/reports/submission/baseten_jobs_telemetry.json"
)
TERMINAL_STATUSES = {
    "TRAINING_JOB_COMPLETED",
    "TRAINING_JOB_FAILED",
    "TRAINING_JOB_STOPPED",
    "TRAINING_JOB_USER_ERROR",
    "COMPLETED",
    "FAILED",
    "STOPPED",
    "CANCELLED",
}


def wrap_command_with_hard_timeout(script_body: str, max_runtime_seconds: int) -> str:
    """Wrap a bash script with a hard POSIX ``timeout`` guard to prevent idle GPU billing."""
    if max_runtime_seconds <= 60:
        raise ValueError(f"max_runtime_seconds must be > 60, got {max_runtime_seconds}")
    marker = "__HALO_BASETEN_SCRIPT_EOF__"
    if marker in script_body:
        raise ValueError(f"script_body must not contain sentinel {marker!r}")
    return (
        f"cat <<'{marker}' > /tmp/run_baseten_job.sh\n"
        f"{script_body.rstrip()}\n"
        f"{marker}\n"
        f"chmod +x /tmp/run_baseten_job.sh\n"
        f"timeout --signal=TERM --kill-after=60 {int(max_runtime_seconds)} "
        f"bash /tmp/run_baseten_job.sh"
    )


def build_training_project(
    *,
    project_name: str,
    job_name: str,
    base_image: str,
    script_body: str,
    accelerator: str = "H200",
    gpu_count: int = 1,
    max_runtime_seconds: int = 7200,
    extra_env: Mapping[str, str] | None = None,
    hf_secret_name: str = "hf_access_token",
    github_secret_name: str = "github_token",
    enable_cache: bool = True,
) -> Any:
    """Construct a ``truss_train.definitions.TrainingProject`` with secret refs & timeout guard."""
    from truss.base import truss_config  # noqa: PLC0415
    from truss_train import definitions  # noqa: PLC0415

    accel_enum = getattr(truss_config.Accelerator, accelerator.upper())
    env_vars: dict[str, Any] = {
        "HF_TOKEN": definitions.SecretReference(name=hf_secret_name),
        "GITHUB_TOKEN": definitions.SecretReference(name=github_secret_name),
        "HF_HOME": "/tmp/hf",
        "HF_DATASETS_CACHE": "/tmp/hf_datasets",
        "TMPDIR": "/tmp",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }
    if extra_env:
        for k, v in extra_env.items():
            if k in ("HF_TOKEN", "GITHUB_TOKEN", "BASETEN_API_KEY"):
                raise ValueError(f"Refusing to pass secret {k!r} as plaintext env var")
            env_vars[k] = str(v)

    wrapped = wrap_command_with_hard_timeout(script_body, max_runtime_seconds)
    runtime = definitions.Runtime(
        start_commands=[wrapped],
        environment_variables=env_vars,
        cache_config=definitions.CacheConfig(enabled=enable_cache),
    )
    compute = definitions.Compute(
        node_count=1,
        accelerator=truss_config.AcceleratorSpec(
            accelerator=accel_enum,
            count=int(gpu_count),
        ),
    )
    job = definitions.TrainingJob(
        name=job_name,
        image=definitions.Image(base_image=base_image),
        compute=compute,
        runtime=runtime,
    )
    return definitions.TrainingProject(name=project_name, job=job)


def get_remote() -> Any:
    """Create an in-memory ``BasetenRemote`` from ``BASETEN_API_KEY`` (no disk credentials)."""
    from truss.remote.baseten.remote import BasetenRemote  # noqa: PLC0415

    api_key = os.environ.get("BASETEN_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("BASETEN_API_KEY environment variable is not set")
    return BasetenRemote(DEFAULT_BASE_URL, api_key)


def submit_job(
    *,
    project_name: str,
    job_name: str,
    base_image: str,
    script_body: str,
    accelerator: str = "H200",
    gpu_count: int = 1,
    max_runtime_seconds: int = 7200,
    extra_env: Mapping[str, str] | None = None,
    purpose: str = "",
    telemetry_path: Path = DEFAULT_TELEMETRY_PATH,
) -> dict[str, Any]:
    """Submit a one-shot Baseten training job and append launch metadata to telemetry ledger."""
    from truss_train.public_api import _upsert_project_and_create_job  # noqa: PLC0415

    remote = get_remote()
    project = build_training_project(
        project_name=project_name,
        job_name=job_name,
        base_image=base_image,
        script_body=script_body,
        accelerator=accelerator,
        gpu_count=gpu_count,
        max_runtime_seconds=max_runtime_seconds,
        extra_env=extra_env,
    )
    with tempfile.TemporaryDirectory(prefix="halo_baseten_src_") as tmp_dir:
        (Path(tmp_dir) / "README.txt").write_text(
            f"Halo Competition Baseten job: {job_name}\n", encoding="utf-8"
        )
        resp = _upsert_project_and_create_job(remote, project, Path(tmp_dir))

    job_id = str(resp.get("id") or resp.get("job_id") or "")
    proj_id = str(
        resp.get("training_project_id")
        or (resp.get("training_project") or {}).get("id")
        or ""
    )
    record = {
        "job_id": job_id,
        "project_id": proj_id,
        "project_name": project_name,
        "job_name": job_name,
        "base_image": base_image,
        "accelerator": f"{accelerator.upper()}x{gpu_count}",
        "max_runtime_seconds": max_runtime_seconds,
        "purpose": purpose,
        "submitted_at_utc": datetime.now(UTC).isoformat(),
        "status": str(resp.get("current_status") or resp.get("status") or "SUBMITTED"),
    }
    upsert_telemetry_record(telemetry_path, record)
    return record


def upsert_telemetry_record(telemetry_path: Path, record: Mapping[str, Any]) -> None:
    """Update or append a Baseten job telemetry entry by ``job_id``."""
    telemetry_path.parent.mkdir(parents=True, exist_ok=True)
    items: list[dict[str, Any]] = []
    if telemetry_path.is_file():
        loaded = json.loads(telemetry_path.read_text(encoding="utf-8"))
        if isinstance(loaded, list):
            items = loaded
    job_id = str(record.get("job_id") or "")
    replaced = False
    for idx, cur in enumerate(items):
        if job_id and str(cur.get("job_id") or "") == job_id:
            merged = {**cur, **dict(record)}
            items[idx] = merged
            replaced = True
            break
    if not replaced:
        items.append(dict(record))
    telemetry_path.write_text(json.dumps(items, indent=2) + "\n", encoding="utf-8")


def wait_for_job(
    project_id: str,
    job_id: str,
    *,
    poll_interval_s: int = 20,
    telemetry_path: Path = DEFAULT_TELEMETRY_PATH,
) -> dict[str, Any]:
    """Block until a Baseten training job reaches a terminal state and update telemetry."""
    remote = get_remote()
    t0 = time.monotonic()
    last_status = ""
    while True:
        info = remote.api.get_training_job(project_id, job_id)
        job_data = info.get("training_job", info) if isinstance(info, dict) else {}
        status = str(
            job_data.get("current_status")
            or job_data.get("status")
            or "UNKNOWN"
        )
        if status != last_status:
            print(  # noqa: T201
                f"[{datetime.now(UTC).strftime('%H:%M:%S')}Z] "
                f"Baseten job {job_id}: {status}",
                flush=True,
            )
            last_status = status
        if status in TERMINAL_STATUSES:
            elapsed_s = round(time.monotonic() - t0, 1)
            update = {
                "job_id": job_id,
                "project_id": project_id,
                "status": status,
                "completed_at_utc": datetime.now(UTC).isoformat(),
                "wall_wait_s": elapsed_s,
                "start_time": job_data.get("start_time") or job_data.get("created_at"),
                "end_time": job_data.get("end_time") or job_data.get("updated_at"),
                "error_message": job_data.get("error_message"),
            }
            upsert_telemetry_record(telemetry_path, update)
            return update
        time.sleep(max(5, poll_interval_s))


def fetch_job_logs(project_id: str, job_id: str, tail: int = 80) -> str:
    """Return the last ``tail`` lines of a Baseten training job's logs."""
    remote = get_remote()
    raw = remote.api.get_training_job_logs(project_id, job_id)
    lines: list[str] = []
    if isinstance(raw, list):
        for entry in raw:
            if isinstance(entry, dict):
                msg = entry.get("message") or entry.get("log") or json.dumps(entry)
                lines.append(str(msg).rstrip())
            else:
                lines.append(str(entry).rstrip())
    elif isinstance(raw, dict):
        entries = raw.get("logs") or raw.get("entries") or []
        for entry in entries:
            if isinstance(entry, dict):
                lines.append(str(entry.get("message") or entry.get("log") or entry).rstrip())
            else:
                lines.append(str(entry).rstrip())
    else:
        lines = str(raw).splitlines()
    return "\n".join(lines[-tail:])


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for inspecting, waiting on, or stopping Baseten training jobs."""
    parser = argparse.ArgumentParser(description="Safe Baseten truss train job utility.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_wait = sub.add_parser("wait", help="Wait for a Baseten training job to finish.")
    p_wait.add_argument("--project-id", required=True)
    p_wait.add_argument("--job-id", required=True)
    p_wait.add_argument("--poll-interval", type=int, default=20)
    p_wait.add_argument("--telemetry-path", type=Path, default=DEFAULT_TELEMETRY_PATH)

    p_logs = sub.add_parser("logs", help="Fetch tail logs for a Baseten training job.")
    p_logs.add_argument("--project-id", required=True)
    p_logs.add_argument("--job-id", required=True)
    p_logs.add_argument("--tail", type=int, default=80)

    p_stop = sub.add_parser("stop", help="Stop a running Baseten training job.")
    p_stop.add_argument("--project-id", required=True)
    p_stop.add_argument("--job-id", required=True)

    p_status = sub.add_parser("status", help="Show status of a Baseten training job.")
    p_status.add_argument("--project-id", required=True)
    p_status.add_argument("--job-id", required=True)

    args = parser.parse_args(argv)
    if args.cmd == "wait":
        res = wait_for_job(
            args.project_id,
            args.job_id,
            poll_interval_s=args.poll_interval,
            telemetry_path=args.telemetry_path,
        )
        print(json.dumps(res, indent=2), flush=True)  # noqa: T201
        return 0 if "COMPLETED" in str(res.get("status", "")) else 1
    if args.cmd == "logs":
        print(fetch_job_logs(args.project_id, args.job_id, tail=args.tail), flush=True)  # noqa: T201
        return 0
    if args.cmd == "stop":
        remote = get_remote()
        res = remote.api.stop_training_job(args.project_id, args.job_id)
        print(json.dumps(res, indent=2, default=str), flush=True)  # noqa: T201
        return 0
    if args.cmd == "status":
        remote = get_remote()
        res = remote.api.get_training_job(args.project_id, args.job_id)
        print(json.dumps(res, indent=2, default=str), flush=True)  # noqa: T201
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
