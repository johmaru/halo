"""Unit and mock-HTTP E2E tests for scripts/eval_baseline/."""

from __future__ import annotations

import json
import sys
import threading
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from scripts.eval_baseline.evaluate import (
    _build_prediction_record,
    is_loopback_url,
    load_eval_dataset,
    parse_hub_dataset_spec,
    resolve_eval_api_key,
)
from scripts.eval_baseline.evaluate import (
    main as evaluate_main,
)
from scripts.eval_baseline.metrics import (
    _compute_slice_metrics,
    compute_eval_report,
    render_markdown_report,
)
from scripts.eval_baseline.openai_client import (
    OpenAIChatConfig,
    call_chat_completion,
    normalize_message_response,
    resolve_chat_completions_url,
)
from scripts.eval_baseline.run_suite import main as run_suite_main
from scripts.offline_prep.holdout_seeds.bitwise import BITWISE_SEEDS
from verifier.models import RewardBreakdown, VerificationResult


def _make_sample_dataset(path: Path) -> None:
    seed0 = BITWISE_SEEDS[0]
    seed1 = BITWISE_SEEDS[1]
    rows = [
        {
            "func_id": seed0.func_id,
            "symbol_name": seed0.symbol_name,
            "category": seed0.category,
            "opt_level": "O1",
            "asm": "201120: mov eax, edi\n201122: ret",
            "ghidra_pseudo_c": (
                "undefined4 FUN_00201120(uint param_1) { return CONCAT22(0, (ushort)param_1); }"
            ),
            "reference_c": seed0.reference_c,
            "test_harness": seed0.test_harness,
            "expected_tests": seed0.expected_tests,
            "shared_header": seed0.shared_header,
        },
        {
            "func_id": seed1.func_id,
            "symbol_name": seed1.symbol_name,
            "category": seed1.category,
            "opt_level": "O2",
            "asm": "201200: popcnt rax, rdi\n201205: ret",
            "ghidra_pseudo_c": (
                "undefined4 FUN_00201200(ulong param_1) { return SUB84(param_1, 0); }"
            ),
            "reference_c": seed1.reference_c,
            "test_harness": seed1.test_harness,
            "expected_tests": seed1.expected_tests,
            "shared_header": seed1.shared_header,
        },
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def test_openai_url_and_message_normalization() -> None:
    assert (
        resolve_chat_completions_url("http://127.0.0.1:8080")
        == "http://127.0.0.1:8080/v1/chat/completions"
    )
    assert (
        resolve_chat_completions_url("http://127.0.0.1:8080/v1/")
        == "http://127.0.0.1:8080/v1/chat/completions"
    )
    assert (
        resolve_chat_completions_url(
            "https://aiplatform.googleapis.com/v1/projects/p/locations/global/endpoints/openapi"
        )
        == "https://aiplatform.googleapis.com/v1/projects/p/locations/global/endpoints/openapi/chat/completions"
    )
    assert (
        resolve_chat_completions_url(
            "https://generativelanguage.googleapis.com/v1beta/openai/"
        )
        == "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
    )
    msg_split = {"reasoning_content": "step 1", "content": "```c\nint f(void) { return 1; }\n```"}
    norm = normalize_message_response(msg_split)
    assert norm.startswith("<|channel>thought\nstep 1\n<channel|>\n```c")

    msg_truncated = {"reasoning_content": "still reasoning...", "content": ""}
    norm_trunc = normalize_message_response(msg_truncated)
    assert norm_trunc.startswith("<|channel>thought\nstill reasoning...")
    assert "<channel|>" not in norm_trunc


def test_openai_sse_streaming_and_token_provider_refresh() -> None:
    captured_requests: list[dict[str, Any]] = []
    captured_auths: list[str] = []

    class _Provider:
        def __init__(self) -> None:
            self.calls = 0
            self.invalidated = False

        def invalidate(self) -> None:
            self.invalidated = True

        def __call__(self) -> str:
            self.calls += 1
            return "fresh-token" if self.invalidated else "stale-token"

    provider = _Provider()

    class _StreamHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            del format, args

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            captured_requests.append(body)
            auth = self.headers.get("Authorization", "")
            captured_auths.append(auth)
            if auth == "Bearer stale-token":
                err = b'{"error": "expired"}'
                self.send_response(401)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err)))
                self.end_headers()
                self.wfile.write(err)
                return

            events = [
                {"choices": [{"delta": {"reasoning_content": "analyzing "}}]},
                {"choices": [{"delta": {"content": "```c\nint ok(void) "}}]},
                {"choices": [{"delta": {"content": "{ return 1; }\n```"}}]},
                {"choices": [], "usage": {"prompt_tokens": 111, "completion_tokens": 22}},
            ]
            chunks = [f"data: {json.dumps(ev)}\n\n".encode() for ev in events]
            chunks.append(b"data: [DONE]\n\n")
            payload = b"".join(chunks)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _StreamHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        cfg = OpenAIChatConfig(
            base_url=f"http://127.0.0.1:{port}/endpoints/openapi",
            model="google/gemma-4-26b-a4b-it-maas",
            api_key="",
            stream=True,
            max_retries=2,
            extra_body={"reasoning_effort": "medium"},
            api_key_provider=provider,
        )
        out = call_chat_completion([{"role": "user", "content": "hi"}], cfg)
    finally:
        server.shutdown()
        server.server_close()

    assert provider.invalidated is True
    assert captured_auths == ["Bearer stale-token", "Bearer fresh-token"]
    assert captured_requests[-1]["stream"] is True
    assert captured_requests[-1]["stream_options"] == {"include_usage": True}
    assert captured_requests[-1]["reasoning_effort"] == "medium"
    assert out.prompt_tokens == 111
    assert out.completion_tokens == 22
    assert (
        out.raw_response_text
    ) == "<|channel>thought\nanalyzing \n<channel|>\n```c\nint ok(void) { return 1; }\n```"


def test_evaluate_raw_ghidra_and_reference_modes(tmp_path: Path) -> None:
    ds_path = tmp_path / "mini.jsonl"
    _make_sample_dataset(ds_path)

    ref_json = tmp_path / "ref.json"
    ref_md = tmp_path / "ref.md"
    assert (
        evaluate_main(
            [
                "--dataset",
                str(ds_path),
                "--mode",
                "reference",
                "--output-json",
                str(ref_json),
                "--output-md",
                str(ref_md),
            ]
        )
        == 0
    )
    ref_report = json.loads(ref_json.read_text(encoding="utf-8"))
    assert ref_report["overall"]["total"] == 2
    assert ref_report["overall"]["pass_rate"] == 1.0
    assert ref_report["overall"]["mean_reward"] == 1.0
    assert ref_report["length_stats"]["prompt_chars"]["max"] > 0
    assert "| Category | N |" in render_markdown_report(ref_report)

    raw_json = tmp_path / "raw.json"
    assert (
        evaluate_main(
            [
                "--dataset",
                str(ds_path),
                "--mode",
                "raw_ghidra",
                "--output-json",
                str(raw_json),
            ]
        )
        == 0
    )
    raw_report = json.loads(raw_json.read_text(encoding="utf-8"))
    assert raw_report["overall"]["compile_rate"] == 0.0
    assert raw_report["overall"]["mean_reward"] == 0.0


def test_evaluate_openai_api_mode_with_mock_server(tmp_path: Path) -> None:
    ds_path = tmp_path / "mini.jsonl"
    _make_sample_dataset(ds_path)
    seed0_ref = BITWISE_SEEDS[0].reference_c
    seed1_ref = BITWISE_SEEDS[1].reference_c

    captured_requests: list[dict[str, Any]] = []

    class _MockHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            del format, args

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            captured_requests.append(body)
            user_msg = body["messages"][-1]["content"]

            if "bw_rotl32_mix" in user_msg:
                msg_obj: dict[str, Any] = {
                    "role": "assistant",
                    "content": (
                        "<|thought>\nAnalyzing rol instruction\n<channel|>\n"
                        f"```c\n{seed0_ref}```"
                    ),
                }
            else:
                msg_obj = {
                    "role": "assistant",
                    "reasoning_content": "Analyzing popcnt instruction",
                    "content": f"```c\n{seed1_ref}```",
                }

            resp_bytes = json.dumps(
                {
                    "id": "chatcmpl-mock",
                    "choices": [{"index": 0, "message": msg_obj, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 250, "completion_tokens": 90},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp_bytes)))
            self.end_headers()
            self.wfile.write(resp_bytes)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _MockHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        out_json = tmp_path / "api_report.json"
        out_preds = tmp_path / "preds.jsonl"
        cfg = OpenAIChatConfig(base_url=f"http://127.0.0.1:{port}/v1", model="gemma4-test")
        assert (
            evaluate_main(
                [
                    "--dataset",
                    str(ds_path),
                    "--mode",
                    "openai_api",
                    "--base-url",
                    cfg.base_url,
                    "--model",
                    cfg.model,
                    "--concurrency",
                    "2",
                    "--output-json",
                    str(out_json),
                    "--output-predictions",
                    str(out_preds),
                ]
            )
            == 0
        )
    finally:
        server.shutdown()
        server.server_close()

    assert len(captured_requests) == 2
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["overall"]["total"] == 2
    assert report["overall"]["pass_rate"] == 1.0
    assert report["overall"]["mean_reward"] == pytest.approx(1.0, abs=1e-6)
    assert report["api_errors"] == 0
    assert report["length_stats"]["api_prompt_tokens"]["max"] == 250
    assert report["length_stats"]["api_completion_tokens"]["max"] == 90
    assert out_preds.is_file()


def test_evaluate_opt_level_filter_and_resume(tmp_path: Path) -> None:
    ds_path = tmp_path / "mini.jsonl"
    _make_sample_dataset(ds_path)
    seed0 = BITWISE_SEEDS[0]
    seed1 = BITWISE_SEEDS[1]

    # Check --opt-level O2 filter in reference mode.
    opt_json = tmp_path / "opt_o2.json"
    assert (
        evaluate_main(
            [
                "--dataset",
                str(ds_path),
                "--mode",
                "reference",
                "--opt-level",
                "O2",
                "--quiet",
                "--output-json",
                str(opt_json),
            ]
        )
        == 0
    )
    opt_report = json.loads(opt_json.read_text(encoding="utf-8"))
    assert opt_report["overall"]["total"] == 1
    assert list(opt_report["by_opt_level"]) == ["O2"]

    # Check --resume skips valid cached record and retries failed api_error record.
    out_preds = tmp_path / "preds_resume.jsonl"
    out_json = tmp_path / "resume_report.json"
    out_preds.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "func_id": seed0.func_id,
                        "opt_level": "O1",
                        "prompt_tokens": 210,
                        "completion_tokens": 70,
                        "elapsed_s": 1.2,
                        "api_error": "",
                        "response": f"```c\n{seed0.reference_c}```",
                    }
                ),
                json.dumps(
                    {
                        "func_id": seed1.func_id,
                        "opt_level": "O2",
                        "prompt_tokens": None,
                        "completion_tokens": None,
                        "elapsed_s": 5.0,
                        "api_error": "timeout",
                        "response": "",
                    }
                ),
                "{corrupted trailing line",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    captured_requests: list[dict[str, Any]] = []

    class _ResumeHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            del format, args

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            captured_requests.append(body)
            resp_bytes = json.dumps(
                {
                    "id": "chatcmpl-resume",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": f"```c\n{seed1.reference_c}```",
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 260, "completion_tokens": 95},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp_bytes)))
            self.end_headers()
            self.wfile.write(resp_bytes)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _ResumeHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        assert (
            evaluate_main(
                [
                    "--dataset",
                    str(ds_path),
                    "--mode",
                    "openai_api",
                    "--base-url",
                    f"http://127.0.0.1:{port}/v1",
                    "--model",
                    "gemma4-test",
                    "--concurrency",
                    "1",
                    "--top-p",
                    "0.95",
                    "--top-k",
                    "64",
                    "--resume",
                    "--quiet",
                    "--output-json",
                    str(out_json),
                    "--output-predictions",
                    str(out_preds),
                ]
            )
            == 0
        )
    finally:
        server.shutdown()
        server.server_close()

    assert len(captured_requests) == 1
    assert captured_requests[0]["top_p"] == pytest.approx(0.95)
    assert captured_requests[0]["top_k"] == 64

    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["overall"]["total"] == 2
    assert report["overall"]["pass_rate"] == 1.0
    assert report["api_errors"] == 0

    pred_lines = out_preds.read_text(encoding="utf-8").splitlines()
    pred_rows = [json.loads(line) for line in pred_lines if line.strip()]
    assert [r["func_id"] for r in pred_rows] == [seed0.func_id, seed1.func_id]
    assert all(not r["api_error"] for r in pred_rows)


def test_run_suite_standard_and_hard_with_mock_server(tmp_path: Path) -> None:
    std_ds = tmp_path / "std.jsonl"
    hard_ds = tmp_path / "hard.jsonl"
    _make_sample_dataset(std_ds)
    _make_sample_dataset(hard_ds)
    std_out = tmp_path / "std_out"
    hard_out = tmp_path / "hard_out"
    summary_md = tmp_path / "summary.md"

    seed1 = BITWISE_SEEDS[1]

    class _SuiteHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            del format, args

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            resp_bytes = json.dumps(
                {
                    "id": "chatcmpl-suite",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": f"```c\n{seed1.reference_c}```",
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 60},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp_bytes)))
            self.end_headers()
            self.wfile.write(resp_bytes)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _SuiteHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        assert (
            run_suite_main(
                [
                    "--base-url",
                    f"http://127.0.0.1:{port}/v1",
                    "--model",
                    "Gemma-4-E4B-it-Q8_0",
                    "--tag",
                    "thinking_on",
                    "--opt-level",
                    "O2",
                    "--standard-dataset",
                    str(std_ds),
                    "--hard-dataset",
                    str(hard_ds),
                    "--standard-out-dir",
                    str(std_out),
                    "--hard-out-dir",
                    str(hard_out),
                    "--summary-md",
                    str(summary_md),
                    "--quiet",
                ]
            )
            == 0
        )
    finally:
        server.shutdown()
        server.server_close()

    suffix = "gemma_4_e4b_it_q8_0_thinking_on_o2"
    assert (std_out / f"report_{suffix}.json").is_file()
    assert (hard_out / f"report_{suffix}.json").is_file()
    assert (std_out / f"preds_{suffix}.jsonl").is_file()
    assert (hard_out / f"preds_{suffix}.jsonl").is_file()
    summary_text = summary_md.read_text(encoding="utf-8")
    assert "Standard (O2)" in summary_text
    assert "Hard (O2)" in summary_text


def test_parse_and_load_hub_eval_dataset(monkeypatch: pytest.MonkeyPatch) -> None:
    assert parse_hub_dataset_spec("johmaru/gemma-decompile-eval:standard") == (
        "johmaru/gemma-decompile-eval",
        "standard",
        "test",
    )
    assert parse_hub_dataset_spec("johmaru/gemma-decompile-eval:hard@validation") == (
        "johmaru/gemma-decompile-eval",
        "hard",
        "validation",
    )
    assert parse_hub_dataset_spec(
        "johmaru/gemma-decompile-eval",
        config="hard",
        split="test",
    ) == ("johmaru/gemma-decompile-eval", "hard", "test")

    captured: dict[str, Any] = {}

    class _FakeDataset(list):
        def select(self, indices: Any) -> list[dict[str, Any]]:
            return [self[i] for i in indices]

    def _fake_load_dataset(repo_id: str, config_name: str | None = None, *, split: str = "test"):
        captured["call"] = (repo_id, config_name, split)
        return _FakeDataset([{"func_id": "f1"}, {"func_id": "f2"}, {"func_id": "f3"}])

    fake_mod = types.SimpleNamespace(load_dataset=_fake_load_dataset)
    monkeypatch.setitem(sys.modules, "datasets", fake_mod)
    rows = load_eval_dataset("johmaru/gemma-decompile-eval:standard", limit=2)
    assert captured["call"] == ("johmaru/gemma-decompile-eval", "standard", "test")
    assert [r["func_id"] for r in rows] == ["f1", "f2"]

    # Explicit split override takes precedence over @split in spec.
    assert parse_hub_dataset_spec(
        "johmaru/gemma-decompile-eval:hard@validation",
        split="train",
    ) == ("johmaru/gemma-decompile-eval", "hard", "train")
    rows_override = load_eval_dataset(
        "johmaru/gemma-decompile-eval:hard@validation",
        split="train",
        limit=1,
    )
    assert captured["call"] == ("johmaru/gemma-decompile-eval", "hard", "train")
    assert [r["func_id"] for r in rows_override] == ["f1"]


def test_load_eval_dataset_friendly_errors_for_missing_datasets_and_private_hub(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "datasets", None)
    with pytest.raises(RuntimeError, match="datasets"):
        load_eval_dataset("johmaru/gemma-decompile-eval:standard")

    def _fail_load(*_args: Any, **_kwargs: Any) -> Any:
        raise OSError("401 Client Error: Unauthorized for private repo")

    monkeypatch.setitem(sys.modules, "datasets", types.SimpleNamespace(load_dataset=_fail_load))
    with pytest.raises(RuntimeError, match="HF_TOKEN"):
        load_eval_dataset("johmaru/gemma-decompile-eval:standard")


def test_evaluate_non_loopback_api_key_fail_fast(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for local_url in (
        "http://127.0.0.1:8000/v1",
        "http://localhost:8000/v1",
        "http://[::1]:8000/v1",
        "http://0.0.0.0:8000/v1",
    ):
        assert is_loopback_url(local_url)
    assert not is_loopback_url("https://inference.baseten.co/v1")
    assert not is_loopback_url("https://openrouter.ai/api/v1")

    monkeypatch.delenv("BASETEN_API_KEY", raising=False)
    assert resolve_eval_api_key("http://127.0.0.1:8000/v1", "BASETEN_API_KEY") == "EMPTY"
    assert resolve_eval_api_key("http://localhost:8000/v1", "") == "EMPTY"

    with pytest.raises(ValueError, match="BASETEN_API_KEY"):
        resolve_eval_api_key("https://inference.baseten.co/v1", "BASETEN_API_KEY")
    with pytest.raises(ValueError, match="Non-loopback"):
        resolve_eval_api_key("https://openrouter.ai/api/v1", "")

    ds_path = tmp_path / "mini.jsonl"
    _make_sample_dataset(ds_path)
    with pytest.raises(ValueError, match="BASETEN_API_KEY"):
        evaluate_main(
            [
                "--dataset",
                str(ds_path),
                "--mode",
                "openai_api",
                "--base-url",
                "https://inference.baseten.co/v1",
                "--model",
                "google/gemma-4-E4B-it",
                "--api-key-env",
                "BASETEN_API_KEY",
            ]
        )

    monkeypatch.setenv("BASETEN_API_KEY", "bt-secret-token")
    assert (
        resolve_eval_api_key("https://inference.baseten.co/v1", "BASETEN_API_KEY")
        == "bt-secret-token"
    )


def _make_verification_result(
    func_id: str,
    *,
    status: str = "ok",
    compiled: bool = True,
    reward: float = 1.0,
    extracted_code: str | None = "int f(void) { return 0; }",
    passed_cases: int = 1,
    total_cases: int = 1,
) -> VerificationResult:
    breakdown = RewardBreakdown(
        compile_score=0.2 if compiled else 0.0,
        zero_warning_score=0.1 if compiled else 0.0,
        ghidra_clean_score=0.1 if extracted_code is not None else 0.0,
        functional_score=0.6 if status == "ok" else 0.0,
        total=reward,
    )
    return VerificationResult(
        func_id=func_id,
        reward=reward,
        breakdown=breakdown,
        status=status,  # type: ignore[arg-type]
        extracted_code=extracted_code,
        compiled=compiled,
        passed_cases=passed_cases,
        total_cases=total_cases,
    )


def test_openai_finish_reason_extraction_non_streaming_and_streaming() -> None:
    scenarios: list[tuple[bool, Any, str | None]] = [
        (False, "stop", "stop"),
        (False, "length", "length"),
        (False, None, None),
        (True, "stop", "stop"),
        (True, "length", "length"),
        (True, None, None),
    ]
    call_index = 0

    class _FinishReasonHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            del format, args

        def do_POST(self) -> None:
            nonlocal call_index
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            is_stream, raw_reason, _expected = scenarios[call_index]
            call_index += 1

            if is_stream:
                final_choice: dict[str, Any] = {"index": 0, "delta": {}}
                if raw_reason is not None:
                    final_choice["finish_reason"] = raw_reason
                events = [
                    {"choices": [{"index": 0, "delta": {"content": "int ok(void) { return 1; }"}}]},
                    {"choices": [final_choice]},
                    {"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 5}},
                ]
                chunks = [f"data: {json.dumps(ev)}\n\n".encode() for ev in events]
                chunks.append(b"data: [DONE]\n\n")
                payload = b"".join(chunks)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            else:
                choice: dict[str, Any] = {
                    "index": 0,
                    "message": {"role": "assistant", "content": "int ok(void) { return 1; }"},
                }
                if raw_reason is not None:
                    choice["finish_reason"] = raw_reason
                payload = json.dumps(
                    {
                        "id": "chatcmpl-fr",
                        "choices": [choice],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _FinishReasonHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        for is_stream, _raw_reason, expected in scenarios:
            cfg = OpenAIChatConfig(
                base_url=f"http://127.0.0.1:{port}/v1",
                model="gemma4-test",
                stream=is_stream,
            )
            out = call_chat_completion([{"role": "user", "content": "hi"}], cfg)
            assert out.finish_reason == expected
    finally:
        server.shutdown()
        server.server_close()


def test_build_prediction_record_finish_reason() -> None:
    row = {"func_id": "fn_a", "opt_level": "O2", "category": "bitwise"}
    res = _make_verification_result("fn_a")

    rec_default = _build_prediction_record(row, res, "resp")
    assert rec_default["finish_reason"] is None

    rec_length = _build_prediction_record(row, res, "resp", finish_reason="length")
    assert rec_length["finish_reason"] == "length"

    rec_stop = _build_prediction_record(row, res, "resp", finish_reason="stop")
    assert rec_stop["finish_reason"] == "stop"


def test_metrics_truncation_format_error_and_finish_reason_counts() -> None:
    empty_slice = _compute_slice_metrics([])
    assert empty_slice["truncation_rate"] == 0.0
    assert empty_slice["format_error_rate"] == 0.0

    rows = [
        {"func_id": "f1", "opt_level": "O1", "category": "bitwise"},
        {"func_id": "f2", "opt_level": "O1", "category": "bitwise"},
        {"func_id": "f3", "opt_level": "O2", "category": "string"},
        {"func_id": "f4", "opt_level": "O2", "category": "string"},
    ]
    results = [
        _make_verification_result("f1", status="ok", compiled=True, reward=1.0),
        _make_verification_result(
            "f2",
            status="format_error",
            compiled=False,
            reward=0.0,
            extracted_code=None,
            passed_cases=0,
        ),
        _make_verification_result(
            "f3",
            status="format_error",
            compiled=False,
            reward=0.0,
            extracted_code=None,
            passed_cases=0,
        ),
        _make_verification_result("f4", status="compile_failed", compiled=False, reward=0.1),
    ]
    finish_reasons = ["stop", "length", None, "length"]

    report = compute_eval_report(
        rows,
        results,
        mode="openai_api",
        model_name="test-model",
        prompt_chars=[100, 100, 100, 100],
        completion_chars=[50, 200, 20, 200],
        finish_reasons=finish_reasons,
    )
    assert report["overall"]["truncation_rate"] == pytest.approx(0.5)
    assert report["overall"]["format_error_rate"] == pytest.approx(0.5)
    assert report["by_opt_level"]["O1"]["truncation_rate"] == pytest.approx(0.5)
    assert report["by_opt_level"]["O1"]["format_error_rate"] == pytest.approx(0.5)
    assert report["by_opt_level"]["O2"]["truncation_rate"] == pytest.approx(0.5)
    assert report["by_opt_level"]["O2"]["format_error_rate"] == pytest.approx(0.5)
    assert report["by_category"]["bitwise"]["truncation_rate"] == pytest.approx(0.5)
    assert report["by_category"]["string"]["format_error_rate"] == pytest.approx(0.5)
    assert report["finish_reason_counts"] == {"length": 2, "stop": 1, "unknown": 1}

    md = render_markdown_report(report)
    assert "| Truncated | Format Err |" in md
    assert "## Finish Reason Counts" in md
    assert "| `length` | 2 |" in md
    assert "| `stop` | 1 |" in md
    assert "| `unknown` | 1 |" in md

    # Backward compatibility: legacy rows without finish_reason key and omitted finish_reasons arg.
    legacy_report = compute_eval_report(
        rows,
        results,
        mode="openai_api",
        model_name="legacy-model",
        prompt_chars=[100, 100, 100, 100],
        completion_chars=[50, 200, 20, 200],
    )
    assert legacy_report["overall"]["truncation_rate"] == 0.0
    assert legacy_report["overall"]["format_error_rate"] == pytest.approx(0.5)
    assert legacy_report["finish_reason_counts"] == {"unknown": 4}

    # Backward compatibility: prediction rows carrying finish_reason directly in row dicts.
    pred_rows = [{**row, "finish_reason": fr} for row, fr in zip(rows, finish_reasons, strict=True)]
    from_rows_report = compute_eval_report(
        pred_rows,
        results,
        mode="openai_api",
        model_name="row-model",
        prompt_chars=[100, 100, 100, 100],
        completion_chars=[50, 200, 20, 200],
    )
    assert from_rows_report["overall"]["truncation_rate"] == pytest.approx(0.5)
    assert from_rows_report["finish_reason_counts"] == {"length": 2, "stop": 1, "unknown": 1}

    # Backward compatibility: rendering a legacy report dict lacking the new keys.
    legacy_dict = {
        "mode": "openai_api",
        "model": "old",
        "overall": {
            "total": 1,
            "compile_rate": 1.0,
            "zero_warning_rate": 1.0,
            "ghidra_clean_rate": 1.0,
            "compiled_and_clean_rate": 1.0,
            "pass_rate": 1.0,
            "mean_reward": 1.0,
        },
        "by_opt_level": {},
        "by_category": {},
        "status_counts": {"ok": 1},
        "length_stats": {},
    }
    legacy_md = render_markdown_report(legacy_dict)
    assert "| overall | 1 | 100.0% | 100.0% | 100.0% | 100.0% | 0.0% | 0.0% | 1.0000 |" in legacy_md
    assert "## Finish Reason Counts" not in legacy_md


def test_evaluate_openai_api_truncation_format_error_and_resume_compat(tmp_path: Path) -> None:
    ds_path = tmp_path / "mini.jsonl"
    _make_sample_dataset(ds_path)
    seed0 = BITWISE_SEEDS[0]
    seed1 = BITWISE_SEEDS[1]

    class _MixedHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            del format, args

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            user_msg = body["messages"][-1]["content"]
            if seed0.symbol_name in user_msg:
                choice = {
                    "index": 0,
                    "message": {"role": "assistant", "content": f"```c\n{seed0.reference_c}```"},
                    "finish_reason": "stop",
                }
            else:
                choice = {
                    "index": 0,
                    "message": {"role": "assistant", "content": "not valid fenced code"},
                    "finish_reason": "length",
                }
            resp_bytes = json.dumps(
                {
                    "id": "chatcmpl-mixed",
                    "choices": [choice],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 80},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp_bytes)))
            self.end_headers()
            self.wfile.write(resp_bytes)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _MixedHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        out_json = tmp_path / "mixed_report.json"
        out_md = tmp_path / "mixed_report.md"
        out_preds = tmp_path / "mixed_preds.jsonl"
        assert (
            evaluate_main(
                [
                    "--dataset",
                    str(ds_path),
                    "--mode",
                    "openai_api",
                    "--base-url",
                    f"http://127.0.0.1:{port}/v1",
                    "--model",
                    "gemma4-test",
                    "--require-fence",
                    "--concurrency",
                    "1",
                    "--quiet",
                    "--output-json",
                    str(out_json),
                    "--output-md",
                    str(out_md),
                    "--output-predictions",
                    str(out_preds),
                ]
            )
            == 0
        )

        # Resume from the written predictions (preserving finish_reason without calling server again).
        resumed_json = tmp_path / "resumed_report.json"
        assert (
            evaluate_main(
                [
                    "--dataset",
                    str(ds_path),
                    "--mode",
                    "openai_api",
                    "--base-url",
                    f"http://127.0.0.1:{port}/v1",
                    "--model",
                    "gemma4-test",
                    "--require-fence",
                    "--concurrency",
                    "1",
                    "--resume",
                    "--quiet",
                    "--output-json",
                    str(resumed_json),
                    "--output-predictions",
                    str(out_preds),
                ]
            )
            == 0
        )
    finally:
        server.shutdown()
        server.server_close()

    pred_rows = [
        json.loads(line)
        for line in out_preds.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [r["finish_reason"] for r in pred_rows] == ["stop", "length"]
    assert [r["func_id"] for r in pred_rows] == [seed0.func_id, seed1.func_id]

    for report_path in (out_json, resumed_json):
        report = json.loads(report_path.read_text(encoding="utf-8"))
        assert report["overall"]["truncation_rate"] == pytest.approx(0.5)
        assert report["overall"]["format_error_rate"] == pytest.approx(0.5)
        assert report["by_opt_level"]["O1"]["truncation_rate"] == 0.0
        assert report["by_opt_level"]["O2"]["truncation_rate"] == 1.0
        assert report["by_opt_level"]["O2"]["format_error_rate"] == 1.0
        assert report["finish_reason_counts"] == {"length": 1, "stop": 1}

    md_text = out_md.read_text(encoding="utf-8")
    assert "| Truncated | Format Err |" in md_text
    assert "## Finish Reason Counts" in md_text
