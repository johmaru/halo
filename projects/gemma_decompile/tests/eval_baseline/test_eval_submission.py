"""Unit tests for reproducible one-command submission evaluator metrics and repeat aggregation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from scripts.eval_baseline.eval_submission import (
    DEFAULT_CHAT_TEMPLATE,
    DEFAULT_THINKING_ON_TEMPLATE,
    _evaluate_model_hf,
    _evaluate_model_vllm,
    aggregate_repeats,
    compute_combined_metrics,
    compute_safe_max_tokens,
    compute_suite_metrics,
    parse_seeds_arg,
    render_summary_markdown,
    resolve_backend,
    resolve_eval_defaults,
    strip_trailing_stop_tokens,
)
from scripts.eval_baseline.openai_client import (
    OpenAIChatConfig,
    resolve_effective_max_tokens,
)
from verifier.extractor import extract_c_code
from verifier.models import RewardBreakdown, VerificationResult


def _pred(
    *,
    passed: int = 4,
    total: int = 4,
    compiled: bool = True,
    warnings: int = 0,
    reward: float = 1.0,
    finish_reason: str = "stop",
    ghidra_artifacts: list[str] | None = None,
    status: str = "ok",
) -> dict:
    return {
        "status": status,
        "compiled": compiled,
        "warning_count": warnings,
        "ghidra_artifacts": ghidra_artifacts or [],
        "safety_violations": [],
        "passed_cases": passed,
        "total_cases": total,
        "reward": reward,
        "finish_reason": finish_reason,
        "api_error": "",
    }


def test_parse_seeds_and_resolve_backend() -> None:
    assert parse_seeds_arg(None, None) == [42]
    assert parse_seeds_arg(7, None) == [7]
    assert parse_seeds_arg(7, "42, 43, 44") == [42, 43, 44]
    with pytest.raises(ValueError, match="at least one"):
        parse_seeds_arg(None, " , ")
    assert resolve_backend("vllm") == "vllm"
    assert resolve_backend("hf") == "hf"
    assert resolve_backend("auto") in {"vllm", "hf"}


def test_compute_combined_metrics_macro_micro_and_perfect_clean() -> None:
    # Standard: 4 rows -> 2 full pass (1 perfect clean, 1 with warning), 1 compile-fail, 1 partial
    std_preds = [
        _pred(passed=4, total=4, warnings=0, reward=1.0),
        _pred(passed=4, total=4, warnings=2, reward=0.95),
        _pred(passed=2, total=4, warnings=0, reward=0.60),
        _pred(passed=0, total=4, compiled=False, warnings=0, reward=0.0, status="compile_failed"),
    ]
    # Hard: 2 rows -> 1 perfect clean, 1 truncated fail
    hrd_preds = [
        _pred(passed=4, total=4, warnings=0, reward=1.0),
        _pred(passed=0, total=4, compiled=True, warnings=1, reward=0.10, finish_reason="length"),
    ]

    std_m = compute_suite_metrics(std_preds)
    assert std_m["pass_rate"] == pytest.approx(0.5)
    assert std_m["perfect_clean_rate"] == pytest.approx(0.25)
    assert std_m["zero_warning_rate"] == pytest.approx(0.5)
    assert std_m["compile_rate"] == pytest.approx(0.75)

    combined = compute_combined_metrics(std_preds, hrd_preds)
    # Macro (0.5/0.5): pass = 0.5*(0.5 + 0.5) = 0.5; perfect_clean = 0.5*(0.25 + 0.5) = 0.375
    assert combined["macro_suite"]["pass_rate"] == pytest.approx(0.5)
    assert combined["macro_suite"]["perfect_clean_rate"] == pytest.approx(0.375)
    # Micro (N=6): pass = 3/6 = 0.5; perfect_clean = 2/6 = 0.333333
    assert combined["combined_micro"]["pass_rate"] == pytest.approx(0.5)
    assert combined["combined_micro"]["perfect_clean_rate"] == pytest.approx(2 / 6, abs=1e-5)
    assert combined["hard"]["truncation_count"] == 1


def test_aggregate_repeats_mean_std_and_markdown_render(tmp_path: Path) -> None:
    rep1 = compute_combined_metrics(
        [_pred(reward=1.0), _pred(passed=0, reward=0.0, compiled=False, status="compile_failed")],
        [_pred(reward=1.0)],
    )
    rep2 = compute_combined_metrics(
        [_pred(reward=1.0), _pred(reward=1.0)],
        [_pred(reward=1.0)],
    )
    agg = aggregate_repeats(
        [
            {"seed": 42, "metrics": rep1},
            {"seed": 43, "metrics": rep2},
        ]
    )
    assert agg["standard"]["pass_rate"]["values"] == [0.5, 1.0]
    assert agg["standard"]["pass_rate"]["mean"] == pytest.approx(0.75)
    assert agg["standard"]["pass_rate"]["std"] == pytest.approx(0.353553, abs=1e-5)
    assert agg["hard"]["pass_rate"]["mean"] == pytest.approx(1.0)
    assert agg["hard"]["pass_rate"]["std"] == pytest.approx(0.0)

    md = render_summary_markdown(
        {
            "eval_dataset": "johmaru/gemma-decompile-eval",
            "backend": "vllm",
            "seeds": [42, 43],
            "temperature": 0.0,
            "models": {"final": {"model_id": "m", "aggregate": agg}},
        }
    )
    assert "Macro (0.5/0.5)" in md
    assert "Perfect Clean" in md
    assert "75.00%" in md


def test_thinking_on_defaults_safe_max_tokens_and_truncation_rejection() -> None:
    tmpl_off, mt_off, mml_off = resolve_eval_defaults(
        thinking_on=False, chat_template=None, max_tokens=None, max_model_len=None
    )
    assert tmpl_off == DEFAULT_CHAT_TEMPLATE
    assert (mt_off, mml_off) == (8192, 24576)

    tmpl_on, mt_on, mml_on = resolve_eval_defaults(
        thinking_on=True, chat_template=None, max_tokens=None, max_model_len=None
    )
    assert tmpl_on == DEFAULT_THINKING_ON_TEMPLATE and tmpl_on.is_file()
    assert (mt_on, mml_on) == (16384, 24576)

    # Max holdout prompt is 12,373 tok -> dynamically clamped to 24576 - 12373 - 64 = 12,139 (< 24576).
    assert compute_safe_max_tokens(16384, 12373, 24576) == 12139
    assert compute_safe_max_tokens(16384, 4000, 24576) == 16384
    assert compute_safe_max_tokens(16384, 24500, 24576, margin=64) == 256

    dyn_cfg = OpenAIChatConfig(
        base_url="http://127.0.0.1:8000/v1",
        model="m",
        max_tokens=16384,
        max_model_len=24576,
        prompt_token_margin=64,
        prompt_token_counter=lambda _msgs: 12373,
    )
    assert resolve_effective_max_tokens([{"role": "user", "content": "x"}], dyn_cfg) == 12139

    # Trailing stop tokens stripped without touching <|channel> / <channel|>.
    raw = "<|channel>thought\nTrace\n<channel|>\n```c\nint f(void){return 0;}\n```<turn|>\n"
    stripped = strip_trailing_stop_tokens(raw)
    assert "<|channel>thought" in stripped and "<channel|>" in stripped
    assert not stripped.endswith("<turn|>")

    # Truncated predictions must NEVER count as full pass even if status == ok & passed == total.
    trunc_pass = _pred(passed=4, total=4, compiled=True, reward=1.0, finish_reason="length")
    m = compute_suite_metrics([trunc_pass])
    assert m["pass_count"] == 0
    assert m["perfect_clean_count"] == 0
    assert m["truncation_count"] == 1


def test_evaluate_model_hf_thinking_on_preserves_delimiters_and_rejects_unclosed_or_length(
    tmp_path: Path,
) -> None:
    """Verify HF fallback uses skip_special_tokens=False, post-<channel|> extraction, and 0 on length."""
    torch = pytest.importorskip("torch")
    import jinja2  # noqa: PLC0415

    decoded_calls: list[bool] = []
    responses = [
        # Row 0: clean Thinking-ON with a trap draft block inside thought -> post-<channel|> wins
        "<|channel>thought\nDraft:\n```c\nint bad_draft(void){return 9;}\n```\n<channel|>\n"
        "```c\nint f0(void){return 1;}\n```<turn|>",
        # Row 1: unclosed thinking block -> format_error / compiled=False / reward=0.0
        "<|channel>thought\nStill reasoning with draft ```c\nint f1(void){return 1;}\n```",
        # Row 2: hits max_new_tokens (finish_reason == length) -> forced reward=0.0 & pass=0
        "<|channel>thought\nDone\n<channel|>\n```c\nint f2(void){return 1;}\n```",
    ]
    row_lengths = [10, 10, 16]  # row 2 hits max_tokens=16 -> length

    class _FakeTokenizer:
        pad_token_id = 0
        eos_token_id = 1
        pad_token = "<pad>"
        eos_token = "<eos>"
        padding_side = "left"
        chat_template = ""

        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            *,
            tokenize: bool = False,
            add_generation_prompt: bool = True,
            **kwargs: Any,
        ) -> str:
            assert not tokenize and add_generation_prompt
            assert kwargs.get("enable_thinking") is True
            env = jinja2.Environment(autoescape=False, keep_trailing_newline=True)
            env.globals["raise_exception"] = lambda msg: (_ for _ in ()).throw(ValueError(msg))
            rendered = env.from_string(self.chat_template).render(
                messages=messages, bos_token="<bos>", add_generation_prompt=True
            )
            assert "<|think|>\n" in rendered
            return rendered

        def __call__(self, prompts: list[str], *, return_tensors: str = "pt", padding: bool = True):
            del return_tensors, padding
            ids = torch.ones((len(prompts), 4), dtype=torch.long)

            class _Batch(dict):
                def to(self, _dev: Any) -> _Batch:
                    return self

            return _Batch({"input_ids": ids})

        def decode(self, token_ids: Any, *, skip_special_tokens: bool = True) -> str:
            decoded_calls.append(skip_special_tokens)
            row_idx = int(token_ids[0].item()) - 100
            return responses[row_idx]

    class _FakeModel:
        device = "cpu"

        def eval(self) -> None:
            pass

        def generate(self, input_ids: Any, **kwargs: Any) -> Any:
            bsz, plen = input_ids.shape
            max_new = int(kwargs["max_new_tokens"])
            out = torch.zeros((bsz, plen + max_new), dtype=torch.long)
            out[:, :plen] = input_ids
            for i in range(bsz):
                rlen = min(max_new, row_lengths[i])
                out[i, plen : plen + rlen] = 100 + i
            return out

    class _StubVerifier:
        def __init__(self, _cfg: Any) -> None:
            pass

        def verify_batch(self, texts: list[str], tasks: list[Any]) -> list[VerificationResult]:
            out: list[VerificationResult] = []
            for txt, task in zip(texts, tasks, strict=True):
                code, err = extract_c_code(txt)
                if code is None:
                    out.append(
                        VerificationResult(
                            func_id=task.func_id,
                            status="format_error",
                            compiled=False,
                            reward=0.0,
                            breakdown=RewardBreakdown(0.0, 0.0, 0.0, 0.0, 0.0),
                            extracted_code=None,
                            total_cases=task.expected_tests,
                            error_detail=err or "format_error",
                        )
                    )
                else:
                    assert "bad_draft" not in code
                    out.append(
                        VerificationResult(
                            func_id=task.func_id,
                            status="ok",
                            compiled=True,
                            warning_count=0,
                            passed_cases=task.expected_tests,
                            total_cases=task.expected_tests,
                            reward=1.0,
                            breakdown=RewardBreakdown(0.15, 0.05, 0.05, 0.75, 1.0),
                            extracted_code=code,
                        )
                    )
            return out

    fake_rows = [
        {
            "func_id": f"f{i}",
            "symbol_name": f"f{i}",
            "asm": "ret",
            "ghidra_pseudo_c": f"int f{i}(void){{return 1;}}",
            "test_harness": "int main(void){return 0;}",
            "expected_tests": 2,
            "opt_level": "O2",
            "category": "bitwise",
        }
        for i in range(3)
    ]

    with (
        patch("transformers.AutoTokenizer.from_pretrained", return_value=_FakeTokenizer()),
        patch("transformers.AutoModelForCausalLM.from_pretrained", return_value=_FakeModel()),
        patch("scripts.eval_baseline.eval_submission.CVerifier", _StubVerifier),
        patch(
            "scripts.eval_baseline.eval_submission.load_eval_dataset",
            side_effect=lambda ds, limit=None: fake_rows if ds.endswith(":standard") else fake_rows[:1],
        ),
    ):
        reps = _evaluate_model_hf(
            model_id="johmaru/revenant-e4b-thinking",
            tag="final",
            eval_dataset="johmaru/gemma-decompile-eval",
            seeds=[42],
            output_dir=tmp_path,
            chat_template=DEFAULT_THINKING_ON_TEMPLATE,
            max_tokens=16,
            temperature=0.0,
            hf_batch_size=8,
            compiler=None,
            limit=None,
            max_model_len=32768,
            thinking_on=True,
        )

    assert decoded_calls and all(flag is False for flag in decoded_calls)
    std_m = reps[0]["metrics"]["standard"]
    assert std_m["pass_count"] == 1  # only Row 0 passes; Row 1 unclosed, Row 2 length-truncated
    assert std_m["perfect_clean_count"] == 1
    assert std_m["truncation_count"] == 1


def test_evaluate_model_vllm_thinking_on_wires_template_probe_and_extra_body(tmp_path: Path) -> None:
    """Verify vLLM Thinking-ON passes gemma4-text-thinking-on.jinja, skip_special_tokens=False, and probe."""
    captured_serve: list[list[str]] = []
    captured_api_cfgs: list[Any] = []

    def _fake_popen(cmd: list[str], **_kw: Any) -> MagicMock:
        captured_serve.append(cmd)
        proc = MagicMock()
        proc.poll.return_value = None
        return proc

    def _fake_eval_rows(rows: list[Any], *, openai_config: Any, predictions_path: Path, **_kw: Any):
        captured_api_cfgs.append(openai_config)
        lines = [
            json.dumps(
                {
                    "func_id": r["func_id"],
                    "opt_level": r.get("opt_level", "O2"),
                    "status": "ok",
                    "compiled": True,
                    "warning_count": 0,
                    "ghidra_artifacts": [],
                    "safety_violations": [],
                    "passed_cases": 2,
                    "total_cases": 2,
                    "reward": 1.0,
                    "finish_reason": "stop",
                    "api_error": "",
                }
            )
            for r in rows
        ]
        predictions_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return []

    def _fake_load(spec: str, **_kw: Any) -> list[dict[str, Any]]:
        if spec.endswith(":hard"):
            return [{"func_id": "h0", "opt_level": "O3"}]
        return [{"func_id": "s0", "opt_level": "O2"}]

    probe_mock = MagicMock()
    with (
        patch("subprocess.Popen", side_effect=_fake_popen),
        patch("scripts.eval_baseline.eval_submission._wait_for_vllm"),
        patch("scripts.eval_baseline.eval_submission._run_vllm_thinking_probe", probe_mock),
        patch("scripts.eval_baseline.eval_submission._build_prompt_token_counter", return_value=None),
        patch("scripts.eval_baseline.eval_submission._stop_process"),
        patch("scripts.eval_baseline.eval_submission.load_eval_dataset", side_effect=_fake_load),
        patch("scripts.eval_baseline.eval_submission.evaluate_rows", side_effect=_fake_eval_rows),
    ):
        reps = _evaluate_model_vllm(
            model_id="johmaru/revenant-e4b-thinking",
            tag="final",
            eval_dataset="johmaru/gemma-decompile-eval",
            seeds=[42],
            output_dir=tmp_path,
            chat_template=DEFAULT_THINKING_ON_TEMPLATE,
            max_model_len=24576,
            max_tokens=16384,
            temperature=0.0,
            concurrency=96,
            gpu_memory_utilization=0.92,
            compiler=None,
            limit=None,
            thinking_on=True,
        )

    assert len(captured_serve) == 1
    assert str(DEFAULT_THINKING_ON_TEMPLATE) in captured_serve[0]
    assert "24576" in captured_serve[0]
    assert "--max-num-seqs" in captured_serve[0]
    probe_mock.assert_called_once()
    assert len(captured_api_cfgs) == 1
    for cfg in captured_api_cfgs:
        assert cfg.max_tokens == 16384
        assert cfg.max_model_len == 24576
        assert cfg.extra_body["skip_special_tokens"] is False
        assert cfg.extra_body["chat_template_kwargs"] == {"enable_thinking": True}
    assert reps[0]["metrics"]["macro_suite"]["pass_rate"] == pytest.approx(1.0)
