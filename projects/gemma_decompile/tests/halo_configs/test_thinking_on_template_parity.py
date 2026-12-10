"""Gate 1 parity tests for gemma4-text-thinking-on.jinja, Halo Offline GRPO, Verifier, and batch-n."""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import jinja2
import pytest
import yaml
from prompts.decompile import build_decompile_messages
from scripts.eval_baseline.openai_client import OpenAIChatConfig, call_chat_completion_n
from scripts.train.run_hf_job import (
    THINKING_ON_TEMPLATE,
    build_hf_job_command,
    build_student_rollouts_command,
    build_vllm_thinking_probe_command,
)
from scripts.train_prep.build_halo_datasets import (
    build_halo_datasets,
    compute_strict_pass_gated_reward,
)
from scripts.train_prep.endpoint import EndpointSpec
from scripts.train_prep.generate_rollouts import _score_rollout_output, collect_student_rollouts
from verifier.extractor import extract_c_code
from verifier.models import RewardBreakdown, VerificationResult, VerificationTask

PROJECT_ROOT = Path(__file__).resolve().parents[2]
HALO_ROOT = Path(__file__).resolve().parents[4]
TEMPLATE_ON_PATH = PROJECT_ROOT / "configs" / "halo" / "templates" / "gemma4-text-thinking-on.jinja"
TEMPLATE_TOGGLE_PATH = (
    PROJECT_ROOT / "configs" / "halo" / "templates" / "gemma4-text-thinking-toggle.jinja"
)
PROMPT_COMPLETION_PATH = HALO_ROOT / "halo" / "data" / "pipeline" / "prompt_completion.py"


class _SyntheticGemma4Tokenizer:
    """Deterministic Gemma-4 tokenizer matching real E4B special IDs and BOS non-emission."""

    SPECIALS: tuple[str, ...] = (
        "<pad>",
        "<eos>",
        "<bos>",
        "<|turn>",
        "<turn|>",
        "<|channel>",
        "<channel|>",
        "<|think|>",
    )

    def __init__(self, chat_template: str) -> None:
        self.chat_template = chat_template
        self._tok2id: dict[str, int] = {
            "<pad>": 0,
            "<eos>": 1,
            "<bos>": 2,
            "<|think|>": 98,
            "<|channel>": 100,
            "<channel|>": 101,
            "<|turn>": 105,
            "<turn|>": 106,
        }
        self._id2tok: dict[int, str] = {idx: tok for tok, idx in self._tok2id.items()}
        self._next_id = 200
        self.bos_token = "<bos>"
        self.bos_token_id = 2
        self.eos_token = "<eos>"
        self.eos_token_id = 1
        self.pad_token = "<pad>"
        self.pad_token_id = 0
        self.turn_start_id = 105
        self.turn_end_id = 106
        self.channel_start_id = 100
        self.channel_end_id = 101
        self.think_id = 98
        env = jinja2.Environment(autoescape=False, keep_trailing_newline=True)
        env.globals["raise_exception"] = lambda msg: (_ for _ in ()).throw(ValueError(msg))
        self._tmpl = env.from_string(chat_template)

    def apply_chat_template(
        self,
        conversation: list[dict[str, Any]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
        **template_kwargs: Any,
    ) -> str:
        assert not tokenize
        return self._tmpl.render(
            messages=conversation,
            bos_token=self.bos_token,
            add_generation_prompt=add_generation_prompt,
            **template_kwargs,
        )

    def _split_tokens(self, text: str) -> list[str]:
        tokens: list[str] = []
        i = 0
        n = len(text)
        while i < n:
            matched = False
            for sp in self.SPECIALS:
                if text.startswith(sp, i):
                    tokens.append(sp)
                    i += len(sp)
                    matched = True
                    break
            if matched:
                continue
            if text[i] == "\n":
                tokens.append("\n")
                i += 1
                continue
            j = i + 1
            while (
                j < n
                and text[j] != "\n"
                and not any(text.startswith(sp, j) for sp in self.SPECIALS)
            ):
                if text[j] == " ":
                    j += 1
                    break
                j += 1
            tokens.append(text[i:j])
            i = j
        return tokens

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        # Real Gemma-4 post-processor emits [] for empty text under add_special_tokens=True.
        ids: list[int] = []
        for tok in self._split_tokens(text):
            if tok not in self._tok2id:
                self._tok2id[tok] = self._next_id
                self._id2tok[self._next_id] = tok
                self._next_id += 1
            ids.append(self._tok2id[tok])
        return ids

    def __call__(
        self,
        text: str,
        *,
        add_special_tokens: bool = False,
        truncation: bool = False,
        max_length: int | None = None,
    ) -> dict[str, list[int]]:
        ids = self.encode(text, add_special_tokens=add_special_tokens)
        if truncation and max_length is not None:
            ids = ids[:max_length]
        return {"input_ids": ids}

    def decode(self, ids: list[int]) -> str:
        return "".join(self._id2tok[i] for i in ids)


def _load_halo_prompt_completion_module() -> types.ModuleType:
    """Load Halo's real ``halo/data/pipeline/prompt_completion.py`` with lightweight CPU stubs."""
    stubs: dict[str, types.ModuleType] = {}
    for pkg_name in (
        "halo",
        "halo.data",
        "halo.data.pipeline",
        "halo.models",
        "halo.models.introspection",
        "halo.runtime",
        "transformers",
    ):
        mod = types.ModuleType(pkg_name)
        mod.__path__ = []
        stubs[pkg_name] = mod

    stubs["transformers"].PreTrainedTokenizerBase = object  # type: ignore[attr-defined]
    ranks_mod = types.ModuleType("halo.runtime.ranks")
    ranks_mod.is_global_main_process = lambda: True  # type: ignore[attr-defined]
    stubs["halo.runtime.ranks"] = ranks_mod

    ctx_mod = types.ModuleType("halo.models.introspection.context_window")
    ctx_mod.is_bounded_length = lambda v: v is not None and v > 0  # type: ignore[attr-defined]
    stubs["halo.models.introspection.context_window"] = ctx_mod

    chat_render_mod = types.ModuleType("halo.data.chat_render")
    # Real Gemma-4 tokenizer does not auto-prepend BOS; template emits it.
    chat_render_mod.lacks_emitted_bos = lambda ids, tok: False  # type: ignore[attr-defined]
    stubs["halo.data.chat_render"] = chat_render_mod

    saved_names = set(stubs) | {"halo.data.turn_markers"}
    saved = {name: sys.modules.get(name) for name in saved_names}
    try:
        sys.modules.update(stubs)
        tm_spec = importlib.util.spec_from_file_location(
            "halo.data.turn_markers", HALO_ROOT / "halo" / "data" / "turn_markers.py"
        )
        assert tm_spec is not None and tm_spec.loader is not None
        tm_mod = importlib.util.module_from_spec(tm_spec)
        sys.modules["halo.data.turn_markers"] = tm_mod
        tm_spec.loader.exec_module(tm_mod)

        pc_spec = importlib.util.spec_from_file_location(
            "_halo_prompt_completion_under_test", PROMPT_COMPLETION_PATH
        )
        assert pc_spec is not None and pc_spec.loader is not None
        pc_mod = importlib.util.module_from_spec(pc_spec)
        pc_spec.loader.exec_module(pc_mod)
        return pc_mod
    finally:
        for name, orig in saved.items():
            if orig is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = orig


def _sample_prompt_and_thought_reply() -> tuple[list[dict[str, str]], str]:
    prompt_msgs = build_decompile_messages(
        symbol_name="add_sat_u32",
        asm="add edi, esi\ncmovc eax, edx\nret",
        ghidra_pseudo_c="uint add_sat_u32(uint a, uint b) { return a + b; }",
    )
    raw_reply = (
        "<|channel>thought\n"
        "Let's trace the carry flag from `add edi, esi`.\n"
        "Draft:\n```c\nuint32_t bad_draft(void) { return 0; }\n```\n"
        "Actually check saturation: if sum < a return UINT32_MAX.\n"
        "<channel|>\n"
        "```c\n"
        "#include <stdint.h>\n"
        "uint32_t add_sat_u32(uint32_t a, uint32_t b) {\n"
        "    uint32_t s = a + b;\n"
        "    return (s < a) ? UINT32_MAX : s;\n"
        "}\n"
        "```"
    )
    return prompt_msgs, raw_reply


def test_thinking_on_template_matches_toggle_enable_thinking_and_preserves_thought() -> None:
    """1. vLLM prompt matches Thinking-ON toggle; 2. inline thought is never stripped or doubled."""
    prompt_msgs, raw_reply = _sample_prompt_and_thought_reply()
    tok_on = _SyntheticGemma4Tokenizer(TEMPLATE_ON_PATH.read_text(encoding="utf-8"))
    tok_toggle = _SyntheticGemma4Tokenizer(TEMPLATE_TOGGLE_PATH.read_text(encoding="utf-8"))

    vllm_prompt_on = tok_on.apply_chat_template(prompt_msgs, add_generation_prompt=True)
    vllm_prompt_toggle_true = tok_toggle.apply_chat_template(
        prompt_msgs, add_generation_prompt=True, enable_thinking=True
    )
    assert vllm_prompt_on == vllm_prompt_toggle_true
    assert vllm_prompt_on.startswith("<bos><|turn>system\n<|think|>\n")
    assert vllm_prompt_on.endswith("<turn|>\n<|turn>model\n")
    assert "<|channel>thought" not in vllm_prompt_on

    # Full conversation with inline thought must preserve thought verbatim without double-wrapping.
    full = tok_on.apply_chat_template(
        [*prompt_msgs, {"role": "assistant", "content": raw_reply}],
        add_generation_prompt=False,
    )
    assert full.count("<|think|>") == 1
    assert full.count("<|channel>thought") == 1
    assert full.count("<channel|>") == 1
    assert full == f"{vllm_prompt_on}{raw_reply}<turn|>\n"

    # Separate reasoning field must render cleanly without double-wrapping either.
    sep = tok_on.apply_chat_template(
        [
            *prompt_msgs,
            {
                "role": "assistant",
                "reasoning": "Check overflow.",
                "content": "```c\nint f(void) { return 1; }\n```",
            },
        ],
        add_generation_prompt=False,
    )
    assert sep.count("<|channel>thought") == 1
    assert sep.count("<channel|>") == 1
    assert "<|channel>thought\nCheck overflow.\n<channel|>```c\n" in sep


def test_halo_offline_grpo_token_parity_and_masking_synthetic() -> None:
    """Verify exact 1-token parity between vLLM and Halo Offline GRPO prompt+completion splits."""
    pc = _load_halo_prompt_completion_module()
    prompt_msgs, raw_reply = _sample_prompt_and_thought_reply()
    tok = _SyntheticGemma4Tokenizer(TEMPLATE_ON_PATH.read_text(encoding="utf-8"))
    eos_ids = frozenset({tok.eos_token_id, tok.turn_end_id})

    # vLLM serving side: add_generation_prompt=True, then model generates raw_reply + <turn|>\n.
    vllm_prompt_text = tok.apply_chat_template(prompt_msgs, add_generation_prompt=True)
    vllm_prompt_ids = tok.encode(vllm_prompt_text, add_special_tokens=False)
    vllm_gen_ids = tok.encode(f"{raw_reply}<turn|>\n", add_special_tokens=False)
    vllm_full_ids = vllm_prompt_ids + vllm_gen_ids

    # Halo Offline GRPO side (scripts/training/grpo/offline.py:render_offline_grpo_row).
    halo_prompt_text, (halo_comp_text,) = pc.render_prompt_completions(
        lambda conv: tok.apply_chat_template(conv, tokenize=False, add_generation_prompt=False),
        prompt_msgs,
        [("completions", [{"role": "assistant", "content": raw_reply}])],
    )
    halo_prompt_ids, (halo_comp_ids,) = pc.tokenize_prompt_completions(
        halo_prompt_text,
        [halo_comp_text],
        tok,
        max_prompt_length=14336,
        max_completion_length=10240,
        truncation_mode="keep_end",
        joint_boundary=False,
        eos_token_ids=eos_ids,
    )

    # 1. Exact 1-token-for-1-token parity of full sequence and vLLM generation prompt prefix.
    model_prefix_ids = tok.encode("<|turn>model\n", add_special_tokens=False)
    assert halo_comp_ids[: len(model_prefix_ids)] == model_prefix_ids
    assert halo_prompt_ids + model_prefix_ids == vllm_prompt_ids
    assert halo_prompt_ids + halo_comp_ids == vllm_full_ids

    # 2. Exact special-token invariants: 1 BOS, 1 <|think|>, 1 <|channel>, 1 <channel|>, no extra <eos>.
    assert halo_prompt_ids[0] == tok.bos_token_id
    assert (halo_prompt_ids + halo_comp_ids).count(tok.bos_token_id) == 1
    assert halo_prompt_ids.count(tok.think_id) == 1
    assert halo_comp_ids.count(tok.channel_start_id) == 1
    assert halo_comp_ids.count(tok.channel_end_id) == 1
    assert tok.turn_end_id in halo_comp_ids[-2:]
    assert tok.eos_token_id not in halo_comp_ids  # _close_completions must NOT append duplicate <eos>

    # 3. OfflineGRPOTrainer completion mask: 0 on prompt_ids, 1 on thought + answer + <turn|>.
    completion_mask = [0] * len(halo_prompt_ids) + [1] * len(halo_comp_ids)
    full_ids = halo_prompt_ids + halo_comp_ids
    masked_prompt_region = full_ids[: len(halo_prompt_ids)]
    supervised_region = [
        tid for tid, m in zip(full_ids, completion_mask, strict=True) if m == 1
    ]
    assert tok.think_id in masked_prompt_region
    assert tok.channel_start_id not in masked_prompt_region
    assert supervised_region == halo_comp_ids
    decoded_supervised = tok.decode(supervised_region)
    assert "<|channel>thought\nLet's trace the carry flag" in decoded_supervised
    assert "<channel|>\n```c\n#include <stdint.h>" in decoded_supervised
    assert decoded_supervised.endswith("<turn|>\n")


def test_real_gemma4_e4b_tokenizer_parity_when_cached() -> None:
    """When transformers + local E4B tokenizer cache exist, assert real BPE 1-token parity."""
    transformers = pytest.importorskip("transformers")
    try:
        tok = transformers.AutoTokenizer.from_pretrained(
            "google/gemma-4-E4B-it", local_files_only=True
        )
    except Exception:
        pytest.skip("google/gemma-4-E4B-it tokenizer not cached locally")

    tok.chat_template = TEMPLATE_ON_PATH.read_text(encoding="utf-8")
    pc = _load_halo_prompt_completion_module()
    prompt_msgs, raw_reply = _sample_prompt_and_thought_reply()
    turn_end_ids = tok.encode("<turn|>", add_special_tokens=False)
    assert len(turn_end_ids) == 1
    eos_ids = frozenset({tok.eos_token_id, turn_end_ids[0]})

    vllm_prompt_text = tok.apply_chat_template(
        prompt_msgs, tokenize=False, add_generation_prompt=True
    )
    vllm_prompt_ids = tok(vllm_prompt_text, add_special_tokens=False)["input_ids"]
    vllm_gen_ids = tok(f"{raw_reply}<turn|>\n", add_special_tokens=False)["input_ids"]

    halo_prompt_text, (halo_comp_text,) = pc.render_prompt_completions(
        lambda conv: tok.apply_chat_template(conv, tokenize=False, add_generation_prompt=False),
        prompt_msgs,
        [("completions", [{"role": "assistant", "content": raw_reply}])],
    )
    halo_prompt_ids, (halo_comp_ids,) = pc.tokenize_prompt_completions(
        halo_prompt_text,
        [halo_comp_text],
        tok,
        max_prompt_length=14336,
        max_completion_length=10240,
        truncation_mode="keep_end",
        joint_boundary=False,
        eos_token_ids=eos_ids,
    )

    model_prefix_ids = tok("<|turn>model\n", add_special_tokens=False)["input_ids"]
    assert halo_prompt_ids + model_prefix_ids == vllm_prompt_ids
    assert halo_prompt_ids + halo_comp_ids == vllm_prompt_ids + vllm_gen_ids
    assert halo_prompt_ids[0] == tok.bos_token_id
    assert (halo_prompt_ids + halo_comp_ids).count(tok.bos_token_id) == 1
    assert tok.eos_token_id not in halo_comp_ids


def test_verifier_post_channel_extraction_and_unclosed_or_truncated_zero_reward() -> None:
    """Assert post-<channel|> extraction and reward == 0.0 for unclosed thought or truncation."""
    _, raw_reply = _sample_prompt_and_thought_reply()
    code, err = extract_c_code(raw_reply)
    assert err is None and code is not None
    assert "bad_draft" not in code
    assert "add_sat_u32" in code

    unclosed = (
        "<|channel>thought\nDraft:\n```c\nint f(void) { return 42; }\n```\nstill thinking..."
    )
    code_unclosed, err_unclosed = extract_c_code(unclosed)
    assert code_unclosed is None
    assert err_unclosed == "unclosed_thinking_block"

    fake_row = {
        "func_id": "tr_test_001",
        "symbol_name": "add_sat_u32",
        "opt_level": "O2",
        "category": "bitwise",
        "test_harness": "int main(void){return 0;}",
        "expected_tests": 4,
    }

    class _StubVerifier:
        def verify(self, text: str, task: VerificationTask) -> VerificationResult:
            parsed_code, parsed_err = extract_c_code(text)
            if parsed_code is None:
                return VerificationResult(
                    func_id=task.func_id,
                    status="format_error",
                    compiled=False,
                    reward=0.0,
                    breakdown=RewardBreakdown(0.0, 0.0, 0.0, 0.0, 0.0),
                    extracted_code=None,
                    total_cases=task.expected_tests,
                    error_detail=parsed_err or "format_error",
                )
            return VerificationResult(
                func_id=task.func_id,
                status="ok",
                compiled=True,
                warning_count=0,
                passed_cases=task.expected_tests,
                total_cases=task.expected_tests,
                reward=1.0,
                breakdown=RewardBreakdown(0.15, 0.05, 0.05, 0.75, 1.0),
                extracted_code=parsed_code,
            )

    verifier = _StubVerifier()

    # Clean Thinking-ON pass -> reward 1.0.
    ok_rec = _score_rollout_output(
        row=fake_row,
        role="student",
        model_name="google/gemma-4-E4B-it",
        sample_index=0,
        raw_response=raw_reply,
        prompt_tokens=100,
        completion_tokens=200,
        finish_reason="stop",
        elapsed_s=1.0,
        api_error="",
        verifier=verifier,  # type: ignore[arg-type]
    )
    assert ok_rec["reward"] == 1.0
    assert compute_strict_pass_gated_reward(ok_rec) == 1.0

    # Unclosed <channel|> -> compiled=False, reward=0.0.
    unclosed_rec = _score_rollout_output(
        row=fake_row,
        role="student",
        model_name="google/gemma-4-E4B-it",
        sample_index=1,
        raw_response=unclosed,
        prompt_tokens=100,
        completion_tokens=200,
        finish_reason="stop",
        elapsed_s=1.0,
        api_error="",
        verifier=verifier,  # type: ignore[arg-type]
    )
    assert unclosed_rec["compiled"] is False
    assert unclosed_rec["reward"] == 0.0
    assert compute_strict_pass_gated_reward(unclosed_rec) == 0.0

    # finish_reason == "length" even with closed <channel|> and valid C -> reward == 0.0.
    trunc_rec = _score_rollout_output(
        row=fake_row,
        role="student",
        model_name="google/gemma-4-E4B-it",
        sample_index=2,
        raw_response=raw_reply,
        prompt_tokens=100,
        completion_tokens=10240,
        finish_reason="length",
        elapsed_s=1.0,
        api_error="",
        verifier=verifier,  # type: ignore[arg-type]
    )
    assert trunc_rec["truncated"] is True
    assert trunc_rec["reward"] == 0.0
    assert compute_strict_pass_gated_reward(trunc_rec) == 0.0


def test_call_chat_completion_n_and_batched_student_rollouts(tmp_path: Path) -> None:
    """Verify n=K shared-prefill client call and batched collect_student_rollouts scoring."""
    payload_capture: list[dict[str, Any]] = []

    def _fake_urlopen(req: Any, timeout: float = 0.0) -> MagicMock:
        body = json.loads(req.data.decode("utf-8"))
        payload_capture.append(body)
        n = int(body.get("n", 1))
        resp_obj = {
            "choices": [
                {
                    "index": i,
                    "message": {
                        "content": (
                            f"<|channel>thought\nTrace {i}\n<channel|>\n"
                            f"```c\nint f(void) {{ return {i}; }}\n```"
                        )
                    },
                    "finish_reason": "stop" if i < n - 1 else "length",
                }
                for i in reversed(range(n))
            ],
            "usage": {"prompt_tokens": 321, "completion_tokens": 1200},
        }
        ctx = MagicMock()
        ctx.__enter__.return_value.read.return_value = json.dumps(resp_obj).encode("utf-8")
        return ctx

    cfg = OpenAIChatConfig(
        base_url="http://127.0.0.1:8000/v1",
        model="google/gemma-4-E4B-it",
        temperature=0.8,
        max_tokens=10240,
        extra_body={"top_p": 0.95, "skip_special_tokens": False},
    )
    with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
        outs = call_chat_completion_n([{"role": "user", "content": "hi"}], cfg, n=6)

    assert len(payload_capture) == 1
    assert payload_capture[0]["n"] == 6
    assert payload_capture[0]["skip_special_tokens"] is False
    assert len(outs) == 6
    assert outs[0].raw_response_text.startswith("<|channel>thought\nTrace 0\n<channel|>")
    assert outs[5].finish_reason == "length"
    assert all(o.prompt_tokens == 321 for o in outs)

    # Also exercise collect_student_rollouts(batch_n=True) end-to-end with stub verifier.
    spec = EndpointSpec(
        base_url="http://127.0.0.1:8000/v1",
        model="google/gemma-4-E4B-it",
        temperature=0.8,
        top_p=0.95,
        max_tokens=10240,
        skip_special_tokens=False,
    )
    task_row = {
        "func_id": "tr_batch_001",
        "symbol_name": "f",
        "opt_level": "O2",
        "category": "bitwise",
        "prompt": [{"role": "user", "content": "Decompile f"}],
        "test_harness": "int main(void){return 0;}",
        "expected_tests": 2,
    }

    class _PassVerifier:
        def verify(self, text: str, task: VerificationTask) -> VerificationResult:
            code, err = extract_c_code(text)
            ok = code is not None and err is None
            return VerificationResult(
                func_id=task.func_id,
                status="ok" if ok else "format_error",
                compiled=ok,
                warning_count=0,
                passed_cases=task.expected_tests if ok else 0,
                total_cases=task.expected_tests,
                reward=1.0 if ok else 0.0,
                breakdown=(
                    RewardBreakdown(0.15, 0.05, 0.05, 0.75, 1.0)
                    if ok
                    else RewardBreakdown(0.0, 0.0, 0.0, 0.0, 0.0)
                ),
                extracted_code=code,
            )

    payload_capture.clear()
    out_jsonl = tmp_path / "rollouts_thinking_on.jsonl"
    with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
        recs = collect_student_rollouts(
            [task_row],
            endpoint_spec=spec,
            output_path=out_jsonl,
            n_samples=6,
            concurrency=2,
            verifier=_PassVerifier(),  # type: ignore[arg-type]
            resume=False,
            batch_n=True,
            verify_workers=4,
        )

    assert len(payload_capture) == 1  # ONE shared-prefill API call for all K=6!
    assert len(recs) == 6
    assert [r["sample_index"] for r in recs] == [0, 1, 2, 3, 4, 5]
    assert sum(1 for r in recs if r["reward"] == 1.0) == 5
    assert recs[5]["truncated"] is True and recs[5]["reward"] == 0.0


def test_run_hf_job_thinking_on_batch_n_wiring() -> None:
    """Verify run_hf_job wires Thinking-ON template, startup probe, batch-n, and no raw tokens."""
    probe_cmd = build_vllm_thinking_probe_command(model_name="gemma-4-e4b-base")
    assert "<|channel>thought" in probe_cmd[2]
    assert "<channel|>" in probe_cmd[2]

    roll_cmd = build_student_rollouts_command(
        tasks_path="/tmp/tasks.jsonl",
        output_path="/outputs/rollouts/test/rollouts_student.jsonl",
        model_name="gemma-4-e4b-base",
        n_samples=6,
        temperature=0.8,
        max_tokens=10240,
        batch_n=True,
        skip_special_tokens=False,
    )
    assert "--student-batch-n" in roll_cmd
    assert "--no-student-skip-special-tokens" in roll_cmd

    hf_cmd = build_hf_job_command(
        mode="collect_student_rollouts",
        flavor="h200",
        model="google/gemma-4-E4B-it",
        served_model_name="gemma-4-e4b-base",
        hf_home="/tmp/hf",
        run_id="e4b-thinking-on-k6",
        n_samples=6,
        max_model_len=24576,
        max_tokens=10240,
        temperature=0.8,
        top_p=0.95,
        concurrency=32,
        batch_n=True,
        thinking_on=True,
        timeout="2h",
    )
    script = hf_cmd[-1]
    assert THINKING_ON_TEMPLATE in script
    assert "--enable-prefix-caching" in script
    assert "--student-batch-n" in script
    assert "--no-student-skip-special-tokens" in script
    assert "--student-enable-thinking" in script
    assert "Thinking-ON vLLM probe PASSED" in script
    assert "$GITHUB_TOKEN" not in script and "${GITHUB_TOKEN}" not in script
    assert "$HF_TOKEN" not in script and "${HF_TOKEN}" not in script


def test_build_halo_datasets_preserve_thinking_and_v4_config(tmp_path: Path) -> None:
    """Verify preserve_thinking keeps thought traces intact, zeroes unclosed/trunc, and renders cleanly."""
    v4_yaml = (
        PROJECT_ROOT / "configs" / "halo" / "offline_grpo_v4_thinking_on_gemma4_e4b_lora.yaml"
    )
    cfg = yaml.safe_load(v4_yaml.read_text(encoding="utf-8"))
    assert cfg["dataset"] == "johmaru/gemma-decompile-halo-v3-exp:offline_grpo_thinking_on_v4"
    assert cfg["chat_template"].endswith("gemma4-text-thinking-on.jinja")
    assert cfg["force_chat_template"] is True
    assert cfg["loss_type"] == "grpo"
    assert cfg["kl_beta"] == 0.05
    assert cfg["learning_rate"] == 1.0e-5
    assert cfg["initial_min_log_prob"] == -0.5
    assert cfg["min_log_prob"] == -1.8
    assert cfg["drop_degenerate_groups"] is False
    assert cfg["max_prompt_length"] == 14336
    assert cfg["max_completion_length"] == 10240
    assert cfg["report_to"] == "none"

    tasks_path = tmp_path / "tasks.jsonl"
    rollouts_path = tmp_path / "rollouts.jsonl"
    split_path = tmp_path / "split.json"
    out_dir = tmp_path / "out"

    tasks = [
        {
            "func_id": "tr_mix_1",
            "symbol_name": "f1",
            "opt_level": "O2",
            "category": "bitwise",
            "asm": "mov eax, edi\nret",
            "ghidra_pseudo_c": "int f1(int x) { return x; }",
            "test_harness": "int main(void){return 0;}",
            "expected_tests": 4,
            "teacher_model": "google/gemma-4-31b-it",
        },
        {
            "func_id": "tr_all_1",
            "symbol_name": "f2",
            "opt_level": "O1",
            "category": "bitwise",
            "asm": "mov eax, edi\nret",
            "ghidra_pseudo_c": "int f2(int x) { return x; }",
            "test_harness": "int main(void){return 0;}",
            "expected_tests": 4,
            "teacher_model": "google/gemma-4-31b-it",
        },
        {
            "func_id": "val_mix_1",
            "symbol_name": "f3",
            "opt_level": "O3",
            "category": "bitwise",
            "asm": "mov eax, edi\nret",
            "ghidra_pseudo_c": "int f3(int x) { return x; }",
            "test_harness": "int main(void){return 0;}",
            "expected_tests": 4,
            "teacher_model": "google/gemma-4-31b-it",
        },
    ]
    tasks_path.write_text("\n".join(json.dumps(t) for t in tasks) + "\n", encoding="utf-8")
    split_path.write_text(
        json.dumps({"train_func_ids": ["tr_mix_1", "tr_all_1"], "val_func_ids": ["val_mix_1"]}),
        encoding="utf-8",
    )

    def _mk(
        fid: str,
        opt: str,
        idx: int,
        raw: str,
        *,
        compiled: bool = True,
        status: str = "ok",
        passed: int = 4,
        warn: int = 0,
        fr: str = "stop",
        trunc: bool = False,
    ) -> dict[str, Any]:
        return {
            "func_id": fid,
            "opt_level": opt,
            "sample_index": idx,
            "model": "google/gemma-4-E4B-it",
            "raw_response": raw,
            "compiled": compiled,
            "status": status,
            "passed_cases": passed,
            "total_cases": 4,
            "warning_count": warn,
            "ghidra_artifacts": [],
            "safety_violations": [],
            "compliance_violations": [],
            "finish_reason": fr,
            "truncated": trunc,
            "reward": 1.0 if (compiled and status == "ok" and passed == 4 and not trunc) else 0.0,
        }

    ok_raw = "<|channel>thought\nTrace cleanly.\n<channel|>\n```c\nint f(int x) { return x; }\n```"
    unclosed_raw = "<|channel>thought\nStill reasoning without closing..."
    recs = [
        # tr_mix_1: 1 clean pass (1.00), 1 warn pass (0.95), 1 wrong compiled (0.15),
        # 1 unclosed thought (0.00), 1 length-truncated (0.00), 1 format_error (0.00)
        _mk("tr_mix_1", "O2", 0, ok_raw, passed=4, warn=0),
        _mk("tr_mix_1", "O2", 1, ok_raw, passed=4, warn=1),
        _mk("tr_mix_1", "O2", 2, ok_raw, passed=2, warn=0),
        _mk("tr_mix_1", "O2", 3, unclosed_raw, compiled=True, passed=4),
        _mk("tr_mix_1", "O2", 4, ok_raw, passed=4, fr="length", trunc=True),
        _mk("tr_mix_1", "O2", 5, ok_raw, compiled=False, status="format_error", passed=0),
        # tr_all_1: 6/6 clean pass -> K=1 median anchor
        *[_mk("tr_all_1", "O1", i, f"<|channel>thought\n{'x' * (10 * (i + 1))}\n<channel|>\n```c\nint f(int x){{return x;}}\n```") for i in range(6)],
        # val_mix_1: 2 pass + 4 compile_ok fail
        _mk("val_mix_1", "O3", 0, ok_raw, passed=4),
        _mk("val_mix_1", "O3", 1, ok_raw, passed=4),
        *[_mk("val_mix_1", "O3", i, ok_raw, passed=1) for i in range(2, 6)],
    ]
    rollouts_path.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")

    summary = build_halo_datasets(
        tasks_path=tasks_path,
        output_dir=out_dir,
        student_rollouts_path=rollouts_path,
        manifest_paths=(),
        split_manifest_path=split_path,
        group_size=6,
        anchor_teacher=False,
        preserve_raw_response=True,
        preserve_thinking=True,
        only_offline_grpo=True,
        reward_profile="strict_pass_gated",
        compile_ok_reward=0.15,
        include_all_pass_kl_anchor=True,
        kl_anchor_length_policy="median",
        offline_grpo_name="offline_grpo_thinking_on_v4",
        export_hf_datasets=False,
    )
    assert summary["offline_grpo"]["train_rows"] == 2
    assert summary["offline_grpo"]["val_rows"] == 1
    assert summary["offline_grpo"]["kl_anchor_groups"] == 1

    train_rows = [
        json.loads(line)
        for line in (out_dir / "offline_grpo_thinking_on_v4_train.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    mix_row = next(r for r in train_rows if r["func_id"] == "tr_mix_1")
    assert mix_row["rewards"] == [1.0, 0.95, 0.15, 0.0, 0.0, 0.0]

    # Render every completion through gemma4-text-thinking-on.jinja: zero duplicate thought tags + valid <turn|>.
    tok = _SyntheticGemma4Tokenizer(TEMPLATE_ON_PATH.read_text(encoding="utf-8"))
    for comp in mix_row["completions"]:
        text = comp[0]["content"]
        assert text.startswith("<|channel>thought\n")
        rendered = tok.apply_chat_template(
            [*mix_row["prompt"], *comp],
            tokenize=False,
            add_generation_prompt=False,
        )
        assert rendered.count("<|channel>thought") == 1
        assert rendered.endswith("<turn|>\n")

