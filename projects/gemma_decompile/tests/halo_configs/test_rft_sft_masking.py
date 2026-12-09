"""Verify Halo SFT completion masking + EOS loss on gemma4-26b-chat.jinja and RFT purification."""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path
from typing import Any

import jinja2
import pytest
from scripts.train_prep.build_rft_dataset import (
    build_rft_dataset,
    count_code_blocks,
    has_comment_repetition_loop,
    select_purified_rft_candidate,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
HALO_ROOT = Path(__file__).resolve().parents[4]
TEMPLATE_26B_PATH = PROJECT_ROOT / "configs" / "halo" / "templates" / "gemma4-26b-chat.jinja"
COMPLETION_SPANS_PATH = HALO_ROOT / "halo" / "data" / "completion_spans.py"


class _SyntheticGemma4Tokenizer:
    """Minimal deterministic tokenizer mirroring Gemma-4 special tokens for CPU span tests."""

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
        self._tok2id: dict[str, int] = {tok: idx for idx, tok in enumerate(self.SPECIALS)}
        self._id2tok: dict[int, str] = {idx: tok for tok, idx in self._tok2id.items()}
        self.pad_token_id = self._tok2id["<pad>"]
        self.eos_token_id = self._tok2id["<eos>"]
        self.turn_end_id = self._tok2id["<turn|>"]
        self.channel_end_id = self._tok2id["<channel|>"]
        self.all_special_ids = list(self._tok2id.values())
        self.added_tokens_decoder = {
            idx: types.SimpleNamespace(special=True) for idx in self.all_special_ids
        }
        env = jinja2.Environment(autoescape=False, keep_trailing_newline=True)
        env.globals["raise_exception"] = lambda msg: (_ for _ in ()).throw(ValueError(msg))
        self._tmpl = env.from_string(chat_template)

    def apply_chat_template(
        self,
        conversation: list[dict[str, Any]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
    ) -> str:
        assert not tokenize
        return self._tmpl.render(
            messages=conversation,
            bos_token="<bos>",
            add_generation_prompt=add_generation_prompt,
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
            while j < n and text[j] != "\n" and not any(text.startswith(sp, j) for sp in self.SPECIALS):
                if text[j] == " ":
                    j += 1
                    break
                j += 1
            tokens.append(text[i:j])
            i = j
        return tokens

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        assert not add_special_tokens
        ids: list[int] = []
        for tok in self._split_tokens(text):
            if tok not in self._tok2id:
                idx = len(self._tok2id)
                self._tok2id[tok] = idx
                self._id2tok[idx] = tok
            ids.append(self._tok2id[tok])
        return ids

    def __call__(self, text: str, *, add_special_tokens: bool = False) -> dict[str, list[int]]:
        return {"input_ids": self.encode(text, add_special_tokens=add_special_tokens)}

    def decode(self, ids: list[int]) -> str:
        return "".join(self._id2tok[i] for i in ids)

    def convert_ids_to_tokens(self, ids: list[int]) -> list[str]:
        return [self._id2tok[i] for i in ids]


def _load_halo_completion_spans_module() -> types.ModuleType:
    """Load Halo's real ``halo/data/completion_spans.py`` with minimal non-CUDA stubs."""
    stubs: dict[str, types.ModuleType] = {}
    for pkg_name in (
        "halo",
        "halo.data",
        "halo.kernels",
        "halo.runtime",
        "transformers",
    ):
        mod = types.ModuleType(pkg_name)
        mod.__path__ = []
        stubs[pkg_name] = mod

    stubs["transformers"].PreTrainedTokenizerBase = object  # type: ignore[attr-defined]
    logprobs_mod = types.ModuleType("halo.kernels.logprobs")
    logprobs_mod.LABEL_IGNORE_INDEX = -100  # type: ignore[attr-defined]
    stubs["halo.kernels.logprobs"] = logprobs_mod

    ranks_mod = types.ModuleType("halo.runtime.ranks")
    ranks_mod.is_global_main_process = lambda: True  # type: ignore[attr-defined]
    stubs["halo.runtime.ranks"] = ranks_mod

    chat_render_mod = types.ModuleType("halo.data.chat_render")
    chat_render_mod.render_reasoning_probe = lambda owner: None  # type: ignore[attr-defined]
    chat_render_mod.render_tool_round_probe = lambda *a, **kw: None  # type: ignore[attr-defined]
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

        cs_spec = importlib.util.spec_from_file_location(
            "_halo_completion_spans_under_test", COMPLETION_SPANS_PATH
        )
        assert cs_spec is not None and cs_spec.loader is not None
        cs_mod = importlib.util.module_from_spec(cs_spec)
        cs_spec.loader.exec_module(cs_mod)
        return cs_mod
    finally:
        for name, orig in saved.items():
            if orig is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = orig


def test_halo_sft_gemma4_26b_masks_prompt_and_supervises_code_and_turn_eos() -> None:
    """Verify real Halo completion_spans masks prompt & supervises assistant code + <turn|>."""
    torch = pytest.importorskip("torch")
    cs = _load_halo_completion_spans_module()

    tok = _SyntheticGemma4Tokenizer(TEMPLATE_26B_PATH.read_text(encoding="utf-8"))
    eos_ids = frozenset({tok.eos_token_id, tok.turn_end_id})
    marker = "<channel|>"
    marker_ids = tok.encode(marker, add_special_tokens=False)
    assert marker_ids == [tok.channel_end_id]

    # 1. Halo's startup probe rejects untrainable templates; must succeed cleanly on 26B template.
    cs.reject_untrainable_text_completions(
        tok, marker, eos_ids, cs.PADDED_SPAN_POLICY, "test_rft_sft_masking"
    )

    # 2. Full realistic decompile conversation + right-padding.
    assistant_code = "```c\n#include <stdint.h>\nuint32_t f(uint32_t x) { return x + 7U; }\n```"
    conv = [
        {"role": "system", "content": "You are an expert C reverse engineer."},
        {"role": "user", "content": "Reconstruct `f` inside ```c."},
        {"role": "assistant", "content": assistant_code},
    ]
    rendered = tok.apply_chat_template(conv, tokenize=False, add_generation_prompt=False)
    assert "<|turn>model\n<|channel>thought\n<channel|>```c\n" in rendered
    assert rendered.endswith("```<turn|>\n")

    real_ids = tok.encode(rendered, add_special_tokens=False)
    padded_ids = [*real_ids, tok.pad_token_id, tok.pad_token_id]
    attn_mask = [1] * len(real_ids) + [0, 0]

    batch = {
        "input_ids": torch.tensor([padded_ids], dtype=torch.long),
        "labels": torch.tensor([padded_ids], dtype=torch.long),
    }
    span_bounds = cs.resolve_span_bounds(tok, marker_ids, eos_ids)
    masked = cs.mask_batch_to_completion_spans(
        batch,
        marker_ids,
        eos_ids,
        train_on_last_assistant_only=False,
        response_prompt_template=marker,
        tokenizer=tok,
        span_policy=cs.PADDED_SPAN_POLICY,
        attention_mask=torch.tensor([attn_mask], dtype=torch.long),
        span_bounds=span_bounds,
    )
    labels = masked["labels"][0].tolist()
    toks = tok.convert_ids_to_tokens(padded_ids)

    ch_end_idx = toks.index("<channel|>")
    # Last <turn|> is the model turn's stop token.
    model_turn_end_idx = len(toks) - 1 - list(reversed(toks)).index("<turn|>")

    # Every token before <channel|> (<bos>, system, user, <|turn>model\n, <|channel>thought\n) is -100.
    assert all(lbl == -100 for lbl in labels[:ch_end_idx])
    # Assistant C code AND closing <turn|> stop token are 100% supervised (not -100).
    assert labels[ch_end_idx + 1 : model_turn_end_idx + 1] == padded_ids[ch_end_idx + 1 : model_turn_end_idx + 1]
    assert labels[model_turn_end_idx] == tok.turn_end_id
    # Trailing newline after <turn|> and all right-padding tokens are -100.
    assert all(lbl == -100 for lbl in labels[model_turn_end_idx + 1 :])


def test_rft_purification_filters_loops_multiblock_and_selects_median_with_stratified_replay(
    tmp_path: Path,
) -> None:
    assert has_comment_repetition_loop("// wait let me retry\n// wait let me retry\nint x;")
    assert has_comment_repetition_loop(
        "// repeated note\nint a;\n// repeated note\nint b;\n// repeated note\n"
    )
    assert not has_comment_repetition_loop("// step 1: load x\n// step 2: return x + 7\n")
    assert count_code_blocks("```c\nint a;\n```\nWait\n```c\nint b;\n```") == 2

    def _roll(
        fid: str,
        opt: str,
        idx: int,
        raw: str,
        *,
        passed: int = 4,
        total: int = 4,
        warnings: int = 0,
        finish_reason: str = "stop",
        reward: float = 1.0,
    ) -> dict[str, Any]:
        return {
            "func_id": fid,
            "opt_level": opt,
            "symbol_name": f"sym_{fid}",
            "category": "train_core_zero_warn",
            "model": "google/gemma-4-26B-A4B-it",
            "sample_index": idx,
            "status": "ok",
            "compiled": True,
            "passed_cases": passed,
            "total_cases": total,
            "warning_count": warnings,
            "ghidra_artifacts": [],
            "safety_violations": [],
            "compliance_violations": [],
            "finish_reason": finish_reason,
            "truncated": finish_reason == "length",
            "reward": reward,
            "raw_response": raw,
            "api_error": "",
        }

    # Unit check: prefers c_blocks==1 over c_blocks==2 and selects median length.
    c1_short = "```c\nint f(void){return 1;}\n```"
    c1_med = "```c\n// clean comment\nint f(void) { return 1; }\n```"
    c1_long = "```c\n// very long clean comment explaining every register\nint f(void) { return 1; }\n```"
    c1_loop = "```c\n// same comment line\n// same comment line\nint f(void){return 1;}\n```"
    c3_multi = "```c\na\n```\n```c\nb\n```\n```c\nc\n```"
    c2_clean = "```c\nint a;\n```\nRefined:\n```c\nint f(void){return 1;}\n```"

    picked = select_purified_rft_candidate(
        [
            _roll("f", "O1", 0, c1_loop),
            _roll("f", "O1", 1, c3_multi),
            _roll("f", "O1", 2, c1_short),
            _roll("f", "O1", 3, c1_med),
            _roll("f", "O1", 4, c1_long),
            _roll("f", "O1", 5, c2_clean),
        ]
    )
    assert picked is not None
    assert picked[1] == 1
    assert picked[0]["raw_response"] == c1_med

    # Fallback to c_blocks==2 only when zero c_blocks==1 exist and len <= 12000.
    picked_b2 = select_purified_rft_candidate(
        [
            _roll("f", "O1", 0, c3_multi),
            _roll("f", "O1", 1, c2_clean),
            _roll("f", "O1", 2, "```c\n" + "a" * 13000 + "\n```\n```c\nb\n```"),
        ],
        max_b2_chars=12000,
    )
    assert picked_b2 is not None and picked_b2[1] == 2 and picked_b2[0]["raw_response"] == c2_clean

    # End-to-end build with 1 mixed task + 12 all_pass tasks (4 each O1/O2/O3) -> 25% = 3 replay (1 per opt).
    tasks: list[dict[str, Any]] = []
    rollouts: list[dict[str, Any]] = []
    train_fids: list[str] = []
    val_fids = ["tr_val_0"]

    def _task(fid: str, opt: str) -> dict[str, Any]:
        return {
            "func_id": fid,
            "symbol_name": f"sym_{fid}",
            "opt_level": opt,
            "category": "train_core_zero_warn",
            "asm": "ret\n",
            "ghidra_pseudo_c": "int f(void){return 1;}",
            "reference_c": "int f(void){return 1;}",
            "test_harness": "int main(void){return 0;}",
            "expected_tests": 1,
        }

    # Mixed train task (3 pass, 3 fail including length truncation)
    train_fids.append("tr_mix_0")
    tasks.append(_task("tr_mix_0", "O2"))
    rollouts.extend(
        [
            _roll("tr_mix_0", "O2", 0, c1_short),
            _roll("tr_mix_0", "O2", 1, c1_med),
            _roll("tr_mix_0", "O2", 2, c1_long),
            _roll("tr_mix_0", "O2", 3, c1_short, finish_reason="length", reward=0.0),
            _roll("tr_mix_0", "O2", 4, c1_short, passed=1, reward=0.2),
            _roll("tr_mix_0", "O2", 5, c1_short, passed=0, reward=0.0),
        ]
    )

    # 12 all_pass train tasks (4 O1, 4 O2, 4 O3)
    for idx in range(12):
        opt = ("O1", "O2", "O3")[idx % 3]
        fid = f"tr_ap_{idx:02d}"
        train_fids.append(fid)
        tasks.append(_task(fid, opt))
        for k in range(6):
            rollouts.append(_roll(fid, opt, k, c1_med if k in (2, 3) else (c1_short if k < 2 else c1_long)))

    # Val mixed task
    tasks.append(_task("tr_val_0", "O3"))
    rollouts.extend(
        [
            _roll("tr_val_0", "O3", 0, c1_med),
            *(_roll("tr_val_0", "O3", k, c1_short, passed=0, reward=0.0) for k in range(1, 6)),
        ]
    )

    tasks_path = tmp_path / "tasks.jsonl"
    rollouts_path = tmp_path / "rollouts.jsonl"
    manifest_path = tmp_path / "split_manifest.json"
    tasks_path.write_text("\n".join(json.dumps(t) for t in tasks) + "\n", encoding="utf-8")
    rollouts_path.write_text("\n".join(json.dumps(r) for r in rollouts) + "\n", encoding="utf-8")
    manifest_path.write_text(
        json.dumps({"train_func_ids": train_fids, "val_func_ids": val_fids}), encoding="utf-8"
    )

    out_dir = tmp_path / "rft_out"
    summary = build_rft_dataset(
        tasks_path=tasks_path,
        student_rollouts_path=rollouts_path,
        split_manifest_path=manifest_path,
        output_dir=out_dir,
        name="rft_26b",
        all_pass_replay_ratio=0.25,
        export_hf_datasets=False,
    )
    assert summary["mixed_train_rows"] == 1
    assert summary["all_pass_replay_train_rows"] == 3
    assert summary["all_pass_replay_train_by_opt"] == {"O1": 1, "O2": 1, "O3": 1}
    assert summary["train_rows"] == 4
    assert summary["val_rows"] == 1
    assert summary["trunc_prone_tasks_recovered"] == 1
