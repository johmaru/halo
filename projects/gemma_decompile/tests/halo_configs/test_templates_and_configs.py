"""CPU validation tests for Gemma 4 Thinking-OFF Jinja template and Halo YAML configs."""

from __future__ import annotations

import ast
import importlib.util
import itertools
import sys
import types
from pathlib import Path
from typing import Any

import jinja2
import pytest
import yaml
from scripts.train.merge_sft_lora import (
    build_merge_command,
    resolve_adapter_dir,
    verify_merged_checkpoint,
)
from scripts.train.modal_halo import (
    HALO_HOPPER_IMAGE,
    HALO_VLLM_IMAGE,
    HF_SECRET_NAME,
    HUB_UPLOAD_IGNORE_PATTERNS,
    REMOTE_HALO_COMPAT_DIR,
    REMOTE_PROJECT_DIR,
    SHARED_CONTAINER_ENV,
    VLLM_CONTAINER_ENV,
    VLLM_IMAGE_BASE_PYTHONPATH,
    VOLUME_MOUNT,
    build_merge_lora_command,
    build_offline_grpo_command,
    build_sft_command,
    build_student_rollout_command,
    build_vllm_serve_command,
    is_hub_repo_id,
    push_checkpoint_to_private_hub,
    resolve_latest_checkpoint_dir,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
HALO_ROOT = Path(__file__).resolve().parents[4]
CONFIGS_DIR = PROJECT_ROOT / "configs" / "halo"
TEMPLATE_PATH = CONFIGS_DIR / "templates" / "gemma4-text-thinking-toggle.jinja"

EXPECTED_CONFIG_FILES: tuple[str, ...] = (
    "sft_gemma4_e4b_lora.yaml",
    "sft_gemma4_e4b_full.yaml",
    "sft_gemma4_26b_a4b_ep.yaml",
    "rft_gemma4_26b_a4b_lora.yaml",
    "offline_grpo_gemma4_e4b_lora.yaml",
    "offline_grpo_v2_gemma4_e4b_lora.yaml",
    "offline_grpo_gemma4_26b_a4b_ep.yaml",
    "offline_grpo_v2_gemma4_26b_a4b_lora.yaml",
    "env_grpo_gemma4_e4b_lora.yaml",
)

DENSE_E4B_CONFIGS: tuple[str, ...] = (
    "sft_gemma4_e4b_lora.yaml",
    "sft_gemma4_e4b_full.yaml",
    "offline_grpo_gemma4_e4b_lora.yaml",
    "offline_grpo_v2_gemma4_e4b_lora.yaml",
    "env_grpo_gemma4_e4b_lora.yaml",
)

MOE_26B_CONFIGS: tuple[str, ...] = (
    "sft_gemma4_26b_a4b_ep.yaml",
    "rft_gemma4_26b_a4b_lora.yaml",
    "offline_grpo_gemma4_26b_a4b_ep.yaml",
    "offline_grpo_v2_gemma4_26b_a4b_lora.yaml",
)


def _render_gemma4_template(
    messages: list[dict[str, Any]],
    *,
    add_generation_prompt: bool = False,
    **template_kwargs: Any,
) -> str:
    def _raise_exc(msg: str) -> str:
        raise ValueError(msg)

    env = jinja2.Environment(autoescape=False, keep_trailing_newline=True)
    env.globals["raise_exception"] = _raise_exc
    tmpl = env.from_string(TEMPLATE_PATH.read_text(encoding="utf-8"))
    return tmpl.render(
        messages=messages,
        bos_token="<bos>",
        add_generation_prompt=add_generation_prompt,
        **template_kwargs,
    )


def _load_yaml(filename: str) -> tuple[str, dict[str, Any]]:
    path = CONFIGS_DIR / filename
    assert path.is_file(), f"Missing Halo YAML config: {path}"
    raw_text = path.read_text(encoding="utf-8")
    parsed = yaml.safe_load(raw_text)
    assert isinstance(parsed, dict)
    return raw_text, parsed


def test_gemma4_toggle_template_default_and_false_omit_thinking() -> None:
    msgs = [
        {"role": "system", "content": "Follow C11 rules."},
        {"role": "user", "content": "Decompile target foo."},
    ]
    rendered_default = _render_gemma4_template(msgs, add_generation_prompt=True)
    rendered_false = _render_gemma4_template(
        msgs, add_generation_prompt=True, enable_thinking=False
    )
    rendered_true = _render_gemma4_template(
        msgs, add_generation_prompt=True, enable_thinking=True
    )

    assert rendered_default == rendered_false
    assert "<|think|>" not in rendered_false
    assert "<|channel>thought" not in rendered_false
    assert rendered_false.startswith("<bos><|turn>system\nFollow C11 rules.<turn|>\n")
    assert rendered_false.endswith("<|turn>user\nDecompile target foo.<turn|>\n<|turn>model\n")

    # Satisfies Halo verify_template_closes_thinking contract.
    assert "<|think|>\n" in rendered_true
    assert rendered_false != rendered_true


def test_gemma4_toggle_template_assistant_marker_and_tool_response() -> None:
    sft_msgs = [
        {"role": "system", "content": "Sys"},
        {"role": "user", "content": "User"},
        {"role": "assistant", "content": "```c\nint f(void) { return 0; }\n```"},
    ]
    rendered = _render_gemma4_template(sft_msgs, add_generation_prompt=False, enable_thinking=False)
    marker = "<|turn>model\n"
    assert marker in rendered
    assert f"{marker}```c\nint f(void) {{ return 0; }}\n```<turn|>\n" in rendered
    assert "<|think|>" not in rendered

    tool_msgs = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c1", "function": {"name": "check", "arguments": {"x": 1}}}],
        },
        {"role": "tool", "tool_call_id": "c1", "name": "check", "content": "ok"},
    ]
    after_tool_off = _render_gemma4_template(
        tool_msgs, add_generation_prompt=True, enable_thinking=False
    )
    after_tool_on = _render_gemma4_template(
        tool_msgs, add_generation_prompt=True, enable_thinking=True
    )
    assert "<|channel>thought" not in after_tool_off
    assert after_tool_on.endswith("<|channel>thought\n")


@pytest.mark.parametrize("filename", EXPECTED_CONFIG_FILES)
def test_all_halo_configs_share_reproducibility_and_sdpa_invariants(filename: str) -> None:
    raw_text, cfg = _load_yaml(filename)
    assert cfg.get("attn_implementation") == "sdpa"
    assert cfg.get("report_to") == "none"
    assert "test_size" not in cfg, "Never set test_size; datasets are pre-split by func_id"
    assert cfg.get("padding_free") is not True
    assert cfg.get("text_only_model") is not True
    if filename.startswith("sft_"):
        assert cfg["dataset"] == "johmaru/gemma-decompile-halo:sft"
    elif filename == "rft_gemma4_26b_a4b_lora.yaml":
        assert cfg["dataset"] == "johmaru/gemma-decompile-halo:rft_26b"
    elif filename == "offline_grpo_v2_gemma4_26b_a4b_lora.yaml":
        assert cfg["dataset"] == "johmaru/gemma-decompile-halo:offline_grpo_26b_v2"
    elif filename.startswith("offline_grpo_v2_"):
        assert cfg["dataset"] == "johmaru/gemma-decompile-halo:offline_grpo_v2"
    elif filename.startswith("offline_grpo_"):
        assert cfg["dataset"] == "johmaru/gemma-decompile-halo:offline_grpo"
    elif filename.startswith("env_grpo_"):
        assert cfg["dataset"] == "johmaru/gemma-decompile-halo:env_grpo"
    assert not any(
        bad in raw_text for bad in ("C:\\", "C:/Users", "/Users/", "/home/")
    ), f"{filename} must not hardcode OS paths"


def test_sft_configs_token_limits_and_thinking_off_parity() -> None:
    sft_files = (
        "sft_gemma4_e4b_lora.yaml",
        "sft_gemma4_e4b_full.yaml",
        "sft_gemma4_26b_a4b_ep.yaml",
    )
    for filename in sft_files:
        _, cfg = _load_yaml(filename)
        assert cfg["max_length"] == 20480
        if filename == "sft_gemma4_26b_a4b_ep.yaml":
            assert cfg["packing"] is False
            assert "eval_packing" not in cfg
            assert cfg["gradient_accumulation_steps"] == 2
        else:
            assert cfg["packing"] is True
            assert cfg["eval_packing"] is False
            assert cfg["gradient_accumulation_steps"] == 4
        assert cfg["conversation_field"] == "messages"
        assert cfg["train_on_completions_only"] is True
        assert cfg["assistant_message_template"] == "<|turn>model\n"
        assert cfg["pad_token"] == "<pad>"
        assert "chat_template" not in cfg, "SFT must use Hub enable_thinking|default(false)"


def test_halo_configs_warmup_steps_merged_handoff_and_valid_parser_keys() -> None:
    halo_root = HALO_ROOT
    valid_keys: set[str] = {
        "eval_packing",
        "lora_dropout",
        "lora_r",
        "lora_alpha",
        "lora_target_modules",
    }
    assert (halo_root / "halo" / "configs").is_dir(), f"Missing Halo configs dir: {halo_root}"
    for py in (halo_root / "halo" / "configs").rglob("*.py"):
        tree = ast.parse(py.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                for item in node.body:
                    if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                        valid_keys.add(item.target.id)
    for ex in (halo_root / "examples").rglob("*.yaml"):
        parsed = yaml.safe_load(ex.read_text(encoding="utf-8"))
        if isinstance(parsed, dict):
            valid_keys.update(parsed.keys())

    for filename in EXPECTED_CONFIG_FILES:
        _, cfg = _load_yaml(filename)
        assert "warmup_ratio" not in cfg, f"{filename} uses removed TRL key warmup_ratio"
        assert isinstance(cfg.get("warmup_steps"), (int, float)) and cfg["warmup_steps"] > 0
        unknown = sorted(set(cfg.keys()) - valid_keys)
        assert not unknown, f"{filename} contains unknown Halo config keys: {unknown}"

    run_env_src = (PROJECT_ROOT / "scripts" / "train" / "run_env_grpo.py").read_text(encoding="utf-8")
    assert "halo.entrypoints.script" in run_env_src
    assert "halo.trainers.script" not in run_env_src

    _, off_e4b = _load_yaml("offline_grpo_gemma4_e4b_lora.yaml")
    env_raw, env_e4b = _load_yaml("env_grpo_gemma4_e4b_lora.yaml")
    assert off_e4b["model_name_or_path"] == "google/gemma-4-E4B-it"
    assert env_e4b["model_name_or_path"] == "checkpoints/sft-gemma4-e4b-merged"
    assert not str(off_e4b["model_name_or_path"]).endswith("-lora")
    assert "vllm serve checkpoints/sft-gemma4-e4b-merged" in env_raw

    _, off_26b = _load_yaml("offline_grpo_gemma4_26b_a4b_ep.yaml")
    assert off_26b["gradient_accumulation_steps"] == 2
    assert off_26b["num_train_epochs"] == 2.0
    assert off_26b["warmup_steps"] == 6


def test_merge_sft_lora_command_and_checkpoint_validation(tmp_path: Path) -> None:
    halo_dir = HALO_ROOT
    adapter_dir = tmp_path / "adapter"
    merged_dir = tmp_path / "merged"
    cmd, env = build_merge_command(
        adapter_dir=adapter_dir,
        output_dir=merged_dir,
        halo_dir=halo_dir,
        dtype="bfloat16",
        streaming=True,
    )
    assert "--adapter_dir" in cmd and str(adapter_dir) in cmd
    assert "--output_dir" in cmd and str(merged_dir) in cmd
    assert "--dtype" in cmd and "bfloat16" in cmd
    assert "--streaming" in cmd
    assert str(halo_dir.resolve()) in env["PYTHONPATH"]

    with pytest.raises(ValueError, match="--streaming cannot be combined"):
        build_merge_command(
            adapter_dir=adapter_dir,
            output_dir=merged_dir,
            halo_dir=halo_dir,
            streaming=True,
            device_map="auto",
        )
    with pytest.raises(ValueError, match="--streaming cannot be combined"):
        build_merge_command(
            adapter_dir=adapter_dir,
            output_dir=merged_dir,
            halo_dir=halo_dir,
            streaming=True,
            fp32_norms=True,
        )

    merged_dir.mkdir(parents=True)
    (merged_dir / "config.json").write_text("{}", encoding="utf-8")
    (merged_dir / "model.safetensors").write_text("stub", encoding="utf-8")
    (merged_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    verify_merged_checkpoint(merged_dir)

    (merged_dir / "adapter_model.safetensors").write_text("bad", encoding="utf-8")
    with pytest.raises(RuntimeError, match="unmerged PEFT adapter"):
        verify_merged_checkpoint(merged_dir)


def test_offline_grpo_configs_token_limits_and_stability_flags() -> None:
    for filename in (
        "offline_grpo_gemma4_e4b_lora.yaml",
        "offline_grpo_v2_gemma4_e4b_lora.yaml",
        "offline_grpo_gemma4_26b_a4b_ep.yaml",
        "offline_grpo_v2_gemma4_26b_a4b_lora.yaml",
    ):
        _, cfg = _load_yaml(filename)
        assert cfg["max_prompt_length"] == 14336
        assert cfg["use_chunked_grpo_logprobs"] is True
        if filename == "offline_grpo_v2_gemma4_26b_a4b_lora.yaml":
            assert cfg["drop_degenerate_groups"] is False
        else:
            assert cfg["drop_degenerate_groups"] is True
        assert cfg["loss_type"] == "dapo"
        assert cfg["remove_unused_columns"] is False
        if filename == "offline_grpo_v2_gemma4_26b_a4b_lora.yaml":
            assert cfg["model_name_or_path"] == "google/gemma-4-26B-A4B-it"
            assert (
                cfg["chat_template"]
                == "projects/gemma_decompile/configs/halo/templates/gemma4-26b-chat.jinja"
            )
            assert (HALO_ROOT / cfg["chat_template"]).is_file()
            assert cfg["force_chat_template"] is True
            assert cfg["attn_implementation"] == "sdpa"
            assert cfg["moe_balancing"] == "none"
            assert cfg["expert_parallel_size"] == 1
            assert cfg["dataset"] == "johmaru/gemma-decompile-halo:offline_grpo_26b_v2"
            assert cfg["use_peft"] is True
            assert cfg["lora_r"] == 64
            assert cfg["lora_alpha"] == 128
            assert cfg["lora_dropout"] == pytest.approx(0.0)
            assert cfg["lora_target_modules"] == ["q_proj", "k_proj", "v_proj", "o_proj"]
            assert cfg["max_completion_length"] == 8256
            assert cfg["advantage_method"] == "z_norm"
            assert cfg["best_completion_emphasis"] == pytest.approx(0.0)
            assert cfg["kl_beta"] == pytest.approx(0.08)
            assert cfg["initial_min_log_prob"] == pytest.approx(-0.5)
            assert cfg["min_log_prob"] == pytest.approx(-1.8)
            assert cfg["per_device_train_batch_size"] == 1
            assert cfg["per_device_eval_batch_size"] == 1
            assert cfg["gradient_accumulation_steps"] == 8
            assert cfg["num_train_epochs"] == pytest.approx(1.0)
            assert cfg["learning_rate"] == pytest.approx(1.0e-05)
            assert cfg["weight_decay"] == pytest.approx(0.01)
            assert cfg["lr_scheduler_type"] == "cosine"
            assert cfg["warmup_steps"] == 8
            assert cfg["gradient_checkpointing"] is True
            assert cfg["gradient_checkpointing_kwargs"] == {"use_reentrant": True}
            assert cfg["output_dir"] == "checkpoints/offline-grpo-v2-gemma4-26b-a4b-lora"
            assert cfg["save_steps"] == 120
            assert cfg["eval_strategy"] == "steps"
            assert cfg["eval_steps"] == 120
            assert cfg["save_total_limit"] == 5
            assert cfg["save_only_model"] is True
            assert cfg["logging_steps"] == 1
            assert cfg["logging_first_step"] is True
            assert cfg["report_to"] == "none"
            assert cfg["generate_eval_examples"] is False
            assert cfg["dataloader_num_workers"] == 2
            assert cfg["dataloader_drop_last"] is True
            assert "num_eval_examples" not in cfg
        else:
            assert "chat_template" not in cfg
            if filename == "offline_grpo_gemma4_e4b_lora.yaml":
                assert cfg["model_name_or_path"] == "google/gemma-4-E4B-it"
                assert cfg["max_completion_length"] == 8256
                assert cfg["kl_beta"] == pytest.approx(0.04)
                assert cfg["generate_eval_examples"] is False
                assert "num_eval_examples" not in cfg
            elif filename == "offline_grpo_v2_gemma4_e4b_lora.yaml":
                assert cfg["model_name_or_path"] == "google/gemma-4-E4B-it"
                assert cfg["dataset"] == "johmaru/gemma-decompile-halo:offline_grpo_v2"
                assert cfg["max_completion_length"] == 8256
                assert cfg["advantage_method"] == "z_norm"
                assert cfg["best_completion_emphasis"] == pytest.approx(0.0)
                assert cfg["kl_beta"] == pytest.approx(0.05)
                assert cfg["learning_rate"] == pytest.approx(1.5e-05)
                assert cfg["initial_min_log_prob"] == pytest.approx(-0.5)
                assert cfg["min_log_prob"] == pytest.approx(-1.8)
                assert cfg["num_train_epochs"] == pytest.approx(1.0)
                assert cfg["eval_steps"] == 100
                assert cfg["save_steps"] == 100
                assert cfg["output_dir"] == "checkpoints/offline-grpo-v2-gemma4-e4b-lora"
                assert cfg["generate_eval_examples"] is False
                assert "num_eval_examples" not in cfg
            else:
                assert cfg["max_completion_length"] == 6144


@pytest.mark.parametrize(
    "filename",
    (
        "offline_grpo_gemma4_e4b_lora.yaml",
        "offline_grpo_v2_gemma4_e4b_lora.yaml",
        "offline_grpo_v2_gemma4_26b_a4b_lora.yaml",
    ),
)
def test_offline_grpo_e4b_yaml_keys_validated_against_halo_offline_grpo_configs(
    filename: str,
) -> None:
    """Validate every key in Offline GRPO YAMLs against Halo's OfflineGRPO/Model/Parallelism dataclasses."""
    _, cfg = _load_yaml(filename)

    def _collect_dataclass_fields(rel_path: str) -> tuple[set[str], set[str], dict[str, set[str]]]:
        tree = ast.parse((HALO_ROOT / rel_path).read_text(encoding="utf-8"))
        init_fields: set[str] = set()
        non_init_fields: set[str] = set()
        literal_choices: dict[str, set[str]] = {}
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef):
                continue
            for item in node.body:
                if not (isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name)):
                    continue
                is_init_false = False
                if isinstance(item.value, ast.Call):
                    for kw in item.value.keywords:
                        if (
                            kw.arg == "init"
                            and isinstance(kw.value, ast.Constant)
                            and kw.value.value is False
                        ):
                            is_init_false = True
                if is_init_false:
                    non_init_fields.add(item.target.id)
                else:
                    init_fields.add(item.target.id)
                ann = item.annotation
                if (
                    isinstance(ann, ast.Subscript)
                    and isinstance(ann.value, ast.Name)
                    and ann.value.id == "Literal"
                    and isinstance(ann.slice, ast.Tuple)
                ):
                    literal_choices[item.target.id] = {
                        elt.value
                        for elt in ann.slice.elts
                        if isinstance(elt, ast.Constant) and isinstance(elt.value, str)
                    }
        return init_fields, non_init_fields, literal_choices

    offline_init, offline_non_init, offline_literals = _collect_dataclass_fields(
        "halo/configs/grpo_offline.py"
    )
    grpo_init, _, _ = _collect_dataclass_fields("halo/configs/grpo.py")
    script_init, _, _ = _collect_dataclass_fields("halo/configs/script_arguments.py")
    parallel_init, _, _ = _collect_dataclass_fields("halo/configs/parallelism_arguments.py")

    # Confirm key OfflineGRPOConfig / OfflineGRPOScriptArguments contracts directly from Halo source.
    assert "kl_beta" in offline_init
    assert "advantage_method" in offline_init
    assert "best_completion_emphasis" in offline_init
    assert "max_prompt_length" in offline_init
    assert "max_completion_length" in offline_init
    assert "drop_degenerate_groups" in offline_init
    assert "loss_type" in offline_init
    assert "max_length" in offline_non_init
    assert "max_length" not in cfg, "OfflineGRPOConfig.max_length is init=False and must not be in YAML"
    assert "generate_eval_examples" in script_init
    assert "num_eval_examples" in script_init
    assert "chat_template" in script_init
    assert "force_chat_template" in script_init
    assert "moe_balancing" in script_init
    assert "expert_parallel_size" in parallel_init
    if cfg.get("force_chat_template") is True:
        assert cfg.get("chat_template"), f"{filename}: force_chat_template requires chat_template"
        assert (HALO_ROOT / cfg["chat_template"]).is_file()
    if cfg.get("generate_eval_examples") is False:
        assert "num_eval_examples" not in cfg, "Halo rejects num_eval_examples when generate_eval_examples is false"
    for lit_key, valid_vals in offline_literals.items():
        if lit_key in cfg:
            assert cfg[lit_key] in valid_vals, f"{filename}: {lit_key}={cfg[lit_key]!r} not in {valid_vals}"

    # Standard TRL ModelConfig + Transformers TrainingArguments fields accepted by OfflineGRPO parser.
    inherited_fields: set[str] = {
        "model_name_or_path",
        "attn_implementation",
        "use_peft",
        "lora_r",
        "lora_alpha",
        "lora_dropout",
        "lora_target_modules",
        "per_device_train_batch_size",
        "per_device_eval_batch_size",
        "num_train_epochs",
        "gradient_accumulation_steps",
        "gradient_checkpointing",
        "gradient_checkpointing_kwargs",
        "learning_rate",
        "weight_decay",
        "lr_scheduler_type",
        "warmup_steps",
        "output_dir",
        "save_steps",
        "eval_strategy",
        "eval_steps",
        "save_total_limit",
        "save_only_model",
        "logging_steps",
        "logging_first_step",
        "report_to",
        "dataloader_num_workers",
        "remove_unused_columns",
        "dataloader_drop_last",
    }
    allowed_keys = offline_init | grpo_init | script_init | parallel_init | inherited_fields
    unknown = sorted(set(cfg.keys()) - allowed_keys)
    assert not unknown, f"{filename} has invalid OfflineGRPO keys: {unknown}"


def test_halo_compute_group_advantages_z_norm_sign_purity_all_70_k6_groups(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Halo's real compute_group_advantages with v2's z_norm is sign-pure on all 70 K=6 groups."""
    _, cfg = _load_yaml("offline_grpo_v2_gemma4_e4b_lora.yaml")
    method = cfg["advantage_method"]
    emphasis = cfg["best_completion_emphasis"]
    assert method == "z_norm"
    assert emphasis == pytest.approx(0.0)

    # Load halo/trainers/grpo/objective/advantages.py without requiring CUDA/torch/scipy on Windows CPU.
    stub_torch = types.ModuleType("torch")
    stub_torch.Tensor = object  # type: ignore[attr-defined]
    stub_accel = types.ModuleType("accelerate")
    stub_accel_utils = types.ModuleType("accelerate.utils")
    stub_accel_utils.gather = lambda x: x  # type: ignore[attr-defined]
    stub_scipy = types.ModuleType("scipy")
    stub_scipy.stats = types.SimpleNamespace()  # type: ignore[attr-defined]
    stub_halo_consensus = types.ModuleType("halo.runtime.consensus")
    stub_halo_consensus.rank_consensus = lambda ok: types.SimpleNamespace(all_ok=ok)  # type: ignore[attr-defined]
    for mod_name, mod_obj in (
        ("torch", stub_torch),
        ("accelerate", stub_accel),
        ("accelerate.utils", stub_accel_utils),
        ("scipy", stub_scipy),
        ("halo.runtime.consensus", stub_halo_consensus),
    ):
        if mod_name not in sys.modules:
            monkeypatch.setitem(sys.modules, mod_name, mod_obj)

    adv_path = HALO_ROOT / "halo" / "trainers" / "grpo" / "objective" / "advantages.py"
    spec = importlib.util.spec_from_file_location("_halo_advantages_v2_test", adv_path)
    assert spec is not None and spec.loader is not None
    adv_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adv_mod)

    assert method in adv_mod.GROUP_ADVANTAGE_METHODS

    all_k6_groups = [
        list(comb)
        for comb in itertools.combinations_with_replacement((1.00, 0.95, 0.05, 0.00), 6)
        if 1 <= sum(1 for r in comb if r >= 0.95) <= 5
    ]
    assert len(all_k6_groups) == 70

    # Ensure key boundary groups are explicitly included.
    for boundary in (
        [0.95, 0.05, 0.05, 0.05, 0.05, 0.05],
        [0.95, 0.05, 0.05, 0.00, 0.00, 0.00],
        [1.00, 0.05, 0.05, 0.05, 0.00, 0.00],
        [1.00, 1.00, 1.00, 1.00, 0.95, 0.05],
        [1.00, 0.95, 0.95, 0.95, 0.95, 0.05],
    ):
        assert sorted(boundary, reverse=True) in all_k6_groups

    for grp in all_k6_groups:
        advs = adv_mod.compute_group_advantages(grp, method=method, best_completion_emphasis=emphasis)
        assert len(advs) == 6
        assert sum(advs) == pytest.approx(0.0, abs=1e-9)
        for reward, adv in zip(grp, advs, strict=True):
            if reward >= 0.95:
                assert adv > 0.0, f"Non-positive advantage {adv} for passing reward {reward} in {grp}"
            else:
                assert adv < 0.0, f"Non-negative advantage {adv} for failing reward {reward} in {grp}"


@pytest.mark.parametrize("filename", DENSE_E4B_CONFIGS)
def test_dense_e4b_configs_omit_moe_only_keys(filename: str) -> None:
    _, cfg = _load_yaml(filename)
    assert cfg.get("expert_parallel_size", 1) == 1
    assert "fp32_experts" not in cfg
    assert "fp32_router" not in cfg
    assert "moe_balancing" not in cfg


@pytest.mark.parametrize("filename", MOE_26B_CONFIGS)
def test_moe_26b_configs_set_ep_and_moe_balancing_none(filename: str) -> None:
    _, cfg = _load_yaml(filename)
    expected_ep = (
        1
        if filename in {"offline_grpo_v2_gemma4_26b_a4b_lora.yaml", "rft_gemma4_26b_a4b_lora.yaml"}
        else 8
    )
    assert cfg["expert_parallel_size"] == expected_ep
    assert cfg["moe_balancing"] == "none"


@pytest.mark.parametrize("filename", EXPECTED_CONFIG_FILES)
def test_peft_vs_full_ft_constraints(filename: str) -> None:
    _, cfg = _load_yaml(filename)
    if cfg.get("use_peft") is True:
        assert "freeze_vision_tower" not in cfg, "Halo forbids freeze_vision_tower with PEFT"
        targets = cfg["lora_target_modules"]
        assert isinstance(targets, list)
        assert "lm_head" not in targets
        assert targets != ["all-linear"]


def test_env_grpo_config_thinking_off_and_rollout_budget_contract() -> None:
    _, cfg = _load_yaml("env_grpo_gemma4_e4b_lora.yaml")
    assert cfg["rollout_thinking"] is False
    assert cfg["max_prompt_length"] == 14336
    assert cfg["rollout_max_tokens"] == 6144
    assert cfg["rollout_max_episode_tokens"] == 6144
    assert "max_completion_length" not in cfg
    for forbidden in (
        "rollout_max_thinking_tokens",
        "rollout_max_answer_tokens",
        "rollout_reasoning_end_token",
        "reasoning_floor",
        "reasoning_price_cap",
        "carry_reasoning",
    ):
        assert forbidden not in cfg, (
            f"Forbidden key {forbidden} present under rollout_thinking: false"
        )
    assert cfg["force_chat_template"] is True
    assert (HALO_ROOT / cfg["chat_template"]).is_file()
    assert cfg["environment_type"] == "hybrid_decompile"
    assert cfg["use_chunked_grpo_logprobs"] is True
    assert cfg["drop_degenerate_groups"] is True
    assert cfg["scale_rewards"] == "batch"


def test_modal_halo_launcher_commands_and_constants() -> None:
    assert HALO_HOPPER_IMAGE == "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
    assert HALO_VLLM_IMAGE == "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
    assert VOLUME_MOUNT == "/mnt/halo"
    assert HF_SECRET_NAME == "huggingface-secret"

    smoke_cmd = build_sft_command(
        mode="lora",
        output_dir="/mnt/halo/checkpoints/smoke",
        max_steps=3,
        overwrite_output_dir=True,
    )
    assert smoke_cmd[:3] == ["torchrun", "--nproc_per_node=1", "scripts/training/sft.py"]
    assert "--max_steps=3" in smoke_cmd
    assert "--report_to=none" in smoke_cmd
    assert "--overwrite_output_dir=true" in smoke_cmd

    merge_cmd = build_merge_lora_command(adapter_dir="/mnt/halo/checkpoints/sft-lora")
    assert "--adapter-dir" in merge_cmd
    assert "--halo-dir" in merge_cmd and "/workspace" in merge_cmd
    assert "--streaming" in merge_cmd

    assert is_hub_repo_id("google/gemma-4-E4B-it") is True
    assert is_hub_repo_id("johmaru/gemma4-e4b-decompile-sft-merged") is True
    assert is_hub_repo_id("/mnt/halo/checkpoints/sft-gemma4-e4b-merged") is False

    vllm_cmd = build_vllm_serve_command(
        model_dir="google/gemma-4-E4B-it",
        served_model_name="gemma-4-e4b-base",
    )
    assert vllm_cmd[:2] == ["vllm", "serve"]
    assert "--chat-template" in vllm_cmd
    assert "--dtype" in vllm_cmd and vllm_cmd[vllm_cmd.index("--dtype") + 1] == "bfloat16"
    assert "--max-model-len" in vllm_cmd and vllm_cmd[vllm_cmd.index("--max-model-len") + 1] == "32768"
    assert "--enable-prefix-caching" in vllm_cmd

    rollout_cmd = build_student_rollout_command(
        tasks_path="/mnt/halo/data/tasks.jsonl",
        n_samples=6,
    )
    assert "--mode" in rollout_cmd and "student" in rollout_cmd
    assert "--student-n-samples" in rollout_cmd and "6" in rollout_cmd
    assert "--student-max-tokens" in rollout_cmd and rollout_cmd[rollout_cmd.index("--student-max-tokens") + 1] == "8192"
    assert "--concurrency" in rollout_cmd and rollout_cmd[rollout_cmd.index("--concurrency") + 1] == "64"
    assert "--student-top-p" in rollout_cmd and rollout_cmd[rollout_cmd.index("--student-top-p") + 1] == "0.95"
    assert "--student-top-k" in rollout_cmd and rollout_cmd[rollout_cmd.index("--student-top-k") + 1] == "64"
    assert "--run-timeout" in rollout_cmd and rollout_cmd[rollout_cmd.index("--run-timeout") + 1] == "2.0"

    offline_cmd = build_offline_grpo_command()
    assert offline_cmd[:3] == ["torchrun", "--nproc_per_node=1", "scripts/training/grpo/offline.py"]
    assert "--model_name_or_path=google/gemma-4-E4B-it" in offline_cmd
    assert "--report_to=none" in offline_cmd

    # Training container env prepends halo_compat for Halo 1.3.0 Gemma-4 runtime fixes
    # and keeps TMPDIR / HF_DATASETS_CACHE on local /tmp (POSIX AF_UNIX + Arrow mmap).
    assert SHARED_CONTAINER_ENV["PYTHONPATH"].startswith(f"{REMOTE_HALO_COMPAT_DIR}:")
    assert SHARED_CONTAINER_ENV["TMPDIR"] == "/tmp"
    assert SHARED_CONTAINER_ENV["HF_DATASETS_CACHE"] == "/tmp/hf_datasets"
    assert SHARED_CONTAINER_ENV["HALO_DATASET_NUM_PROC"] == "1"
    # vLLM container env must preserve Dockerfile.vllm's /opt/vllm_patches:/opt/nccl_compat.
    assert VLLM_CONTAINER_ENV["PYTHONPATH"].startswith(VLLM_IMAGE_BASE_PYTHONPATH)
    assert f"{REMOTE_PROJECT_DIR}/src" in VLLM_CONTAINER_ENV["PYTHONPATH"]

    modal_src = (PROJECT_ROOT / "scripts" / "train" / "modal_halo.py").read_text(encoding="utf-8")
    assert "MODAL_IMAGE_BUILDER_VERSION=2025.06" in modal_src
    assert "cwd=REMOTE_PROJECT_DIR" in modal_src
    assert "hub_model_id: str = \"\"" in modal_src
    assert 'dir="/tmp"' in modal_src
    assert 'dir=f"{VOLUME_MOUNT}/tmp"' not in modal_src
    assert "if not is_hub_repo_id(model_dir) and not Path(model_dir).is_dir():" in modal_src
    assert "Merging Stage-2 Offline GRPO LoRA adapters:" in modal_src


def test_resolve_latest_checkpoint_and_adapter_dir(tmp_path: Path) -> None:
    # Missing directory fails loudly.
    with pytest.raises(FileNotFoundError):
        resolve_latest_checkpoint_dir(tmp_path / "does_not_exist")
    with pytest.raises(FileNotFoundError):
        resolve_adapter_dir(tmp_path / "does_not_exist")

    # Empty out_dir without checkpoints fails loudly.
    empty_out = tmp_path / "empty_out"
    empty_out.mkdir()
    with pytest.raises(FileNotFoundError, match="checkpoint-<N>"):
        resolve_latest_checkpoint_dir(empty_out, require_adapter=True)
    with pytest.raises(FileNotFoundError, match="adapter_config.json"):
        resolve_adapter_dir(empty_out)

    # Numeric step resolution: checkpoint-100 > checkpoint-50 > checkpoint-9.
    lora_out = tmp_path / "sft_lora_out"
    for step in (9, 50, 100):
        ckpt = lora_out / f"checkpoint-{step}"
        ckpt.mkdir(parents=True)
        (ckpt / "adapter_config.json").write_text("{}", encoding="utf-8")
    # Incomplete checkpoint-200 lacking adapter_config.json is ignored.
    (lora_out / "checkpoint-200").mkdir(parents=True)

    assert resolve_latest_checkpoint_dir(lora_out, require_adapter=True) == (
        lora_out / "checkpoint-100"
    )
    assert resolve_adapter_dir(lora_out) == lora_out / "checkpoint-100"

    # Direct adapter directory returns itself.
    direct_adapter = lora_out / "checkpoint-50"
    assert resolve_latest_checkpoint_dir(direct_adapter, require_adapter=True) == direct_adapter
    assert resolve_adapter_dir(direct_adapter) == direct_adapter

    # Full-FT checkpoint resolution via config.json.
    full_out = tmp_path / "sft_full_out"
    for step in (25, 75):
        ckpt = full_out / f"checkpoint-{step}"
        ckpt.mkdir(parents=True)
        (ckpt / "config.json").write_text("{}", encoding="utf-8")
    assert resolve_latest_checkpoint_dir(full_out, require_adapter=False) == (
        full_out / "checkpoint-75"
    )
    with pytest.raises(FileNotFoundError, match="adapter_config.json"):
        resolve_latest_checkpoint_dir(full_out, require_adapter=True)


def test_push_checkpoint_to_private_hub_enforces_private_true(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ckpt_dir = tmp_path / "merged_ckpt"
    ckpt_dir.mkdir()
    (ckpt_dir / "config.json").write_text("{}", encoding="utf-8")

    with pytest.raises(ValueError, match="hub_model_id"):
        push_checkpoint_to_private_hub(local_dir=ckpt_dir, hub_model_id="   ")
    with pytest.raises(FileNotFoundError):
        push_checkpoint_to_private_hub(
            local_dir=tmp_path / "missing",
            hub_model_id="johmaru/gemma-4-e4b-sft",
        )

    calls: dict[str, Any] = {}

    class _FakeHfApi:
        def create_repo(self, **kwargs: Any) -> None:
            calls["create_repo"] = kwargs

        def upload_folder(self, **kwargs: Any) -> None:
            calls["upload_folder"] = kwargs

    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        types.SimpleNamespace(HfApi=_FakeHfApi),
    )
    repo_id = push_checkpoint_to_private_hub(
        local_dir=ckpt_dir,
        hub_model_id="johmaru/gemma-4-e4b-decompile-sft",
        commit_message="Upload Stage-1 SFT",
    )
    assert repo_id == "johmaru/gemma-4-e4b-decompile-sft"
    assert calls["create_repo"] == {
        "repo_id": "johmaru/gemma-4-e4b-decompile-sft",
        "repo_type": "model",
        "private": True,
        "exist_ok": True,
    }
    expected_ignore_patterns = [
        ".tmp*",
        "*/.tmp*",
        "*.tmp",
        ".fuse_hidden*",
        "*/.fuse_hidden*",
    ]
    assert list(HUB_UPLOAD_IGNORE_PATTERNS) == expected_ignore_patterns
    assert calls["upload_folder"] == {
        "folder_path": str(ckpt_dir),
        "repo_id": "johmaru/gemma-4-e4b-decompile-sft",
        "repo_type": "model",
        "commit_message": "Upload Stage-1 SFT",
        "ignore_patterns": expected_ignore_patterns,
    }
