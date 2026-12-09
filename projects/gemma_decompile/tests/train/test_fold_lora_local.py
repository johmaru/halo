"""CPU unit tests for ``fold_lora_local.py`` and ``merge_sft_lora.py --lora-alpha-scale``."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest
from scripts.train import fold_lora_local, merge_sft_lora


def _write_fake_adapter(
    adapter_dir: Path,
    *,
    lora_alpha: int | float = 128,
    rank: int = 4,
    tensors: dict[str, Any] | None = None,
    alpha_pattern: dict[str, int | float] | None = None,
) -> None:
    adapter_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "peft_type": "LORA",
        "base_model_name_or_path": "google/gemma-4-E4B-it",
        "r": rank,
        "lora_alpha": lora_alpha,
        "lora_dropout": 0.0,
        "use_rslora": False,
        "use_dora": False,
        "alpha_pattern": alpha_pattern or {},
        "target_modules": ["q_proj", "gate_proj"],
    }
    (adapter_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    if tensors is not None:
        from safetensors.torch import save_file  # noqa: PLC0415

        save_file(tensors, str(adapter_dir / "adapter_model.safetensors"))
    else:
        (adapter_dir / "adapter_model.safetensors").write_bytes(b"stub-safetensors")
    (adapter_dir / "tokenizer.json").write_text('{"tok": "adapter"}', encoding="utf-8")
    (adapter_dir / "scheduler.pt").write_bytes(b"skip-me")
    (adapter_dir / "trainer_state.json").write_text("{}", encoding="utf-8")
    (adapter_dir / ".tmp_junk").write_text("junk", encoding="utf-8")


def test_prepare_scaled_adapter_scales_alpha_preserves_peft_schema_and_skips_state(
    tmp_path: Path,
) -> None:
    src = tmp_path / "run_dir" / "checkpoint-200"
    _write_fake_adapter(
        src,
        lora_alpha=128,
        rank=64,
        alpha_pattern={"q_proj": 64},
    )

    for scale, expected_alpha, expected_pattern_alpha, expected_scaling in (
        (1.0, 128, 64, 2.0),
        (0.5, 64, 32, 1.0),
        (0.35, 44.8, 22.4, 0.7),
    ):
        dst = tmp_path / f"scaled_{scale}"
        meta = fold_lora_local.prepare_scaled_adapter(
            adapter_dir=tmp_path / "run_dir",
            output_dir=dst,
            alpha_scale=scale,
        )
        cfg = json.loads((dst / "adapter_config.json").read_text(encoding="utf-8"))
        assert cfg["r"] == 64
        assert cfg["lora_alpha"] == expected_alpha
        if isinstance(expected_alpha, int):
            assert type(cfg["lora_alpha"]) is int
        assert cfg["alpha_pattern"] == {"q_proj": expected_pattern_alpha}
        assert "original_lora_alpha" not in cfg

        saved_meta = json.loads((dst / "lora_scale_meta.json").read_text(encoding="utf-8"))
        assert saved_meta == meta
        assert saved_meta["original_lora_alpha"] == 128
        assert saved_meta["lora_alpha"] == expected_alpha
        assert saved_meta["effective_scaling"] == pytest.approx(expected_scaling)

        assert (dst / "adapter_model.safetensors").is_file()
        assert (dst / "tokenizer.json").is_file()
        assert not (dst / "scheduler.pt").exists()
        assert not (dst / "trainer_state.json").exists()
        assert not (dst / ".tmp_junk").exists()


@pytest.mark.parametrize("bad_scale", [0.0, -0.5, float("nan"), float("inf"), True])
def test_validate_alpha_scale_rejects_invalid_values(bad_scale: Any) -> None:
    with pytest.raises(ValueError, match="alpha_scale"):
        fold_lora_local.validate_alpha_scale(bad_scale)


@pytest.mark.parametrize("alpha_scale,expected_alpha", [(1.0, 128), (0.5, 64), (0.35, 44.8)])
def test_fold_to_merged_exact_bf16_math_and_file_preservation(
    tmp_path: Path,
    alpha_scale: float,
    expected_alpha: int | float,
) -> None:
    torch = pytest.importorskip("torch")
    st_torch = pytest.importorskip("safetensors.torch")
    load_file = st_torch.load_file
    save_file = st_torch.save_file

    torch.manual_seed(42)
    rank = 8
    base_dir = tmp_path / "base_model"
    base_dir.mkdir()

    k_q = "model.language_model.layers.0.self_attn.q_proj.weight"
    k_gate = "model.language_model.layers.0.mlp.gate_proj.weight"
    k_norm = "model.language_model.layers.0.input_layernorm.weight"

    w_q = torch.randn(12, 16, dtype=torch.bfloat16)
    w_gate = torch.randn(24, 16, dtype=torch.bfloat16)
    w_norm = torch.randn(16, dtype=torch.bfloat16)

    save_file({k_q: w_q, k_norm: w_norm}, str(base_dir / "model-00001-of-00002.safetensors"))
    save_file({k_gate: w_gate}, str(base_dir / "model-00002-of-00002.safetensors"))
    index = {
        "metadata": {"total_size": 0},
        "weight_map": {
            k_q: "model-00001-of-00002.safetensors",
            k_norm: "model-00001-of-00002.safetensors",
            k_gate: "model-00002-of-00002.safetensors",
        },
    }
    (base_dir / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")
    (base_dir / "config.json").write_text('{"model_type": "gemma4"}', encoding="utf-8")
    (base_dir / "generation_config.json").write_text('{"eos_token_id": 1}', encoding="utf-8")
    (base_dir / "chat_template.jinja").write_text("{{ bos_token }}", encoding="utf-8")
    (base_dir / "tokenizer.json").write_text('{"tok": "base"}', encoding="utf-8")
    (base_dir / "processor_config.json").write_text('{"proc": true}', encoding="utf-8")

    a_q = torch.randn(rank, 16, dtype=torch.bfloat16)
    b_q = torch.randn(12, rank, dtype=torch.bfloat16)
    a_gate = torch.randn(rank, 16, dtype=torch.bfloat16)
    b_gate = torch.randn(24, rank, dtype=torch.bfloat16)

    raw_adapter = tmp_path / "adapter_raw"
    _write_fake_adapter(
        raw_adapter,
        lora_alpha=128,
        rank=rank,
        tensors={
            f"base_model.model.{k_q.removesuffix('.weight')}.lora_A.weight": a_q,
            f"base_model.model.{k_q.removesuffix('.weight')}.lora_B.weight": b_q,
            f"base_model.model.{k_gate.removesuffix('.weight')}.lora_A.weight": a_gate,
            f"base_model.model.{k_gate.removesuffix('.weight')}.lora_B.weight": b_gate,
        },
    )

    staged = tmp_path / f"staged_{alpha_scale}"
    fold_lora_local.prepare_scaled_adapter(
        adapter_dir=raw_adapter,
        output_dir=staged,
        alpha_scale=alpha_scale,
    )

    merged_dir = tmp_path / f"merged_{alpha_scale}"
    summary = fold_lora_local.fold_to_merged(
        base_model_dir=base_dir,
        adapter_dir=staged,
        output_dir=merged_dir,
        device="cpu",
    )

    assert summary["shards"] == 2
    assert summary["total_tensors"] == 3
    assert summary["folded_tensors"] == 2
    assert summary["lora_alpha"] == expected_alpha

    # Verify exact mathematical W_new = (W_base.float() + (lora_alpha / r) * (B @ A)).to(bf16).
    scaling = float(expected_alpha) / float(rank)
    expected_q = (w_q.float() + scaling * (b_q.float() @ a_q.float())).to(torch.bfloat16)
    expected_gate = (w_gate.float() + scaling * (b_gate.float() @ a_gate.float())).to(torch.bfloat16)

    shard1 = load_file(str(merged_dir / "model-00001-of-00002.safetensors"))
    shard2 = load_file(str(merged_dir / "model-00002-of-00002.safetensors"))
    assert torch.equal(shard1[k_q], expected_q)
    assert torch.equal(shard1[k_norm], w_norm)
    assert torch.equal(shard2[k_gate], expected_gate)

    # Verify standalone HF checkpoint structure & auxiliary file preservation.
    merge_sft_lora.verify_merged_checkpoint(merged_dir)
    assert (merged_dir / "config.json").is_file()
    assert (merged_dir / "generation_config.json").is_file()
    assert (merged_dir / "chat_template.jinja").is_file()
    assert (merged_dir / "processor_config.json").is_file()
    assert (merged_dir / "model.safetensors.index.json").is_file()
    assert json.loads((merged_dir / "tokenizer.json").read_text(encoding="utf-8")) == {"tok": "adapter"}
    assert (merged_dir / "original_adapter_config" / "adapter_config.json").is_file()
    assert (merged_dir / "original_adapter_config" / "lora_scale_meta.json").is_file()
    assert not (merged_dir / "adapter_config.json").exists()
    assert not (merged_dir / "adapter_model.safetensors").exists()


def test_fold_to_merged_raises_on_unmatched_adapter_module(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    st_torch = pytest.importorskip("safetensors.torch")
    save_file = st_torch.save_file

    base_dir = tmp_path / "base"
    base_dir.mkdir()
    save_file({"model.other.weight": torch.zeros(4, 4, dtype=torch.bfloat16)}, str(base_dir / "model.safetensors"))
    (base_dir / "config.json").write_text("{}", encoding="utf-8")

    adapter_dir = tmp_path / "adapter"
    _write_fake_adapter(
        adapter_dir,
        lora_alpha=128,
        rank=4,
        tensors={
            "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight": (
                torch.randn(4, 8, dtype=torch.bfloat16)
            ),
            "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_B.weight": (
                torch.randn(6, 4, dtype=torch.bfloat16)
            ),
        },
    )

    with pytest.raises(ValueError, match="Adapter/base mismatch"):
        fold_lora_local.fold_to_merged(
            base_model_dir=base_dir,
            adapter_dir=adapter_dir,
            output_dir=tmp_path / "merged_out",
            device="cpu",
        )
    assert not (tmp_path / "merged_out").exists()


def test_merge_sft_lora_alpha_scale_stages_temp_copy_and_cleans_up(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter_dir = tmp_path / "ckpt-277"
    _write_fake_adapter(adapter_dir, lora_alpha=128, rank=64)
    out_dir = tmp_path / "merged"

    observed: dict[str, Any] = {}

    def _fake_run(cmd: list[str], *, env: dict[str, str], check: bool) -> subprocess.CompletedProcess[str]:
        assert check is True
        staged_adapter = Path(cmd[cmd.index("--adapter_dir") + 1])
        observed["staged_adapter"] = staged_adapter
        observed["staged_cfg"] = json.loads((staged_adapter / "adapter_config.json").read_text(encoding="utf-8"))
        observed["cmd"] = cmd
        # Simulate Halo producing a valid merged checkpoint.
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "config.json").write_text("{}", encoding="utf-8")
        (out_dir / "model.safetensors").write_text("stub", encoding="utf-8")
        (out_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
        return subprocess.CompletedProcess(args=cmd, returncode=0)

    monkeypatch.setattr(subprocess, "run", _fake_run)

    rc = merge_sft_lora.main(
        [
            "--adapter-dir",
            str(adapter_dir),
            "--output-dir",
            str(out_dir),
            "--streaming",
            "--lora-alpha-scale",
            "0.35",
        ]
    )
    assert rc == 0
    assert observed["staged_adapter"] != adapter_dir
    assert observed["staged_cfg"]["lora_alpha"] == 44.8
    assert observed["staged_cfg"]["r"] == 64
    # Temporary staged directory must be cleaned up, and original untouched.
    assert not observed["staged_adapter"].exists()
    orig_cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    assert orig_cfg["lora_alpha"] == 128
