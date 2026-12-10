"""Verify Halo's offline_loss.py on all-K=1 zero-advantage KL-anchor batches."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from typing import Any, Literal

import pytest

HALO_ROOT = Path(__file__).resolve().parents[4]
OFFLINE_LOSS_PATH = HALO_ROOT / "halo" / "trainers" / "grpo" / "objective" / "offline_loss.py"


def _load_halo_offline_loss_module() -> types.ModuleType:
    """Load Halo's real ``offline_loss.py`` with minimal non-CUDA stubs for CPU testing."""
    import torch  # noqa: PLC0415

    stubs: dict[str, types.ModuleType] = {}

    def _pkg(name: str) -> types.ModuleType:
        mod = types.ModuleType(name)
        mod.__path__ = []
        stubs[name] = mod
        return mod

    for pkg_name in (
        "halo",
        "halo.configs",
        "halo.distributed",
        "halo.distributed.context_parallel",
        "halo.trainers",
        "halo.trainers.grpo",
        "halo.trainers.grpo.objective",
    ):
        _pkg(pkg_name)

    grpo_offline_mod = types.ModuleType("halo.configs.grpo_offline")

    class _StubOfflineGRPOConfig:
        loss_type: Literal["grpo", "dapo", "dr_grpo"]
        policy_gradient_formulation: Literal["prob_weighted", "reinforce"]

    grpo_offline_mod.OfflineGRPOConfig = _StubOfflineGRPOConfig  # type: ignore[attr-defined]
    stubs["halo.configs.grpo_offline"] = grpo_offline_mod

    cp_cfg_mod = types.ModuleType("halo.distributed.context_parallel.config")

    class _StubCPConfig:
        cp_size: int = 1

    cp_cfg_mod.CPConfig = _StubCPConfig  # type: ignore[attr-defined]
    stubs["halo.distributed.context_parallel.config"] = cp_cfg_mod

    cp_chunks_mod = types.ModuleType("halo.distributed.context_parallel.sequence_chunks")

    def _cp_sum_rows(values: Any, cp_config: Any = None) -> Any:
        assert cp_config is None
        return values

    cp_chunks_mod.cp_sum_rows = _cp_sum_rows  # type: ignore[attr-defined]
    stubs["halo.distributed.context_parallel.sequence_chunks"] = cp_chunks_mod

    logratio_mod = types.ModuleType("halo.trainers.grpo.objective.logratio")

    def _clamp_ref_logps(ref_logps: Any, policy_logps: Any) -> tuple[Any, Any]:
        ceiling = policy_logps + 5.0
        return torch.minimum(ref_logps, ceiling), ref_logps > ceiling

    logratio_mod.clamp_ref_logps = _clamp_ref_logps  # type: ignore[attr-defined]
    stubs["halo.trainers.grpo.objective.logratio"] = logratio_mod

    saved = {name: sys.modules.get(name) for name in stubs}
    try:
        sys.modules.update(stubs)
        spec = importlib.util.spec_from_file_location("_halo_offline_loss_under_test", OFFLINE_LOSS_PATH)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        for name, orig in saved.items():
            if orig is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = orig


@pytest.mark.parametrize("loss_type", ["dapo", "grpo"])
def test_real_halo_offline_loss_all_k1_zero_advantage_train_and_eval(loss_type: str) -> None:
    """Execute Halo's real offline_loss.py on an all-K=1 advantage==0 batch (train & eval)."""
    torch = pytest.importorskip("torch")
    mod = _load_halo_offline_loss_module()

    beta = 0.06 if loss_type == "grpo" else 0.08
    token_logps = torch.tensor(
        [[-1.2, -0.5, -2.1, -0.8], [-0.4, -1.7, -0.9, -0.3]],
        dtype=torch.float32,
        requires_grad=True,
    )
    ref_logps = torch.tensor(
        [[-1.0, -0.5, -1.8, -0.6], [-0.6, -1.4, -0.9, -0.2]],
        dtype=torch.float32,
    )
    mask = torch.tensor([[1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 0.0, 0.0]], dtype=torch.float32)
    advantages = torch.zeros(2, dtype=torch.float32)
    group_sizes = torch.ones(2, dtype=torch.long)

    # 1. Train path: step-wide normalizer + clamp_negative_advantage_logps + offline_token_objective.
    clamped_logps = mod.clamp_negative_advantage_logps(token_logps, advantages, -1.8)
    clamped_ref_in = mod.clamp_negative_advantage_logps(ref_logps, advantages, -1.8)
    assert torch.equal(clamped_logps.detach(), token_logps.detach())

    per_token_loss, sample_values = mod.offline_token_objective(
        clamped_logps,
        token_logps,
        advantages,
        policy_gradient_formulation="prob_weighted",
        beta=beta,
        ref_logps=clamped_ref_in,
        ref_logps_unclamped=ref_logps,
    )
    assert torch.all(sample_values["pg_objective"] == 0.0)
    assert "kl" in sample_values

    step_normalizer = mod.offline_loss_normalizer(
        mask.sum(dim=1), group_sizes, loss_type=loss_type, max_completion_length=8256
    )
    expected_norm = 5.0 if loss_type == "dapo" else 2.0
    assert step_normalizer.item() == pytest.approx(expected_norm)
    train_loss = mod.offline_loss(
        per_token_loss,
        mask,
        group_sizes,
        loss_type=loss_type,
        max_completion_length=8256,
        normalizer=step_normalizer,
    )
    assert torch.isfinite(train_loss) and train_loss.item() > 0.0
    train_loss.backward()
    assert token_logps.grad is not None
    assert torch.all(torch.isfinite(token_logps.grad))
    assert torch.all(token_logps.grad[mask == 0] == 0.0)
    assert token_logps.grad[0, 0].item() < 0.0  # logp < ref -> gradient raises logp
    assert token_logps.grad[1, 0].item() > 0.0  # logp > ref -> gradient lowers logp
    assert token_logps.grad[0, 1].item() == pytest.approx(0.0, abs=1e-7)

    # 2. Eval path (normalizer=None): standalone batch normalization must match train_loss exactly.
    with torch.no_grad():
        eval_loss = mod.offline_loss(
            per_token_loss.detach(),
            mask,
            group_sizes,
            loss_type=loss_type,
            max_completion_length=8256,
            normalizer=None,
        )
    assert torch.isfinite(eval_loss)
    assert eval_loss.item() == pytest.approx(train_loss.item(), rel=1e-6)

    # 3. Degenerate zero-supervised-token edge case -> resolve_loss_divisor clamps 0 -> 1, no NaN.
    zero_mask = torch.zeros_like(mask)
    zero_loss = mod.offline_loss(
        per_token_loss.detach(),
        zero_mask,
        group_sizes,
        loss_type="dapo",
        max_completion_length=8256,
        normalizer=None,
    )
    assert torch.isfinite(zero_loss) and zero_loss.item() == 0.0
