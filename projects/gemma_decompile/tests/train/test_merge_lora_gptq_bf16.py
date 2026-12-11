"""Unit tests for activation-aware GPTQ/Cholesky error-diffusion BF16 LoRA merger."""

from __future__ import annotations

import pytest
from scripts.train.merge_lora_gptq_bf16 import gptq_round_weight_bf16


def test_gptq_round_weight_bf16_reduces_output_distortion_on_sub_ulp_lora_updates() -> None:
    """Verify GPTQ error diffusion cuts activation-weighted error dramatically vs simple BF16."""
    torch = pytest.importorskip("torch")
    g = torch.Generator().manual_seed(42)

    d_out, d_in, rank, n_tok = 64, 256, 8, 512
    # Correlated activations (low-rank + isotropic floor, mimicking transformer hidden states).
    z = torch.randn((n_tok, 32), generator=g)
    proj = torch.randn((32, d_in), generator=g) / (32**0.5)
    x = z @ proj + 0.15 * torch.randn((n_tok, d_in), generator=g)
    h = (x.T @ x) / n_tok

    # Realistic BF16 base weights + small sub-ULP LoRA delta (rms ~ 5e-4 vs BF16 ULP ~ 1e-3).
    w_base = (torch.randn((d_out, d_in), generator=g) * 0.15).to(torch.bfloat16)
    lora_a = torch.randn((rank, d_in), generator=g) * 0.01
    lora_b = torch.randn((d_out, rank), generator=g) * 0.01
    w_star = w_base.float() + 2.0 * (lora_b @ lora_a)

    w_simple = w_star.to(torch.bfloat16)
    w_gptq, stats = gptq_round_weight_bf16(w_star, h, blocksize=64, damp_percent=0.01)

    assert w_gptq.dtype == torch.bfloat16
    assert w_gptq.shape == w_base.shape
    assert stats["fallback_to_simple"] == 0.0
    # True activation-space output error ||(W - W*) X^T||_F^2 must drop significantly!
    y_star = x @ w_star.T
    err_simple = float((x @ w_simple.float().T - y_star).pow(2).sum().item())
    err_gptq = float((x @ w_gptq.float().T - y_star).pow(2).sum().item())
    assert err_gptq < 0.65 * err_simple, (
        f"Expected GPTQ BF16 to cut output error substantially: gptq={err_gptq:.6f} vs simple={err_simple:.6f}"
    )
    assert stats["proxy_loss_ratio"] < 0.65


def test_gptq_round_weight_bf16_handles_dead_channels_safely() -> None:
    """Dead (zero-variance) input channels must never trigger Cholesky NaN or crash."""
    torch = pytest.importorskip("torch")
    g = torch.Generator().manual_seed(7)
    d_out, d_in = 16, 32
    x = torch.randn((64, d_in), generator=g)
    x[:, :4] = 0.0  # 4 dead channels
    h = (x.T @ x) / 64.0
    w_star = torch.randn((d_out, d_in), generator=g) * 0.1

    w_gptq, stats = gptq_round_weight_bf16(w_star, h, blocksize=16, damp_percent=0.01)
    assert w_gptq.dtype == torch.bfloat16
    assert torch.isfinite(w_gptq.float()).all()
    assert stats["gptq_proxy_loss"] <= stats["simple_proxy_loss"] + 1e-6
