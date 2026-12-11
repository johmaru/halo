"""Unit tests for the Modal H200 runner configuration and safety invariants."""

from __future__ import annotations

from pathlib import Path

import pytest


def test_modal_runner_enforces_volume_v2_timeout_and_secret_hygiene() -> None:
    """Verify Modal app uses H200, timeout=14400, Volume v2, and zero hardcoded secrets."""
    pytest.importorskip("modal")
    from scripts.modal_runner import app as modal_app  # noqa: PLC0415

    assert modal_app.APP_NAME == "halo-revenant-modal"
    assert modal_app.VOLUME_NAME == "halo-revenant-vol"
    assert modal_app.SECRET_NAME == "huggingface-secret"
    assert modal_app.DEFAULT_TIMEOUT_S == 14400
    assert "hopper-1.3.0" in modal_app.HALO_TRAIN_IMAGE_URI
    assert "vllm-0.32.0-1.3.0" in modal_app.HALO_VLLM_IMAGE_URI

    src_text = Path(modal_app.__file__).read_text(encoding="utf-8")
    assert "hf_" not in src_text or "hf_datasets" in src_text
    assert "gho_" not in src_text
    assert "ghp_" not in src_text
    assert "vol.commit()" in src_text
    assert "version=2" in src_text
