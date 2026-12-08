"""CPU unit tests for the Halo 1.3.0 Gemma-4 runtime compatibility ``sitecustomize.py``."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
COMPAT_DIR = PROJECT_ROOT / "scripts" / "train" / "halo_compat"
SITECUSTOMIZE_PATH = COMPAT_DIR / "sitecustomize.py"


def _load_compat_module(name: str = "_test_halo_compat_sitecustomize") -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, SITECUSTOMIZE_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    old_meta_path = list(sys.meta_path)
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.meta_path[:] = old_meta_path
    return mod


def _make_fake_selection(
    *,
    class_map: dict[int, type],
    with_upstream_fix: bool = False,
) -> types.SimpleNamespace:
    def _is_flash(attn_impl: str | None) -> bool:
        return attn_impl in ("flash_attention_2", "flash_attention_3", "flash_attention_4")

    def _mapped_model_class(sub_cfg: Any, _auto_cls: Any) -> type | None:
        return class_map.get(id(sub_cfg))

    def _text_config(cfg: Any) -> Any:
        return getattr(cfg, "text_config", cfg)

    ns = types.SimpleNamespace(
        AutoModel=object,
        is_flash_attn_implementation=_is_flash,
        mapped_model_class=_mapped_model_class,
        text_config=_text_config,
    )
    if with_upstream_fix:
        ns.resolve_build_attn_implementation = lambda _cfg, attn: attn
    return ns


def _make_gemma4_e4b_config() -> tuple[Any, types.SimpleNamespace]:
    class _FakeTextModel:
        _supports_sdpa = True
        _supports_flash_attn = True
        _supports_flex_attn = True

    class _FakeVisionModel:
        _supports_sdpa = True
        _supports_flash_attn = True
        _supports_flex_attn = True

    class _FakeAudioModel:
        _supports_sdpa = False
        _supports_flash_attn = False
        _supports_flex_attn = False

    text_cfg = types.SimpleNamespace(name="text")
    vision_cfg = types.SimpleNamespace(name="vision")
    audio_cfg = types.SimpleNamespace(name="audio")
    model_cfg = types.SimpleNamespace(
        sub_configs={
            "text_config": object,
            "vision_config": object,
            "audio_config": object,
        },
        text_config=text_cfg,
        vision_config=vision_cfg,
        audio_config=audio_cfg,
    )
    sel = _make_fake_selection(
        class_map={
            id(text_cfg): _FakeTextModel,
            id(vision_cfg): _FakeVisionModel,
            id(audio_cfg): _FakeAudioModel,
        }
    )
    return model_cfg, sel


def test_sitecustomize_import_is_pure_stdlib_with_zero_heavy_imports(tmp_path: Path) -> None:
    env = {**os.environ, "PYTHONPATH": str(COMPAT_DIR)}
    code = (
        "import sys; "
        "assert 'sitecustomize' in sys.modules; "
        "assert 'torch' not in sys.modules; "
        "assert 'transformers' not in sys.modules; "
        "assert 'halo' not in sys.modules; "
        "assert any(type(f).__name__ == '_HaloCompatFinder' for f in sys.meta_path)"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_sitecustomize_can_be_disabled_via_env(tmp_path: Path) -> None:
    env = {**os.environ, "PYTHONPATH": str(COMPAT_DIR), "HALO_GEMMA4_COMPAT": "0"}
    code = (
        "import sys; "
        "assert 'sitecustomize' in sys.modules; "
        "assert not any(type(f).__name__ == '_HaloCompatFinder' for f in sys.meta_path)"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_resolve_build_attn_implementation_narrows_audio_tower_and_preserves_other_cases() -> None:
    compat = _load_compat_module()
    cfg, sel = _make_gemma4_e4b_config()

    for label in ("sdpa", "sdpa_flex_sliding", "flash_attention_2", "flex_attention"):
        resolved = compat.resolve_build_attn_implementation(cfg, label, selection_module=sel)
        assert resolved == {
            "": label,
            "text_config": label,
            "vision_config": label,
            "audio_config": None,
        }

    # Eager, None, dict, and missing config stay untouched.
    assert compat.resolve_build_attn_implementation(cfg, "eager", selection_module=sel) == "eager"
    assert compat.resolve_build_attn_implementation(cfg, None, selection_module=sel) is None
    existing_dict = {"": "sdpa", "audio_config": None}
    assert compat.resolve_build_attn_implementation(cfg, existing_dict, selection_module=sel) is existing_dict
    assert compat.resolve_build_attn_implementation(None, "sdpa", selection_module=sel) == "sdpa"

    # If all towers support SDPA, return the scalar string unchanged.
    cfg_no_audio = types.SimpleNamespace(
        sub_configs={"text_config": object, "vision_config": object},
        text_config=cfg.text_config,
        vision_config=cfg.vision_config,
    )
    assert (
        compat.resolve_build_attn_implementation(cfg_no_audio, "sdpa_flex_sliding", selection_module=sel)
        == "sdpa_flex_sliding"
    )

    # If the text decoder itself refuses SDPA, keep the scalar so build still fails loudly.
    class _RefusingText:
        _supports_sdpa = False

    bad_text = types.SimpleNamespace(name="bad_text")
    bad_cfg = types.SimpleNamespace(sub_configs={"text_config": object}, text_config=bad_text)
    bad_sel = _make_fake_selection(class_map={id(bad_text): _RefusingText})
    assert compat.resolve_build_attn_implementation(bad_cfg, "sdpa", selection_module=bad_sel) == "sdpa"


def test_pr415_patchers_wrap_idempotently_and_skip_when_upstream_present(
    capsys: pytest.CaptureFixture[str],
) -> None:
    compat = _load_compat_module()
    cfg, sel = _make_gemma4_e4b_config()

    recorded: list[Any] = []

    def _fake_from_pretrained_verified(
        _model_class: Any,
        _model_name_or_path: str | None,
        *,
        excuse_task_head: bool = True,
        source: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        recorded.append(("verified", kwargs.get("attn_implementation"), excuse_task_head, source))
        return kwargs

    def _fake_from_cfg(_model_class: Any, _config: Any, _dtype: Any, _trust: bool, **kwargs: Any) -> dict[str, Any]:
        recorded.append(("from_cfg", kwargs.get("attn_implementation")))
        return kwargs

    def _fake_on_meta(
        _name: str,
        _model_class: Any,
        _config: Any,
        _dtype: Any = None,
        *,
        trust_remote_code: bool,
        config_only: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        recorded.append(("on_meta", kwargs.get("attn_implementation"), trust_remote_code, config_only))
        return kwargs

    cov_mod = types.SimpleNamespace(from_pretrained_verified=_fake_from_pretrained_verified)
    meta_mod = types.SimpleNamespace(
        _instantiate_from_config_on_meta=_fake_from_cfg,
        instantiate_on_meta=_fake_on_meta,
    )

    assert compat._patch_checkpoint_coverage(cov_mod, selection_module=sel) is True
    assert compat._patch_checkpoint_coverage(cov_mod, selection_module=sel) is False
    assert compat._patch_meta_shell(meta_mod, selection_module=sel) is True
    assert compat._patch_meta_shell(meta_mod, selection_module=sel) is False

    err = capsys.readouterr().err
    assert "[halo-compat] patched halo.model_loading.checkpoint_coverage.from_pretrained_verified" in err
    assert "[halo-compat] patched halo.model_loading.lazy_safetensors.meta_shell" in err

    cov_mod.from_pretrained_verified(object, "google/gemma-4-E4B-it", config=cfg, attn_implementation="sdpa_flex_sliding")
    meta_mod._instantiate_from_config_on_meta(object, cfg, "bf16", False, attn_implementation="sdpa")
    meta_mod.instantiate_on_meta("google/gemma-4-E4B-it", object, cfg, trust_remote_code=False, attn_implementation="sdpa")

    assert recorded[0][1] == {
        "": "sdpa_flex_sliding",
        "text_config": "sdpa_flex_sliding",
        "vision_config": "sdpa_flex_sliding",
        "audio_config": None,
    }
    assert recorded[1][1] == {"": "sdpa", "text_config": "sdpa", "vision_config": "sdpa", "audio_config": None}
    assert recorded[2][1] == {"": "sdpa", "text_config": "sdpa", "vision_config": "sdpa", "audio_config": None}

    # Forward-compatibility: no-op when upstream Halo already ships resolve_build_attn_implementation.
    upstream_sel = _make_fake_selection(class_map={}, with_upstream_fix=True)
    fresh_cov = types.SimpleNamespace(from_pretrained_verified=_fake_from_pretrained_verified)
    fresh_meta = types.SimpleNamespace(
        _instantiate_from_config_on_meta=_fake_from_cfg,
        instantiate_on_meta=_fake_on_meta,
    )
    assert compat._patch_checkpoint_coverage(fresh_cov, selection_module=upstream_sel) is False
    assert compat._patch_meta_shell(fresh_meta, selection_module=upstream_sel) is False
    assert fresh_cov.from_pretrained_verified is _fake_from_pretrained_verified


def test_pr416_sdpa_flex_sliding_tile_resolution_by_gpu_capability(
    capsys: pytest.CaptureFixture[str],
) -> None:
    compat = _load_compat_module()

    state = {"cc": (9, 0), "shmem": 228 * 1024, "cuda": True}

    fake_torch = types.SimpleNamespace(
        bfloat16="bf16",
        float16="fp16",
        float32="fp32",
        cuda=types.SimpleNamespace(
            is_available=lambda: state["cuda"],
            get_device_capability=lambda: state["cc"],
            get_device_properties=lambda: types.SimpleNamespace(shared_memory_per_block_optin=state["shmem"]),
        ),
    )
    sm100_opts = {"BLOCK_M": 128, "BLOCK_N": 64}
    flex_mod = types.SimpleNamespace(
        torch=fake_torch,
        SDPA_FLEX_SLIDING="sdpa_flex_sliding",
        _TUNED_HEAD_DIM=256,
        _SM100_SLIDING_KERNEL_OPTIONS=sm100_opts,
        _block_sparse_attention=lambda *_args, **_kwargs: None,
    )

    assert compat._patch_sdpa_flex_sliding(flex_mod) is True
    assert compat._patch_sdpa_flex_sliding(flex_mod) is False
    assert "[halo-compat] patched halo.models.attention.sdpa_flex_sliding._block_sparse_attention" in capsys.readouterr().err

    q_bf16_256 = types.SimpleNamespace(dtype="bf16", shape=(1, 8, 512, 256))
    q_bf16_512 = types.SimpleNamespace(dtype="bf16", shape=(1, 8, 512, 512))
    q_fp32_256 = types.SimpleNamespace(dtype="fp32", shape=(1, 8, 512, 256))

    # H200 / SM90 (228 KiB > 99 KiB) -> FlexAttention defaults (None).
    assert flex_mod._resolve_sliding_kernel_options(q_bf16_256) is None

    # B200 / B300 (SM100) -> SM100 tuned tiles.
    state["cc"] = (10, 0)
    assert flex_mod._resolve_sliding_kernel_options(q_bf16_256) == sm100_opts

    # RTX PRO 6000 (SM120, 99 KiB) -> compact tiles.
    state["cc"] = (12, 0)
    state["shmem"] = 99 * 1024
    assert flex_mod._resolve_sliding_kernel_options(q_bf16_256) == compat._COMPACT_SLIDING_KERNEL_OPTIONS

    # Low shared memory GPU (< 99 KiB) -> explicit actionable RuntimeError.
    state["shmem"] = 48 * 1024
    with pytest.raises(RuntimeError, match="HALO_FLEX_SLIDING=0"):
        flex_mod._resolve_sliding_kernel_options(q_bf16_256)

    # Non-256 head_dim and fp32 always return None.
    assert flex_mod._resolve_sliding_kernel_options(q_bf16_512) is None
    assert flex_mod._resolve_sliding_kernel_options(q_fp32_256) is None

    # Forward-compatibility: no-op when upstream Halo already defines _resolve_sliding_kernel_options.
    upstream_flex = types.SimpleNamespace(
        _resolve_sliding_kernel_options=lambda _q: None,
        _block_sparse_attention=lambda *_a, **_k: None,
    )
    assert compat._patch_sdpa_flex_sliding(upstream_flex) is False


def test_meta_path_hook_intercepts_from_import_end_to_end(tmp_path: Path) -> None:
    """Verify ``sitecustomize`` patches ``from halo... import ...`` automatically at import time."""
    for rel in (
        "halo/__init__.py",
        "halo/models/__init__.py",
        "halo/models/attention/__init__.py",
        "halo/model_loading/__init__.py",
    ):
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("", encoding="utf-8")

    (tmp_path / "halo" / "models" / "attention" / "selection.py").write_text(
        "class AutoModel:\n"
        "    pass\n"
        "class _Text:\n"
        "    _supports_sdpa = True\n"
        "class _Audio:\n"
        "    _supports_sdpa = False\n"
        "def is_flash_attn_implementation(a):\n"
        "    return False\n"
        "def mapped_model_class(sub, _auto):\n"
        "    return _Audio if sub.kind == 'audio' else _Text\n"
        "def text_config(cfg):\n"
        "    return cfg.text_config\n",
        encoding="utf-8",
    )
    (tmp_path / "halo" / "model_loading" / "checkpoint_coverage.py").write_text(
        "def from_pretrained_verified(cls, path, *, excuse_task_head=True, source=None, **kwargs):\n"
        "    return kwargs.get('attn_implementation')\n",
        encoding="utf-8",
    )

    env = {**os.environ, "PYTHONPATH": f"{COMPAT_DIR}{os.pathsep}{tmp_path}"}
    code = (
        "import types; "
        "from halo.model_loading.checkpoint_coverage import from_pretrained_verified; "
        "cfg = types.SimpleNamespace("
        "sub_configs={'text_config': object, 'audio_config': object}, "
        "text_config=types.SimpleNamespace(kind='text'), "
        "audio_config=types.SimpleNamespace(kind='audio')); "
        "res = from_pretrained_verified(object, 'google/gemma-4-E4B-it', config=cfg, attn_implementation='sdpa_flex_sliding'); "
        "assert res == {'': 'sdpa_flex_sliding', 'text_config': 'sdpa_flex_sliding', 'audio_config': None}, res"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "[halo-compat] patched halo.model_loading.checkpoint_coverage.from_pretrained_verified" in proc.stderr
