"""Runtime compatibility shim for Halo 1.3.0 container images (Gemma-4 E4B).

Placed in ``projects/gemma_decompile/scripts/train/halo_compat/`` and prepended to
``PYTHONPATH`` inside HF Jobs / Modal Halo 1.3.0 containers so Python's ``site`` module
imports it automatically across ``halo``, ``torchrun``, and all worker ranks.

Pure stdlib at import time (zero ``torch`` / ``transformers`` / ``halo`` imports at startup).
Backports two upstream Halo fixes from commit ``f9a4e63d`` (PRs #415 and #416) idempotently,
becoming a no-op once the base image includes them:

1. PR #415 (issue #411): ``resolve_build_attn_implementation`` narrows a scalar
   ``attn_implementation`` (e.g. ``"sdpa_flex_sliding"``) to a per-sub-config dict so
   ``Gemma4AudioModel`` (which refuses SDPA / Flex / Flash) builds on its default ``"eager"``
   while ``text_config`` and ``vision_config`` keep fast attention.
2. PR #416 (issue #412): ``_resolve_sliding_kernel_options`` selects compact FlexAttention
   tiles on 99 KiB shared-memory GPUs (SM120 / RTX PRO 6000) instead of SM100 228 KiB tiles.

Set ``HALO_GEMMA4_COMPAT=0`` to disable the shim.
"""

from __future__ import annotations

import functools
import importlib
import importlib.abc
import os
import sys
from typing import Any

_PATCHED_ATTR = "_halo_gemma4_compat_patched"

_COMPACT_SHARED_MEMORY_BYTES = 99 * 1024
_COMPACT_SLIDING_KERNEL_OPTIONS: dict[str, int] = {
    "BLOCK_M": 32,
    "BLOCK_N": 64,
    "fwd_num_warps": 4,
    "fwd_num_stages": 2,
    "BLOCK_M1": 32,
    "BLOCK_N1": 32,
    "BLOCK_M2": 32,
    "BLOCK_N2": 32,
    "bwd_num_warps": 8,
    "bwd_num_stages": 2,
}


def _log(message: str) -> None:
    sys.stderr.write(f"[halo-compat] {message}\n")
    sys.stderr.flush()


def _attn_support_flag(attn_implementation: str, is_flash_fn: Any) -> str | None:
    """Return the model-class capability attribute transformers checks for ``attn_implementation``."""
    if is_flash_fn(attn_implementation):
        return "_supports_flash_attn"
    if "flex_attention" in attn_implementation:
        return "_supports_flex_attn"
    if "sdpa" in attn_implementation:
        return "_supports_sdpa"
    return None


def resolve_build_attn_implementation(
    model_config: Any,
    attn_implementation: str | dict[str, str | None] | None,
    *,
    selection_module: Any | None = None,
) -> str | dict[str, str | None] | None:
    """Narrow a scalar attention label per sub-config when a non-text tower refuses it.

    Backport of Halo PR #415 (commit ``f9a4e63d``) for Halo 1.3.0 containers where
    ``Gemma4AudioModel._supports_sdpa`` is ``False``.
    """
    if not isinstance(attn_implementation, str) or model_config is None:
        return attn_implementation
    sel = selection_module or importlib.import_module("halo.models.attention.selection")
    upstream = getattr(sel, "resolve_build_attn_implementation", None)
    if upstream is not None:
        return upstream(model_config, attn_implementation)
    flag = _attn_support_flag(attn_implementation, sel.is_flash_attn_implementation)
    if flag is None:
        return attn_implementation
    sub_configs = getattr(model_config, "sub_configs", None) or ()
    refusing = [
        name
        for name in sub_configs
        if (sub := getattr(model_config, name, None)) is not None
        and not getattr(sel.mapped_model_class(sub, sel.AutoModel), flag, True)
    ]
    if not refusing:
        return attn_implementation
    text_cfg = sel.text_config(model_config)
    towers = tuple(name for name in refusing if getattr(model_config, name) is not text_cfg)
    if not towers:
        return attn_implementation
    present = [name for name in sub_configs if getattr(model_config, name, None) is not None]
    return {
        "": attn_implementation,
        **{name: None if name in towers else attn_implementation for name in present},
    }


def _has_upstream_attn_fix(selection_module: Any | None = None) -> bool:
    """Return True if the installed Halo already ships PR #415."""
    if selection_module is None:
        try:
            selection_module = importlib.import_module("halo.models.attention.selection")
        except Exception:
            return False
    return hasattr(selection_module, "resolve_build_attn_implementation")


def _patch_checkpoint_coverage(module: Any, *, selection_module: Any | None = None) -> bool:
    """Wrap ``from_pretrained_verified`` to narrow ``attn_implementation`` per sub-config."""
    if _has_upstream_attn_fix(selection_module):
        return False
    orig = getattr(module, "from_pretrained_verified", None)
    if orig is None or getattr(orig, _PATCHED_ATTR, False):
        return False

    @functools.wraps(orig)
    def _wrapped_from_pretrained_verified(
        model_class: Any,
        model_name_or_path: str | None,
        *,
        excuse_task_head: bool = True,
        source: str | None = None,
        **kwargs: Any,
    ) -> Any:
        if "attn_implementation" in kwargs:
            kwargs["attn_implementation"] = resolve_build_attn_implementation(
                kwargs.get("config"),
                kwargs["attn_implementation"],
                selection_module=selection_module,
            )
        return orig(
            model_class,
            model_name_or_path,
            excuse_task_head=excuse_task_head,
            source=source,
            **kwargs,
        )

    setattr(_wrapped_from_pretrained_verified, _PATCHED_ATTR, True)
    module.from_pretrained_verified = _wrapped_from_pretrained_verified
    _log("patched halo.model_loading.checkpoint_coverage.from_pretrained_verified (PR #415)")
    return True


def _patch_meta_shell(module: Any, *, selection_module: Any | None = None) -> bool:
    """Wrap ``_instantiate_from_config_on_meta`` and ``instantiate_on_meta`` (PR #415)."""
    if _has_upstream_attn_fix(selection_module):
        return False

    patched_any = False

    orig_from_cfg = getattr(module, "_instantiate_from_config_on_meta", None)
    if orig_from_cfg is not None and not getattr(orig_from_cfg, _PATCHED_ATTR, False):

        @functools.wraps(orig_from_cfg)
        def _wrapped_instantiate_from_config_on_meta(
            model_class: Any,
            config: Any,
            dtype: Any,
            trust_remote_code: bool,
            **model_kwargs: Any,
        ) -> Any:
            if "attn_implementation" in model_kwargs:
                model_kwargs["attn_implementation"] = resolve_build_attn_implementation(
                    config,
                    model_kwargs["attn_implementation"],
                    selection_module=selection_module,
                )
            return orig_from_cfg(model_class, config, dtype, trust_remote_code, **model_kwargs)

        setattr(_wrapped_instantiate_from_config_on_meta, _PATCHED_ATTR, True)
        module._instantiate_from_config_on_meta = _wrapped_instantiate_from_config_on_meta
        patched_any = True

    orig_meta = getattr(module, "instantiate_on_meta", None)
    if orig_meta is not None and not getattr(orig_meta, _PATCHED_ATTR, False):

        @functools.wraps(orig_meta)
        def _wrapped_instantiate_on_meta(
            model_name_or_path: str,
            model_class: Any,
            config: Any,
            dtype: Any = None,
            *,
            trust_remote_code: bool,
            config_only: bool = False,
            **model_kwargs: Any,
        ) -> Any:
            if "attn_implementation" in model_kwargs:
                model_kwargs["attn_implementation"] = resolve_build_attn_implementation(
                    config,
                    model_kwargs["attn_implementation"],
                    selection_module=selection_module,
                )
            return orig_meta(
                model_name_or_path,
                model_class,
                config,
                dtype,
                trust_remote_code=trust_remote_code,
                config_only=config_only,
                **model_kwargs,
            )

        setattr(_wrapped_instantiate_on_meta, _PATCHED_ATTR, True)
        module.instantiate_on_meta = _wrapped_instantiate_on_meta
        patched_any = True

    if patched_any:
        _log("patched halo.model_loading.lazy_safetensors.meta_shell (PR #415)")
    return patched_any


def _patch_sdpa_flex_sliding(module: Any) -> bool:
    """Patch ``_block_sparse_attention`` tile selection for 99 KiB GPUs such as SM120 (PR #416)."""
    if hasattr(module, "_resolve_sliding_kernel_options"):
        return False
    orig_block_sparse = getattr(module, "_block_sparse_attention", None)
    if orig_block_sparse is None or getattr(orig_block_sparse, _PATCHED_ATTR, False):
        return False

    torch_mod = module.torch
    sm100_options = module._SM100_SLIDING_KERNEL_OPTIONS
    tuned_head_dim = module._TUNED_HEAD_DIM
    sdpa_flex_sliding_name = module.SDPA_FLEX_SLIDING

    def _resolve_sliding_kernel_options(query: Any) -> dict[str, int] | None:
        if (
            query.dtype not in (torch_mod.bfloat16, torch_mod.float16)
            or query.shape[-1] != tuned_head_dim
            or not torch_mod.cuda.is_available()
        ):
            return None
        if torch_mod.cuda.get_device_capability()[0] == 10:
            return sm100_options
        shared_memory = torch_mod.cuda.get_device_properties().shared_memory_per_block_optin
        if shared_memory > _COMPACT_SHARED_MEMORY_BYTES:
            return None
        if shared_memory < _COMPACT_SHARED_MEMORY_BYTES:
            raise RuntimeError(
                f"{sdpa_flex_sliding_name}: this GPU allows {shared_memory} B of shared memory per block, under the "
                f"{_COMPACT_SHARED_MEMORY_BYTES} B its smallest FlexAttention tiles at head_dim {tuned_head_dim} are "
                "sized for. Set HALO_FLEX_SLIDING=0 to run these layers on plain SDPA."
            )
        return _COMPACT_SLIDING_KERNEL_OPTIONS

    @functools.wraps(orig_block_sparse)
    def _patched_block_sparse_attention(
        query: Any,
        key: Any,
        value: Any,
        block_masks: Any,
        scaling: float | None,
    ) -> Any:
        q_len = query.shape[-2]
        query, key, value = module.to_autocast_dtype(query, key, value)
        records_grad = torch_mod.is_grad_enabled() and any(t.requires_grad for t in (query, key, value))
        if records_grad:
            query, key, value = (
                t if t.requires_grad else t.detach().requires_grad_() for t in (query, key, value)
            )
        kernel_options = _resolve_sliding_kernel_options(query)
        rows = zip(
            module._padded_rows(query),
            module._padded_rows(key),
            module._padded_rows(value),
            block_masks,
            strict=True,
        )
        with torch_mod.set_grad_enabled(records_grad), torch_mod.autocast(query.device.type, enabled=False):
            out = torch_mod.cat(
                [
                    module._compiled_flex(
                        q,
                        k,
                        v,
                        block_mask=block_mask,
                        scale=scaling,
                        enable_gqa=query.shape[1] != key.shape[1],
                        kernel_options=kernel_options,
                    )
                    for q, k, v, block_mask in rows
                ]
            )
        return out[:, :, :q_len].transpose(1, 2).contiguous()

    setattr(_patched_block_sparse_attention, _PATCHED_ATTR, True)
    module._COMPACT_SHARED_MEMORY_BYTES = _COMPACT_SHARED_MEMORY_BYTES
    module._COMPACT_SLIDING_KERNEL_OPTIONS = _COMPACT_SLIDING_KERNEL_OPTIONS
    module._resolve_sliding_kernel_options = _resolve_sliding_kernel_options
    module._block_sparse_attention = _patched_block_sparse_attention
    _log("patched halo.models.attention.sdpa_flex_sliding._block_sparse_attention (PR #416)")
    return True


_TARGET_PATCHERS: dict[str, Any] = {
    "halo.model_loading.checkpoint_coverage": _patch_checkpoint_coverage,
    "halo.model_loading.lazy_safetensors.meta_shell": _patch_meta_shell,
    "halo.models.attention.sdpa_flex_sliding": _patch_sdpa_flex_sliding,
}


class _PostExecLoader(importlib.abc.Loader):
    """Wrap an existing module loader to run a patcher right after ``exec_module``."""

    def __init__(self, loader: Any, patcher: Any) -> None:
        self._loader = loader
        self._patcher = patcher

    def create_module(self, spec: Any) -> Any:
        return self._loader.create_module(spec)

    def exec_module(self, module: Any) -> None:
        self._loader.exec_module(module)
        self._patcher(module)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._loader, name)


class _HaloCompatFinder(importlib.abc.MetaPathFinder):
    """Meta-path hook applying Halo 1.3.0 compatibility patches as target modules import."""

    def __init__(self) -> None:
        self._in_progress: set[str] = set()

    def find_spec(self, fullname: str, path: Any, target: Any = None) -> Any:
        patcher = _TARGET_PATCHERS.get(fullname)
        if patcher is None or fullname in self._in_progress:
            return None
        self._in_progress.add(fullname)
        try:
            for finder in list(sys.meta_path):
                if finder is self:
                    continue
                find_spec = getattr(finder, "find_spec", None)
                if find_spec is None:
                    continue
                spec = find_spec(fullname, path, target)
                if spec is not None and spec.loader is not None:
                    spec.loader = _PostExecLoader(spec.loader, patcher)
                    return spec
            return None
        finally:
            self._in_progress.discard(fullname)


def install() -> bool:
    """Install the Halo 1.3.0 compatibility meta-path hook when enabled."""
    if os.environ.get("HALO_GEMMA4_COMPAT", "1") == "0":
        return False
    if not any(isinstance(finder, _HaloCompatFinder) for finder in sys.meta_path):
        sys.meta_path.insert(0, _HaloCompatFinder())
    for mod_name, patcher in _TARGET_PATCHERS.items():
        mod = sys.modules.get(mod_name)
        if mod is not None:
            patcher(mod)
    return True


install()
