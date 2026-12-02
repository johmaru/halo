#!/usr/bin/env python
"""Launch Halo Environmental GRPO with ``DecompileEnvironment`` without modifying Halo core.

Example:
    Serve vLLM with Thinking OFF toggle template::

        vllm serve google/gemma-4-E4B-it \\
            --chat-template projects/gemma_decompile/configs/halo/templates/gemma4-text-thinking-toggle.jinja \\
            --return-tokens-as-token-ids \\
            --weight-transfer-config '{"backend":"nccl"}'

    Launch distributed GRPO training::

        DIST_NCCL_TIMEOUT_MINUTES=60 torchrun --nproc_per_node=4 \\
            projects/gemma_decompile/scripts/train/run_env_grpo.py \\
            projects/gemma_decompile/configs/halo/env_grpo_gemma4_e4b_lora.yaml
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any


def _ensure_import_paths() -> None:
    """Add project ``src/`` and Halo repository root to ``sys.path`` without shadowing Halo ``scripts/``."""
    project_root = Path(__file__).resolve().parents[2]
    halo_root = Path(__file__).resolve().parents[4]
    src_dir = str(project_root / "src")
    halo_dir = str(halo_root)
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    if Path(halo_dir).is_dir():
        if halo_dir in sys.path:
            sys.path.remove(halo_dir)
        sys.path.insert(0, halo_dir)


def main() -> None:
    """Register ``hybrid_decompile`` and run Halo's Environmental GRPO entrypoint."""
    _ensure_import_paths()

    from halo_env.decompile_env import DecompileEnvironment  # noqa: PLC0415

    import scripts.training.grpo.environmental as halo_env_script  # noqa: PLC0415
    from halo.entrypoints.script import with_distributed_teardown  # noqa: PLC0415
    from halo.environments.registry import register_environment  # noqa: PLC0415
    from halo.trainers.grpo.environmental.trainer import (  # noqa: PLC0415
        DistributedAsyncEnvironmentalGRPOTrainer,
    )

    register_environment("hybrid_decompile", lambda cfg: DecompileEnvironment(**cfg), override=True)

    original_trainer_cls = DistributedAsyncEnvironmentalGRPOTrainer

    class _HybridDecompileTrainer(original_trainer_cls):
        """Pass ``environment_cls`` directly so Ray actors instantiate ``DecompileEnvironment``."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            env_cfg = kwargs.pop("environment_config", None)
            is_hybrid = getattr(env_cfg, "environment_type", "") == "hybrid_decompile"
            if env_cfg is not None and is_hybrid:
                kwargs["environment_cls"] = DecompileEnvironment
                kwargs["environment_kwargs"] = env_cfg.to_env_config()
            elif env_cfg is not None:
                kwargs["environment_config"] = env_cfg
            super().__init__(*args, **kwargs)

    halo_env_script.DistributedAsyncEnvironmentalGRPOTrainer = _HybridDecompileTrainer
    with_distributed_teardown(halo_env_script.main)()


if __name__ == "__main__":
    main()
