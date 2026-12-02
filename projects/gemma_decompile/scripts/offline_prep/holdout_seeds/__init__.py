"""Holdout evaluation catalog of 72 self-contained C11 functions across 6 categories."""

from __future__ import annotations

from ..seed_catalog import SeedFunction
from .array_pointer import ARRAY_POINTER_SEEDS
from .bitwise import BITWISE_SEEDS
from .control_arithmetic import CONTROL_ARITHMETIC_SEEDS
from .hash_checksum import HASH_CHECKSUM_SEEDS
from .state_machine import STATE_MACHINE_SEEDS
from .struct_layout import STRUCT_LAYOUT_SEEDS

EVAL_HOLDOUT_FUNCTIONS: tuple[SeedFunction, ...] = (
    *BITWISE_SEEDS,
    *HASH_CHECKSUM_SEEDS,
    *ARRAY_POINTER_SEEDS,
    *STRUCT_LAYOUT_SEEDS,
    *STATE_MACHINE_SEEDS,
    *CONTROL_ARITHMETIC_SEEDS,
)


def _validate_catalog(seeds: tuple[SeedFunction, ...]) -> None:
    if len(seeds) != 72:
        raise RuntimeError(f"Expected 72 holdout functions, got {len(seeds)}")
    ids = [s.func_id for s in seeds]
    syms = [s.symbol_name for s in seeds]
    if len(set(ids)) != len(ids):
        raise RuntimeError("Duplicate func_id in EVAL_HOLDOUT_FUNCTIONS")
    if len(set(syms)) != len(syms):
        raise RuntimeError("Duplicate symbol_name in EVAL_HOLDOUT_FUNCTIONS")
    for seed in seeds:
        if seed.category == "struct_layout" and seed.shared_header:
            raise RuntimeError(
                f"struct_layout seed {seed.func_id} must keep shared_header empty"
            )


_validate_catalog(EVAL_HOLDOUT_FUNCTIONS)

__all__ = ["EVAL_HOLDOUT_FUNCTIONS"]
