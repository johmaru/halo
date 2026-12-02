"""Hard holdout evaluation catalog of 24 challenging C11 functions across 4 categories."""

from __future__ import annotations

from ..seed_catalog import SeedFunction
from .jumptable_fsm import HARD_JUMPTABLE_SEEDS
from .multi_func_tu import HARD_MULTI_FUNC_SEEDS
from .padded_structs import HARD_STRUCT_SEEDS
from .simd_vectorized import HARD_SIMD_SEEDS

HARD_HOLDOUT_FUNCTIONS: tuple[SeedFunction, ...] = (
    *HARD_STRUCT_SEEDS,
    *HARD_SIMD_SEEDS,
    *HARD_MULTI_FUNC_SEEDS,
    *HARD_JUMPTABLE_SEEDS,
)


def _validate_hard_catalog(seeds: tuple[SeedFunction, ...]) -> None:
    if len(seeds) != 24:
        raise RuntimeError(f"Expected 24 hard holdout functions, got {len(seeds)}")
    ids = [s.func_id for s in seeds]
    syms = [s.symbol_name for s in seeds]
    if len(set(ids)) != len(ids):
        raise RuntimeError("Duplicate func_id in HARD_HOLDOUT_FUNCTIONS")
    if len(set(syms)) != len(syms):
        raise RuntimeError("Duplicate symbol_name in HARD_HOLDOUT_FUNCTIONS")
    for seed in seeds:
        if seed.shared_header:
            raise RuntimeError(
                f"Hard holdout seed {seed.func_id} must keep shared_header empty"
            )


_validate_hard_catalog(HARD_HOLDOUT_FUNCTIONS)

__all__ = ["HARD_HOLDOUT_FUNCTIONS"]
