"""Fast clang-based C decompilation verifier and staged reward module."""

from __future__ import annotations

from .models import (
    DEFAULT_ALLOWED_HEADERS,
    RewardBreakdown,
    VerificationResult,
    VerificationStatus,
    VerificationTask,
    VerifierConfig,
)
from .reward import compute_reward
from .verifier import CVerifier, verify_submission

__all__ = [
    "CVerifier",
    "DEFAULT_ALLOWED_HEADERS",
    "RewardBreakdown",
    "VerificationResult",
    "VerificationStatus",
    "VerificationTask",
    "VerifierConfig",
    "compute_reward",
    "verify_submission",
]
