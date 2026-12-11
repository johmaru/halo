"""Unit tests for Arm A v4.5-curated dataset builder (high-confidence K=16 filter + sign purity)."""

from __future__ import annotations

import itertools

from scripts.train_prep.build_v45_curated_dataset import (
    V45_COMPILE_ONLY_REWARD,
    V45_CONCISE_CLEAN_REWARD,
    V45_HARD_FAIL_REWARD,
    V45_LONG_CLEAN_REWARD,
    V45_WARN_PASS_REWARD,
    assert_v45_sign_purity,
    is_high_confidence_k16_task,
    score_group_v45_curated,
)


def _rec(
    *,
    passed: int = 8,
    total: int = 8,
    compiled: bool = True,
    warn: int = 0,
    tok_len: int = 3500,
) -> dict[str, object]:
    raw = f"<|channel>thought\n{'a' * (tok_len * 4)}\n<channel|>\n```c\nint f(void){{return 0;}}\n```"
    return {
        "status": "ok" if compiled else "compile_error",
        "compiled": compiled,
        "passed_cases": passed,
        "total_cases": total,
        "warning_count": warn,
        "ghidra_artifacts": [],
        "compliance_violations": [],
        "safety_violations": [],
        "finish_reason": "stop",
        "truncated": False,
        "raw_response": raw,
        "completion_tokens": tok_len,
        "api_error": "",
    }


def test_high_confidence_k16_filter_rejects_lucky_1_of_16_and_long_passes() -> None:
    """Only tasks with >=2/16 passes and a Clean Pass <= 6000 tokens are admitted."""
    fails = [_rec(passed=0, total=8) for _ in range(15)]
    assert not is_high_confidence_k16_task([_rec(tok_len=3000), *fails])
    assert not is_high_confidence_k16_task([_rec(tok_len=7500), _rec(tok_len=8200), *fails[:14]])
    assert not is_high_confidence_k16_task([_rec(warn=1, tok_len=3000), _rec(warn=1, tok_len=3200), *fails[:14]])
    assert is_high_confidence_k16_task([_rec(tok_len=5800), _rec(tok_len=7100), *fails[:14]])


def test_v45_curated_rewards_and_exhaustive_k6_sign_purity() -> None:
    """Gentle {1.00, 0.98, 0.93, 0.15, 0.00} rewards must be 100% sign-pure for all K=6 mixes."""
    group = [
        _rec(tok_len=2500),
        _rec(tok_len=4500),
        _rec(tok_len=6500),
        _rec(warn=1, tok_len=2000),
        _rec(passed=4, total=8),
        _rec(compiled=False, passed=0, total=8),
    ]
    rewards, _, _ = score_group_v45_curated(group)
    assert rewards == [
        V45_CONCISE_CLEAN_REWARD,
        V45_CONCISE_CLEAN_REWARD,
        V45_LONG_CLEAN_REWARD,
        V45_WARN_PASS_REWARD,
        V45_COMPILE_ONLY_REWARD,
        V45_HARD_FAIL_REWARD,
    ]
    for n_pos in range(1, 6):
        for p_c in itertools.combinations_with_replacement((1.00, 0.98, 0.93), n_pos):
            for n_c in itertools.combinations_with_replacement((0.15, 0.00), 6 - n_pos):
                assert_v45_sign_purity(list(p_c) + list(n_c))
