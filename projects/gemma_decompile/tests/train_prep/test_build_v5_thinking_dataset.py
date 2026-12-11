"""Unit tests for Phase 2 Offline GRPO v5 dataset builder (group-relative concise rewards)."""

from __future__ import annotations

import itertools

import pytest
from scripts.train_prep.build_v5_thinking_dataset import (
    COMPILE_ONLY_REWARD,
    CONCISE_CLEAN_REWARD,
    HARD_FAIL_REWARD,
    LONG_CLEAN_REWARD,
    WARN_PASS_REWARD,
    assert_v5_sign_purity,
    score_group_concise_thinking,
    select_kl_anchor_record,
    subsample_k16_to_balanced_k6,
)


def _rec(
    *,
    passed: int = 8,
    total: int = 8,
    compiled: bool = True,
    warn: int = 0,
    tok_len: int = 3000,
    closed: bool = True,
    truncated: bool = False,
) -> dict[str, object]:
    body = "x" * (tok_len * 4)
    raw = (
        f"<|channel>thought\n{body}\n<channel|>\n```c\nint f(void){{return 0;}}\n```"
        if closed
        else f"<|channel>thought\n{body}"
    )
    return {
        "status": "ok" if compiled else "compile_error",
        "compiled": compiled,
        "passed_cases": passed,
        "total_cases": total,
        "warning_count": warn,
        "ghidra_artifacts": [],
        "compliance_violations": [],
        "safety_violations": [],
        "finish_reason": "length" if truncated else "stop",
        "truncated": truncated,
        "raw_response": raw,
        "completion_tokens": tok_len,
        "api_error": "",
    }


def test_group_relative_concise_thinking_rewards_multi_and_single_clean() -> None:
    """Clean passes split at group median L_med; single clean pass uses 6000-token threshold."""
    group = [
        _rec(tok_len=2000),  # clean <= med (4000) -> 1.00
        _rec(tok_len=4000),  # clean <= med (4000) -> 1.00
        _rec(tok_len=7000),  # clean > med (4000) -> 0.96
        _rec(warn=1, tok_len=1500),  # warn pass -> 0.90
        _rec(passed=4, total=8, tok_len=2500),  # compile_ok -> 0.15
        _rec(compiled=False, passed=0, total=8),  # fail -> 0.00
    ]
    rewards, _, _ = score_group_concise_thinking(group)
    assert rewards == [
        CONCISE_CLEAN_REWARD,
        CONCISE_CLEAN_REWARD,
        LONG_CLEAN_REWARD,
        WARN_PASS_REWARD,
        COMPILE_ONLY_REWARD,
        HARD_FAIL_REWARD,
    ]
    assert_v5_sign_purity(rewards)

    # Single clean pass: <= 6000 -> 1.00, > 6000 -> 0.96
    r_short, _, _ = score_group_concise_thinking([_rec(tok_len=5500), _rec(passed=0, total=8)])
    assert r_short == [CONCISE_CLEAN_REWARD, COMPILE_ONLY_REWARD]
    r_long, _, _ = score_group_concise_thinking([_rec(tok_len=6500), _rec(passed=0, total=8)])
    assert r_long == [LONG_CLEAN_REWARD, COMPILE_ONLY_REWARD]


def test_unclosed_thinking_and_truncation_always_zero() -> None:
    """Unclosed <|channel>thought or length truncation must always score 0.00."""
    group = [
        _rec(tok_len=3000),
        _rec(closed=False, tok_len=3000),
        _rec(truncated=True, tok_len=3000),
    ]
    rewards, _, _ = score_group_concise_thinking(group)
    assert rewards == [CONCISE_CLEAN_REWARD, HARD_FAIL_REWARD, HARD_FAIL_REWARD]


def test_exhaustive_k6_sign_purity_holds_across_all_mixed_combinations() -> None:
    """Every possible K=6 mixed group from {1.00, 0.96, 0.90, 0.15, 0.00} must be sign-pure."""
    pos_tiers = (1.00, 0.96, 0.90)
    neg_tiers = (0.15, 0.00)
    checked = 0
    for n_pos in range(1, 6):
        n_neg = 6 - n_pos
        for p_comb in itertools.combinations_with_replacement(pos_tiers, n_pos):
            for n_comb in itertools.combinations_with_replacement(neg_tiers, n_neg):
                assert_v5_sign_purity(list(p_comb) + list(n_comb))
                checked += 1
    assert checked > 50

    # Degenerate all-pass or all-fail must fail sign-purity assertion
    with pytest.raises(AssertionError):
        assert_v5_sign_purity([1.0, 1.0, 1.0, 1.0, 1.0, 1.0])


def test_subsample_k16_to_balanced_k6_and_kl_anchor() -> None:
    """K=16 pool with >=1 pass and >=1 fail subsamples to balanced K=6 sign-pure group."""
    pool = [
        *[_rec(tok_len=2000 + i * 500) for i in range(4)],  # 4 clean passes
        *[_rec(passed=5, total=8, tok_len=3000 + i * 200) for i in range(6)],  # 6 compile_ok
        *[_rec(compiled=False, passed=0, total=8, tok_len=2500 + i * 100) for i in range(6)],
    ]
    sub = subsample_k16_to_balanced_k6(pool, group_size=6, max_positives=3)
    assert sub is not None
    assert len(sub) == 6
    rewards, _, _ = score_group_concise_thinking(sub)
    assert sum(r >= 0.90 for r in rewards) == 3
    assert sum(r == 0.15 for r in rewards) >= 1
    assert sum(r == 0.00 for r in rewards) >= 1
    assert_v5_sign_purity(rewards)

    # All-fail K=16 returns None
    assert subsample_k16_to_balanced_k6([_rec(passed=0, total=8) for _ in range(16)]) is None

    # KL anchor picks median clean length
    anchor = select_kl_anchor_record([_rec(tok_len=1000), _rec(tok_len=3000), _rec(tok_len=9000)])
    assert anchor["completion_tokens"] == 3000
