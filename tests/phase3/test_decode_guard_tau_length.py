"""Tests for length-scaled decode guard tau."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.ab_metrics import (  # noqa: E402
    DEFAULT_DECODE_GUARD_TAU_BETA,
    DEFAULT_REP4_TAU,
    decode_guard_tau_at_check,
    simulate_decode_guard_v2_fallback,
    tau_from_length,
)


def test_tau_from_length_anchor():
    assert tau_from_length(128) == pytest.approx(0.30)


def test_tau_from_length_scales_with_beta():
    assert tau_from_length(512, beta=0.08) == pytest.approx(0.46, abs=0.01)
    assert tau_from_length(1024, beta=0.08) == pytest.approx(0.54, abs=0.01)


def test_tau_from_length_monotone():
    lengths = [32, 64, 128, 256, 512, 1024]
    taus = [tau_from_length(L) for L in lengths]
    assert taus == sorted(taus)


def test_tau_from_length_clamps_at_max():
    assert tau_from_length(1_000_000, tau_max=0.65) == 0.65


def test_decode_guard_tau_at_check_fixed_mode():
    assert decode_guard_tau_at_check(512, tau_mode="fixed", tau_fixed=0.3) == 0.3


def test_default_beta_matches_production():
    assert DEFAULT_DECODE_GUARD_TAU_BETA == pytest.approx(0.15)


def test_decode_guard_tau_at_check_length_mode():
    assert decode_guard_tau_at_check(
        512, tau_mode="length", beta=DEFAULT_DECODE_GUARD_TAU_BETA
    ) == pytest.approx(0.60, abs=0.01)


def test_simulate_gov_mid_no_longer_triggers_at_beta_08():
    """Gov mid rep4 ~0.31 should pass with length-scaled tau but fail at fixed 0.3."""
    rep4_mid = 0.31
    max_new = 1024
    fixed_fb, _ = simulate_decode_guard_v2_fallback(
        rep4_mid=rep4_mid,
        rep4_final=None,
        max_new_tokens=max_new,
        tau_mode="fixed",
        tau_fixed=DEFAULT_REP4_TAU,
    )
    len_fb, _ = simulate_decode_guard_v2_fallback(
        rep4_mid=rep4_mid,
        rep4_final=None,
        max_new_tokens=max_new,
        tau_mode="length",
        beta=0.08,
    )
    assert fixed_fb is True
    assert len_fb is False


def test_simulate_end_check_uses_max_new_tokens():
    fb, phase = simulate_decode_guard_v2_fallback(
        rep4_mid=0.10,
        rep4_final=0.40,
        max_new_tokens=1024,
        tau_mode="length",
        beta=0.08,
    )
    assert fb is False
    assert phase == ""

    fb_high, phase_high = simulate_decode_guard_v2_fallback(
        rep4_mid=0.10,
        rep4_final=0.60,
        max_new_tokens=1024,
        tau_mode="length",
        beta=0.08,
    )
    assert fb_high is True
    assert phase_high == "end"
