import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.ab_metrics import (  # noqa: E402
    DEFAULT_REP4_TAU,
    apply_degeneration_penalty,
    compute_native_score_bundle,
    compute_repetition_stats,
)



def test_coherent_text_penalty_near_one():
    pred = (
        "He thought the service still exists and was concerned about the pause "
        "in work to create in-patient capacity."
    )
    ref = "He was concerned about in-patient capacity and staff commitment."
    bundle = compute_native_score_bundle("qmsum", pred, ref)
    assert bundle["rep4"] < DEFAULT_REP4_TAU
    assert bundle["native_penalized"] == bundle["native_raw"]


def test_repetitive_text_penalized():
    pred = (
        "challenge in terms of the challenge in terms of the challenge in terms of "
        "perinatal mental health challenge in terms of the challenge"
    )
    ref = "He was concerned about perinatal mental health and in-patient provision."
    bundle = compute_native_score_bundle("qmsum", pred, ref)
    assert bundle["rep4"] > DEFAULT_REP4_TAU
    assert bundle["native_penalized"] < bundle["native_raw"]
    assert bundle["degenerate_flag"] is True


def test_penalty_orders_faithful_and_repetitive_predictions():
    reference = "The committee agreed to meet again in June."
    full = compute_native_score_bundle("qmsum", reference, reference)
    repeated = compute_native_score_bundle("qmsum", (reference + " ") * 5, reference)
    assert repeated["rep4"] > full["rep4"]
    assert repeated["native_penalized"] < full["native_penalized"]


def test_apply_degeneration_penalty_clip():
    assert apply_degeneration_penalty(0.5, 0.1, tau=0.3) == 0.5
    assert apply_degeneration_penalty(0.5, 1.0, tau=0.3) == 0.0


def test_compute_repetition_stats_bounds():
    stats = compute_repetition_stats("a b c d e f")
    assert 0.0 <= stats["rep4"] <= 1.0
    assert 0.0 <= stats["distinct2"] <= 1.0
