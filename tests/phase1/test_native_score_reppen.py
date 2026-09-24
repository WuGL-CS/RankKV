import csv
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

SAMPLE_ID = "6e0eaedbec902c0ef5fcb6f6c8408969a7d353db9d9c2ce3"
RUN_CSV = (
    ROOT
    / "experiments/phase1_bgap/qmsum/runs/random_qmsum_n20_local256_hook_c1024/passes"
    / "headroom_all_strategies.csv"
)


def _row_for(sample_id: str, strategy: str) -> dict:
    assert RUN_CSV.is_file(), f"missing fixture {RUN_CSV}"
    for row in csv.DictReader(RUN_CSV.open(encoding="utf-8")):
        if row.get("sample_id") == sample_id and row.get("strategy") == strategy:
            return row
    raise KeyError(f"{sample_id} / {strategy}")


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


def test_sample_6e0ea_random_penalized_below_full():
    full_row = _row_for(SAMPLE_ID, "full_kv")
    rand_row = _row_for(SAMPLE_ID, "random_dynamic_per_layer")
    full_b = compute_native_score_bundle("qmsum", full_row["prediction"], full_row["reference"])
    rand_b = compute_native_score_bundle("qmsum", rand_row["prediction"], rand_row["reference"])
    assert rand_b["rep4"] > full_b["rep4"]
    assert rand_b["native_penalized"] < full_b["native_penalized"]


def test_apply_degeneration_penalty_clip():
    assert apply_degeneration_penalty(0.5, 0.1, tau=0.3) == 0.5
    assert apply_degeneration_penalty(0.5, 1.0, tau=0.3) == 0.0


def test_compute_repetition_stats_bounds():
    stats = compute_repetition_stats("a b c d e f")
    assert 0.0 <= stats["rep4"] <= 1.0
    assert 0.0 <= stats["distinct2"] <= 1.0
