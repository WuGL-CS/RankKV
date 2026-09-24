"""TailFactRecall / HeadFactRecall proxy metrics."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from eval.ab_metrics import (
    compute_fact_recall_components,
    compute_fact_recall_components_v4,
    reference_unit_frequency,
    split_tail_head_units,
    split_tail_head_units_v4,
)


def test_tail_head_split_by_frequency():
    ref = (
        "Alice met Bob in 2020. Alice met Bob again. Alice met Bob once more. "
        "RareTailToken appears only here."
    )
    freq = reference_unit_frequency(ref)
    assert freq["alice"] >= 3
    assert freq["raretailtoken"] == 1
    tail, head = split_tail_head_units(ref)
    assert "raretailtoken" in tail
    assert "alice" in head


def test_tail_recall_lower_when_tail_missing():
    ref = "RareEntity X appears once. CommonTerm CommonTerm CommonTerm."
    pred_miss = "CommonTerm CommonTerm CommonTerm."
    pred_hit = "RareEntity X and CommonTerm CommonTerm CommonTerm."
    fact_miss, tail_miss, head_miss = compute_fact_recall_components(pred_miss, ref)
    fact_hit, tail_hit, head_hit = compute_fact_recall_components(pred_hit, ref)
    assert tail_miss is not None and tail_hit is not None
    assert tail_hit > tail_miss
    assert fact_hit >= fact_miss


def test_empty_tail_or_head_returns_none():
    ref = "Only once entity here."
    _, tail, head = compute_fact_recall_components("Only once entity here.", ref)
    assert tail is not None
    assert head is None


def test_v4_split_uses_context_frequency():
    # "Raredoc" appears 4x in context (separated so PROPN regex won't chain) -> head under v4.
    # "Boldface" appears once in context -> tail under v4, regardless of ref frequency.
    ref = "Raredoc met Boldface."
    ctx = (
        "Raredoc spoke. Raredoc waved. Raredoc sat. Raredoc left. "
        "Boldface listened."
    )
    tail_v4, head_v4 = split_tail_head_units_v4(ref, ctx)
    assert "raredoc" in head_v4
    assert "boldface" in tail_v4


def test_v4_no_middle_band_and_fact_unchanged():
    ref = "Alice met Bob in 2020. Carol joined later."
    ctx = "Alice Alice Alice. Bob Bob. Carol once. 2020 2020 2020."
    pred = "Alice and Carol discussed 2020 plans."
    fact_v3, _, _ = compute_fact_recall_components(pred, ref)
    fact_v4, tail_v4, head_v4 = compute_fact_recall_components_v4(pred, ref, ctx)
    assert fact_v3 == fact_v4
    tail_units, head_units = split_tail_head_units_v4(ref, ctx)
    from eval.ab_metrics import extract_factual_units
    assert sorted(tail_units + head_units) == sorted(extract_factual_units(ref))


def test_v4_empty_context_puts_all_units_in_tail():
    ref = "Alice met Bob."
    _, tail, head = compute_fact_recall_components_v4("Alice", ref, "")
    assert tail is not None
    assert head is None
