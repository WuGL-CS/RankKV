"""Unit tests for eviction viz layer picking and plotting (synthetic, no GPU)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.eviction_viz import (
    DELTA_POLL_ORDER,
    TARGET_FIGS_PER_SAMPLE,
    EvictionVizCollector,
    figure_filename,
    pick_layers_for_sample,
)
from visualization.plot_eviction_foam import (
    _classify_middle_fates,
    plot_eviction_foam_layer,
    plot_sample_figures,
)


def _synthetic_layer(
    layer_idx: int,
    *,
    delta_layer: float,
    swap_count: int,
    keep_gini: float,
    t: int = 64,
    sink: int = 2,
    local: int = 4,
    budget: int = 20,
) -> dict:
    rng = np.random.default_rng(layer_idx + int(delta_layer * 100))
    a = rng.random(t)
    v = rng.random(t)
    keep = np.zeros(t, dtype=bool)
    keep[:sink] = True
    keep[-local:] = True
    middle = list(range(sink, t - local))
    b_eff = max(0, budget - sink - local)
    if middle and b_eff > 0:
        order = np.argsort(-a[middle])[:b_eff]
        for j in order:
            keep[middle[int(j)]] = True
    s_star_local = list(range(min(b_eff, len(middle))))
    chosen_local = [j for j in range(len(middle)) if keep[middle[j]]]
    return {
        "layer_idx": layer_idx,
        "seq_len": t,
        "sink_size": sink,
        "local_size": local,
        "budget": budget,
        "b_eff": b_eff,
        "a_full": a.tolist(),
        "v_full": v.tolist(),
        "keep_mask": keep.astype(bool).tolist(),
        "middle_indices": middle,
        "s_star_local": s_star_local,
        "chosen_local": chosen_local,
        "token_ids": list(range(t)),
        "stats": {
            "delta_layer": delta_layer,
            "ndcg_final": 0.85 + 0.1 * (1.0 - delta_layer),
            "set_ndcg": 0.85 + 0.1 * (1.0 - delta_layer),
            "mu_star": float(layer_idx) * 0.1,
            "swap_count": swap_count,
            "keep_gini": keep_gini,
            "branch": "test",
        },
    }


def _synthetic_snapshot() -> dict:
    layers = {}
    for ti, tier in enumerate(DELTA_POLL_ORDER):
        for j in range(2):
            li = ti * 2 + j
            layers[li] = _synthetic_layer(
                li,
                delta_layer=tier,
                swap_count=10 - li,
                keep_gini=0.2 + j * 0.05,
            )
    return {"sample_id": "syn001", "n_layers": len(layers), "layers": {str(k): v for k, v in layers.items()}}


def test_pick_layers_polls_delta_tiers():
    snap = _synthetic_snapshot()
    picked = pick_layers_for_sample(snap, target=8)
    assert len(picked) == TARGET_FIGS_PER_SAMPLE
    tiers_seen = [p["delta_layer"] for p in picked]
    assert tiers_seen.count(1.0) == 2
    assert tiers_seen.count(0.95) == 2
    assert tiers_seen.count(0.90) == 2
    assert tiers_seen.count(0.85) == 2
    # priority: higher swap_count first within tier
    tier_100 = [p for p in picked if p["delta_layer"] == 1.0]
    assert tier_100[0]["swap_count"] >= tier_100[1]["swap_count"]


def test_pick_layers_skips_missing_tier():
    snap = _synthetic_snapshot()
    layers = {int(k): v for k, v in snap["layers"].items()}
    # drop 0.85 tier entirely
    layers = {k: v for k, v in layers.items() if v["stats"]["delta_layer"] != 0.85}
    snap2 = {"sample_id": "syn002", "layers": {str(k): v for k, v in layers.items()}}
    picked = pick_layers_for_sample(snap2, target=8)
    assert len(picked) == 6
    assert all(p["delta_layer"] != 0.85 for p in picked)


def test_figure_filename():
    assert figure_filename(1.0, 3) == "d100_L03.png"
    assert figure_filename(0.85, 16) == "d085_L16.png"


def test_collector_roundtrip(tmp_path: Path):
    col = EvictionVizCollector(sample_id="rt")
    layer = _synthetic_layer(0, delta_layer=0.95, swap_count=2, keep_gini=0.3)

    class _Pol:
        cumulative = np.asarray(layer["a_full"])
        value_scores = np.asarray(layer["v_full"])
        last_select_stats = layer["stats"]
        delta = 0.95

    col.record_layer(
        layer_idx=0,
        policy=_Pol(),
        keep_mask=np.asarray(layer["keep_mask"], dtype=bool),
        token_ids=layer["token_ids"],
        sink_size=layer["sink_size"],
        local_size=layer["local_size"],
        budget=layer["budget"],
    )
    path = tmp_path / "rt.json"
    col.save(path)
    loaded = json.loads(path.read_text(encoding="utf-8"))
    assert loaded["sample_id"] == "rt"
    assert "0" in loaded["layers"]


def test_classify_middle_fates_four_states():
    # S* = {0,1,2}, RankKV = {0,1,3} → keep∩, swap_out=2, swap_in=3, both_evict=4
    fates = _classify_middle_fates(5, s_star={0, 1, 2}, chosen={0, 1, 3})
    assert set(fates["h2o_keep"]) == {0, 1}
    assert set(fates["swap_out"]) == {2}
    assert set(fates["swap_in"]) == {3}
    assert set(fates["h2o_evict"]) == {4}


def test_plot_eviction_foam_layer(tmp_path: Path):
    layer = _synthetic_layer(5, delta_layer=0.9, swap_count=4, keep_gini=0.35)
    # Force a swap so four-fate path is exercised
    mid = layer["middle_indices"]
    b = min(3, len(mid))
    layer["s_star_local"] = list(range(b))
    layer["chosen_local"] = [0, 1, b] if len(mid) > b else list(range(b))
    out = plot_eviction_foam_layer(
        layer,
        sample_id="syn001",
        layer_idx=5,
        save_path=tmp_path / "d090_L05.png",
    )
    assert out.is_file()
    assert out.stat().st_size > 1000


def test_plot_sample_figures(tmp_path: Path):
    snap = _synthetic_snapshot()
    picked = pick_layers_for_sample(snap, target=4)
    paths = plot_sample_figures(snap, picked_layers=picked, figures_dir=tmp_path / "figures")
    assert len(paths) == 4
    assert all(p.is_file() for p in paths)
