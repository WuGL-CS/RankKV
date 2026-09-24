"""Master table proxy columns must match headroom.json means (no hand-edit drift)."""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.paths import GOV_REPORTS, GOV_RUNS, QMSUM_REPORTS, QMSUM_RUNS  # noqa: E402
from scripts.build_gov_core_metrics import _mean  # noqa: E402
from scripts.build_n20_master_metrics_table import (  # noqa: E402
    GOV_JUDGE_RUNS,
    GOV_RANDOM,
    QMSUM_JUDGE_RUNS,
    QMSUM_RANDOM,
    RANDOM_STRAT,
    _load_run_rows,
    _metrics,
    _metrics_random_multiseed,
)

TOL = 1e-4


def _parse_ratio_cell(cell: str) -> float:
    return float(cell.split()[0].replace("−", "-"))


def _load_headroom(run_dir: Path) -> list[dict]:
    path = run_dir / "headroom.json"
    if not path.is_file():
        pytest.skip(f"missing headroom: {path}")
    return _load_run_rows(run_dir)


def _parse_master_row(md: str, label_substr: str) -> dict[str, float]:
    for line in md.splitlines():
        if not line.startswith("|") or label_substr not in line:
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        hdr_idx = None
        for hline in md.splitlines():
            if hline.startswith("| 方法"):
                headers = [h.strip() for h in hline.strip("|").split("|")]
                hdr_idx = headers
                break
        assert hdr_idx is not None
        out = {}
        for h, c in zip(hdr_idx, cells):
            if c in ("—", ""):
                continue
            if h.startswith("NativeScore"):
                out["ns"] = float(c.replace("−", "-"))
            elif h.startswith("FactRecall↑"):
                out["fr"] = float(c.replace("−", "-"))
            elif h.startswith("UnsupportedRate↓"):
                out["u"] = float(c.replace("−", "-"))
            elif h.startswith("FRI_global"):
                out["fri_g"] = float(c.replace("−", "-"))
            elif h == "ΔFRI":
                out["d_fri"] = float(c.replace("−", "-").replace("+", ""))
            elif h.startswith("NS回收比"):
                out["r_a"] = _parse_ratio_cell(c)
            elif h.startswith("FR回收比"):
                out["r_b"] = _parse_ratio_cell(c)
            elif h.startswith("忠实回收比"):
                out["r_u"] = _parse_ratio_cell(c)
            elif h.startswith("NDCG@B mean"):
                out["ndcg_mean"] = float(c.replace("−", "-"))
        return out
    raise AssertionError(f"row not found: {label_substr}")


def test_qmsum_v008_matches_headroom():
    from scripts.build_n20_master_metrics_table import QMSUM_ANCHOR_L512

    ver = "v008_qmsum_n20_hook_c1024_ndcg085_local512"
    anchor = _load_headroom(QMSUM_RUNS / QMSUM_ANCHOR_L512)
    rows = _load_headroom(QMSUM_RUNS / ver)
    m = _metrics(
        rows, "rankkv_dynamic_per_layer", ver, QMSUM_JUDGE_RUNS,
        with_tail_head=False, anchor_rows=anchor,
    )
    md = (QMSUM_REPORTS / "qmsum_n20_master_metrics_table.md").read_text(encoding="utf-8")
    row = _parse_master_row(md, "v008 · δ=0.85 · local=512")
    assert abs((m["ns"] or 0) - row["ns"]) < TOL
    assert abs((m["fr"] or 0) - row["fr"]) < TOL
    assert abs((m["u"] or 0) - row["u"]) < TOL
    assert abs((m["fri_g"] or 0) - row["fri_g"]) < TOL
    if m.get("r_a") is not None:
        assert abs(m["r_a"] - row["r_a"]) < TOL
        assert abs(m["r_b"] - row["r_b"]) < TOL
        assert abs(m["r_u"] - row["r_u"]) < TOL


def test_gov_v003_matches_headroom():
    from scripts.build_n20_master_metrics_table import GOV_ANCHOR_L512

    ver = "gov_v003_gov_report_n20_ndcg085_local512_hook_c1024"
    anchor = _load_headroom(GOV_RUNS / GOV_ANCHOR_L512)
    rows = _load_headroom(GOV_RUNS / ver)
    m = _metrics(
        rows, "rankkv_dynamic_per_layer", ver, GOV_JUDGE_RUNS, with_tail_head=False,
        judge_ver=ver, anchor_rows=anchor,
    )
    md = (GOV_REPORTS / "gov_n20_master_metrics_table.md").read_text(encoding="utf-8")
    row = _parse_master_row(md, "v003 · δ=0.85 · local=512")
    assert abs((m["ns"] or 0) - row["ns"]) < TOL
    assert abs((m["fr"] or 0) - row["fr"]) < TOL
    assert abs((m["u"] or 0) - row["u"]) < TOL
    assert abs((m["fri_g"] or 0) - row["fri_g"]) < TOL
    if m.get("r_a") is not None:
        assert abs(m["r_a"] - row["r_a"]) < TOL
        assert abs(m["r_b"] - row["r_b"]) < TOL
        assert abs(m["r_u"] - row["r_u"]) < TOL


def test_qmsum_v008_u_is_fullprefill_not_passage_slice():
    """Canonical U: full prefill decode grounding (v008 RankKV ≈ 0.227, not passage-only 0.235)."""
    ver = "v008_qmsum_n20_hook_c1024_ndcg085_local512"
    rows = _load_headroom(QMSUM_RUNS / ver)
    sub = [r for r in rows if r.get("strategy") == "rankkv_dynamic_per_layer"]
    u = _mean(sub, "UnsupportedRate_proxy")
    assert u is not None
    assert 0.22 < u < 0.23, f"expected fullprefill U≈0.227, got {u}"
    assert abs(u - 0.2270) < 1e-2


def test_qmsum_random_multiseed_matches_headroom():
    from scripts.build_n20_master_metrics_table import (
        QMSUM_ANCHOR_L512, RANDOM_MIN_SEEDS, _metrics_random_multiseed_bundle,
    )

    complete_dirs = [d for d in QMSUM_RANDOM[512] if (d / "headroom.json").is_file()]
    anchor = _load_headroom(QMSUM_RUNS / QMSUM_ANCHOR_L512)
    bundle = _metrics_random_multiseed_bundle(
        complete_dirs, QMSUM_JUDGE_RUNS, with_tail_head=False, anchor_rows=anchor,
    )
    assert bundle is not None
    m = bundle["mean"]
    assert m is not None
    md = (QMSUM_REPORTS / "qmsum_n20_master_metrics_table.md").read_text(encoding="utf-8")
    if bundle["n_seeds"] < RANDOM_MIN_SEEDS:
        assert f"{bundle['n_seeds']}/{RANDOM_MIN_SEEDS} seeds" in md
        return
    row = _parse_master_row(md, f"Random · {bundle['n_seeds']}-seed mean · local=512")
    assert abs((m["ns"] or 0) - row["ns"]) < TOL
    assert abs((m["fr"] or 0) - row["fr"]) < TOL
    assert abs((m["u"] or 0) - row["u"]) < TOL
    assert abs((m["fri_g"] or 0) - row["fri_g"]) < TOL
    if m.get("r_a") is not None:
        assert abs(m["r_a"] - row["r_a"]) < TOL
        assert abs(m["r_b"] - row["r_b"]) < TOL
        assert abs(m["r_u"] - row["r_u"]) < TOL


def test_qmsum_v008_global_ratios_from_headroom():
    """NS/FR/忠实回收比 = column-mean ratios vs anchor Full (not sample geomean)."""
    from scripts.build_n20_master_metrics_table import QMSUM_ANCHOR_L512

    ver = "v008_qmsum_n20_hook_c1024_ndcg085_local512"
    anchor = _load_headroom(QMSUM_RUNS / QMSUM_ANCHOR_L512)
    rows = _load_headroom(QMSUM_RUNS / ver)
    m = _metrics(
        rows, "rankkv_dynamic_per_layer", ver, QMSUM_JUDGE_RUNS,
        with_tail_head=False, anchor_rows=anchor,
    )
    md = (QMSUM_REPORTS / "qmsum_n20_master_metrics_table.md").read_text(encoding="utf-8")
    row = _parse_master_row(md, "v008 · δ=0.85 · local=512")
    assert m.get("r_a") is not None
    assert abs(m["r_a"] - row["r_a"]) < TOL
    assert abs(m["r_b"] - row["r_b"]) < TOL
    assert abs(m["r_u"] - row["r_u"]) < TOL
    full = [r for r in anchor if r.get("strategy") == "full_kv"]
    rk = [r for r in rows if r.get("strategy") == "rankkv_dynamic_per_layer"]
    assert abs(m["r_a"] - ((_mean(rk, "NativeScore") or 0) / (_mean(full, "NativeScore") or 1))) < TOL


def test_fri_global_matches_geomean_of_global_ratios():
    """FRI_global must equal geomean(NS回收比, FR回收比, 忠实回收比)."""
    import math

    from scripts.build_n20_master_metrics_table import QMSUM_ANCHOR_L512

    ver = "v008_qmsum_n20_hook_c1024_ndcg085_local512"
    anchor = _load_headroom(QMSUM_RUNS / QMSUM_ANCHOR_L512)
    rows = _load_headroom(QMSUM_RUNS / ver)
    m = _metrics(
        rows, "rankkv_dynamic_per_layer", ver, QMSUM_JUDGE_RUNS,
        with_tail_head=False, anchor_rows=anchor,
    )
    assert m["r_a"] is not None and m["r_b"] is not None and m["r_u"] is not None
    expected = (m["r_a"] * m["r_b"] * m["r_u"]) ** (1 / 3)
    assert abs((m["fri_g"] or 0) - expected) < TOL


def test_gov_random_matches_headroom():
    from scripts.build_n20_master_metrics_table import (
        GOV_ANCHOR_L512, RANDOM_MIN_SEEDS, _gov_random_seed_dirs, _metrics_random_multiseed_bundle,
    )

    complete_dirs = [d for d in _gov_random_seed_dirs(512) if (d / "headroom.json").is_file()]
    anchor = _load_headroom(GOV_RUNS / GOV_ANCHOR_L512)
    bundle = _metrics_random_multiseed_bundle(
        complete_dirs, GOV_JUDGE_RUNS, with_tail_head=False, anchor_rows=anchor,
    )
    assert bundle is not None
    m = bundle["mean"]
    md = (GOV_REPORTS / "gov_n20_master_metrics_table.md").read_text(encoding="utf-8")
    n = bundle["n_seeds"]
    if n < RANDOM_MIN_SEEDS:
        assert f"{n}/{RANDOM_MIN_SEEDS} seeds" in md
        return
    row = _parse_master_row(md, f"Random · {n}-seed mean · local=512")
    assert abs((m["ns"] or 0) - row["ns"]) < TOL
    assert abs((m["fr"] or 0) - row["fr"]) < TOL
    assert abs((m["u"] or 0) - row["u"]) < TOL
    assert abs((m["fri_g"] or 0) - row["fri_g"]) < TOL
    if m.get("r_a") is not None:
        assert abs(m["r_a"] - row["r_a"]) < TOL
        assert abs(m["r_b"] - row["r_b"]) < TOL
        assert abs(m["r_u"] - row["r_u"]) < TOL


def test_qmsum_l256_full_anchor_matches_v008_reppen():
    """L256 Full KV must use canonical v008 reppen-patched headroom (not per-δ run copy)."""
    rows = _load_headroom(QMSUM_RUNS / "v008_qmsum_n20_hook_c1024_ndcg085_local512")
    m_full = _metrics(
        rows, "full_kv", "v008_qmsum_n20_hook_c1024_ndcg085_local512", QMSUM_JUDGE_RUNS, with_tail_head=False,
    )
    md = (QMSUM_REPORTS / "qmsum_n20_master_metrics_table.md").read_text(encoding="utf-8")
    sec = md.split("## 表 B · QMSum n=20 · local=256", 1)[1].split("## 一眼扫", 1)[0]
    full_line = next(ln for ln in sec.splitlines() if "Full KV" in ln and ln.startswith("|"))
    cells = [c.strip() for c in full_line.strip("|").split("|")]
    ns_l256 = float(cells[1].replace("−", "-"))
    assert abs((m_full["ns"] or 0) - ns_l256) < TOL
    rep4 = cells[14].replace("−", "-")
    assert rep4 != "—"


def test_qmsum_l256_h2o_uses_local256_not_l512():
    """L256 H2O row must come from true local=256 headroom, not L512 anchor copy."""
    from scripts.build_n20_master_metrics_table import (
        QMSUM_ANCHOR_L512,
        QMSUM_H2O_ANCHOR_L256,
        _qmsum_full_anchor_rows,
    )

    full_rows = _qmsum_full_anchor_rows()
    h2o_rows = _load_headroom(QMSUM_RUNS / QMSUM_H2O_ANCHOR_L256)
    h2o_sub = [r for r in h2o_rows if r.get("strategy") == "h2o_dynamic_per_layer" and not r.get("error")]
    assert h2o_sub, "missing H2O L256 rows"
    assert {str(r.get("local_size")) for r in h2o_sub} == {"256"}

    m_h2o = _metrics(
        h2o_rows, "h2o_dynamic_per_layer", QMSUM_H2O_ANCHOR_L256, QMSUM_JUDGE_RUNS,
        with_tail_head=False, anchor_rows=full_rows,
    )
    wrong_l512 = _metrics(
        full_rows, "h2o_dynamic_per_layer", QMSUM_ANCHOR_L512, QMSUM_JUDGE_RUNS,
        with_tail_head=False, anchor_rows=full_rows,
    )
    assert (m_h2o["fr"] or 0) > (wrong_l512["fr"] or 0) + 0.02

    md = (QMSUM_REPORTS / "qmsum_n20_master_metrics_table.md").read_text(encoding="utf-8")
    row = _parse_master_row(md, "H2O · local=256")
    assert abs((m_h2o["fr"] or 0) - row["fr"]) < TOL
    assert abs((m_h2o["fri_g"] or 0) - row["fri_g"]) < TOL


def test_ndcg_aggregate_prefill_semantics_qmsum_v008():
    """NDCG@B = prefill-compression event (32-layer mean / sample), not all-events mean."""
    from scripts.build_n20_master_metrics_table import _ndcg_aggregate, _ndcg_prefill_per_sample

    ver = "v008_qmsum_n20_hook_c1024_ndcg085_local512"
    rows = _load_headroom(QMSUM_RUNS / ver)
    sub = [r for r in rows if r.get("strategy") == "rankkv_dynamic_per_layer"]
    prefill_vals = [_ndcg_prefill_per_sample(r) for r in sub]
    n_ok = sum(1 for v in prefill_vals if v is not None)
    assert n_ok >= 18, f"expected backfilled prefill NDCG on most samples, got {n_ok}/20"
    pe_mean, _, _ = _ndcg_aggregate(sub)
    assert pe_mean is not None
    assert 0.80 < pe_mean < 0.90, pe_mean
    md = (QMSUM_REPORTS / "qmsum_n20_master_metrics_table.md").read_text(encoding="utf-8")
    row = _parse_master_row(md, "v008 · δ=0.85 · local=512")
    assert row["ndcg_mean"] is not None
    assert abs(row["ndcg_mean"] - pe_mean) < TOL


def test_mu_inf_ndcg_uses_prefill_event_not_inflated_mean():
    """μ→∞ NDCG column = prefill-compression event (ndcg_prefill_event), not all-events mean.

    The all-events mean is ~0.999 (inflated by 1-token decode evictions under n_buffer=0);
    the prefill event is the budget-binding comparison vs RankKV (events=1) / H2O (=1.0).
    """
    from scripts.build_n20_master_metrics_table import MU_INF_STRAT, QMSUM_V2O, _ndcg_aggregate_mu_inf

    vrows = _load_run_rows(QMSUM_V2O[512])
    sub = [r for r in vrows if r.get("strategy") == MU_INF_STRAT]
    if not any(r.get("ndcg_prefill_event") not in (None, "") for r in sub):
        pytest.skip("μ→∞ run predates ndcg_prefill_event capture; re-run needed")
    pe_mean, _, _ = _ndcg_aggregate_mu_inf(sub)
    assert pe_mean is not None
    assert pe_mean < 0.999, "prefill-event NDCG must not equal the inflated all-events mean"
    all_mean = statistics.fmean(
        float(r["ndcg_mean_after_eviction"]) for r in sub if r.get("ndcg_mean_after_eviction")
    )
    assert pe_mean < all_mean, f"prefill-event {pe_mean} should be below all-events mean {all_mean}"
    md = (QMSUM_REPORTS / "qmsum_n20_master_metrics_table.md").read_text(encoding="utf-8")
    mu_line = next(ln for ln in md.splitlines() if "μ→∞ · local=512" in ln)
    headers = next(
        ln for ln in md.splitlines() if ln.startswith("| 方法") and "NDCG@B mean" in ln
    )
    hdr = [h.strip() for h in headers.strip("|").split("|")]
    cells = [c.strip() for c in mu_line.strip("|").split("|")]
    ndcg_idx = hdr.index("NDCG@B mean↑")
    table_ndcg = float(cells[ndcg_idx].replace("−", "-"))
    assert abs(table_ndcg - pe_mean) < TOL


def test_gov_v002_global_ratio_uses_anchor_full_reppen():
    """v002 run full_kv is often unstale raw ROUGE-L; global NS回收比 must pair vs anchor reppen Full."""
    from scripts.build_n20_master_metrics_table import GOV_ANCHOR_L512

    anchor = _load_headroom(GOV_RUNS / GOV_ANCHOR_L512)
    v002_rows = _load_headroom(GOV_RUNS / "gov_v002_gov_report_n20_ndcg090_local512_hook_c1024")
    m = _metrics(
        v002_rows, "rankkv_dynamic_per_layer", "gov_v002_gov_report_n20_ndcg090_local512_hook_c1024",
        GOV_JUDGE_RUNS, with_tail_head=False,
        run_dir=GOV_RUNS / "gov_v002_gov_report_n20_ndcg090_local512_hook_c1024",
        anchor_rows=anchor,
    )
    md = (GOV_REPORTS / "gov_n20_master_metrics_table.md").read_text(encoding="utf-8")
    row = _parse_master_row(md, "v002 · δ=0.90 · local=512")
    assert m.get("r_a") is not None
    assert m["r_a"] > 0.9, f"NS回收比 should be ~0.99 with anchor reppen Full, got {m['r_a']}"
    assert abs(m["r_a"] - row["r_a"]) < TOL
    assert m["fri_g"] > 0.95, f"FRI_global should be ~0.99, got {m['fri_g']}"
    assert abs(m["fri_g"] - row["fri_g"]) < TOL


def test_random_run_strategies_share_reppen_native_score_metric():
    """Per-run headroom must use reppen for full/h2o/random (no mixed bare ROUGE-L)."""
    from scripts.recompute_native_score_reppen import _master_run_specs

    seen_dirs: set[str] = set()
    failures: list[str] = []
    for run_dir, _strat, _dataset in _master_run_specs():
        key = str(run_dir)
        if key in seen_dirs:
            continue
        seen_dirs.add(key)
        rows = _load_run_rows(run_dir)
        if not rows:
            continue
        for strat in ("full_kv", "h2o_dynamic_per_layer", RANDOM_STRAT):
            sub = [r for r in rows if r.get("strategy") == strat and not r.get("error")]
            if len(sub) < 20:
                continue
            metrics = {r.get("NativeScore_metric") for r in sub}
            if metrics != {"rouge_l_f1_reppen_v1"}:
                failures.append(f"{run_dir.name}/{strat}: metrics={metrics}")
    assert not failures, "Mixed NativeScore_metric in master runs:\n" + "\n".join(failures)


def test_v008_delta_fri_uses_fri_global():
    """ΔFRI column must be FRI_global(RK) - FRI_global(H2O), not FRI_sample."""
    from scripts.build_n20_master_metrics_table import QMSUM_ANCHOR_L512

    anchor = _load_headroom(QMSUM_RUNS / QMSUM_ANCHOR_L512)
    ver = "v008_qmsum_n20_hook_c1024_ndcg085_local512"
    rows = _load_run_rows(QMSUM_RUNS / ver)
    m_h2o = _metrics(anchor, "h2o_dynamic_per_layer", QMSUM_ANCHOR_L512, QMSUM_JUDGE_RUNS, with_tail_head=False)
    m_rk = _metrics(
        rows, "rankkv_dynamic_per_layer", ver, QMSUM_JUDGE_RUNS,
        with_tail_head=False, anchor_rows=anchor,
    )
    expected = (m_rk["fri_g"] or 0) - (m_h2o["fri_g"] or 0)
    md = (QMSUM_REPORTS / "qmsum_n20_master_metrics_table.md").read_text(encoding="utf-8")
    row = _parse_master_row(md, "v008 · δ=0.85 · local=512")
    assert "d_fri" in row
    assert abs(row["d_fri"] - expected) < TOL


def test_random_mean_brackets_best_worst_on_fri_global():
    from scripts.build_n20_master_metrics_table import (
        QMSUM_ANCHOR_L512, QMSUM_RANDOM, _metrics_random_multiseed_bundle,
    )

    anchor = _load_headroom(QMSUM_RUNS / QMSUM_ANCHOR_L512)
    bundle = _metrics_random_multiseed_bundle(
        QMSUM_RANDOM[512], QMSUM_JUDGE_RUNS, with_tail_head=False, anchor_rows=anchor,
    )
    assert bundle is not None
    mean_g = bundle["mean"]["fri_g"]
    best_g = bundle["best"]["fri_g"]
    worst_g = bundle["worst"]["fri_g"]
    assert mean_g is not None and best_g is not None and worst_g is not None
    assert worst_g - TOL <= mean_g <= best_g + TOL, (worst_g, mean_g, best_g)


def test_random_run_all_strategies_reppen_metric():
    """Per-run headroom.csv must use reppen for full/h2o/random, not mixed bare ROUGE-L."""
    import csv

    p = QMSUM_RUNS / "random_qmsum_n20_local512_hook_c1024" / "headroom.csv"
    metrics = set()
    for r in csv.DictReader(p.open(encoding="utf-8")):
        metrics.add(r.get("NativeScore_metric"))
    assert metrics == {"rouge_l_f1_reppen_v1"}, metrics


def test_fri_global_never_above_one_when_worse_on_all_three_axes():
    """If method column means are all <= Full, FRI_global must be <= 1."""
    from scripts.build_n20_master_metrics_table import QMSUM_ANCHOR_L512

    anchor = _load_headroom(QMSUM_RUNS / QMSUM_ANCHOR_L512)
    m_full = _metrics(anchor, "full_kv", QMSUM_ANCHOR_L512, QMSUM_JUDGE_RUNS, with_tail_head=False)
    m_h2o = _metrics(anchor, "h2o_dynamic_per_layer", QMSUM_ANCHOR_L512, QMSUM_JUDGE_RUNS, with_tail_head=False)
    assert m_h2o["fri_g"] is not None
    if (
        (m_h2o["ns"] or 0) <= (m_full["ns"] or 0) + TOL
        and (m_h2o["fr"] or 0) <= (m_full["fr"] or 0) + TOL
        and (m_h2o["u"] or 0) >= (m_full["u"] or 0) - TOL
    ):
        assert m_h2o["fri_g"] <= 1.0 + TOL
