#!/usr/bin/env python3
"""Generate GovReport / QMSum n=20 master metrics tables (FRI_global canonical)."""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.paths import GOV_REPORTS, GOV_RUNS, QMSUM_REPORTS, QMSUM_RUNS  # noqa: E402
from scripts.build_gov_core_metrics import (  # noqa: E402
    _fmt,
    _judge_fri,
    _judge_mean,
    _load_judge,
    _mean,
    _proxy_fri_global,
    _proxy_global_ratios,
)

GLOBAL_RATIO_HEADERS = [
    "NS回收比↑ (vs Full, global)",
    "FR回收比↑ (vs Full, global)",
    "忠实回收比↑ (vs Full, global)",
]

RATIO_ARROW_TOL = 1e-4

NDCG_HEADERS = [
    "NDCG@B mean↑",
    "NDCG@B [min,max]",
]

REP4_HEADER = "Rep4↓"


def _read_headroom(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        o = json.loads(line)
        if "_headroom_meta" in o:
            continue
        rows.append(o)
    return rows


MU_INF_STRAT = "v2o_dynamic_per_layer"
RANDOM_STRAT = "random_dynamic_per_layer"
RANDOM_MIN_SEEDS = 10
RANDOM_SEEDS = list(range(42, 42 + RANDOM_MIN_SEEDS))  # 42–51


def _random_run_dir(dataset: str, local: int, seed: int) -> Path:
    suffix = "" if seed == 42 else f"_seed{seed}"
    if dataset == "qmsum":
        return QMSUM_RUNS / f"random_qmsum_n20_local{local}_hook_c1024{suffix}"
    return GOV_RUNS / f"random_gov_report_n20_local{local}_hook_c1024{suffix}"


def _discover_random_seed_dirs(local: int, *, dataset: str) -> list[Path]:
    """Complete random seed runs (20/20 random rows in headroom.json)."""
    out: list[Path] = []
    for seed in RANDOM_SEEDS:
        p = _random_run_dir(dataset, local, seed)
        if not (p / "headroom.json").is_file():
            continue
        n_rand = sum(
            1 for r in _read_headroom(p / "headroom.json")
            if r.get("strategy") == RANDOM_STRAT and not r.get("error")
        )
        if n_rand >= 20:
            out.append(p)
    return out


def _qmsum_random_seed_dirs(local: int) -> list[Path]:
    return _discover_random_seed_dirs(local, dataset="qmsum")


QMSUM_RANDOM = {
    512: _qmsum_random_seed_dirs(512) or [
        QMSUM_RUNS / "random_qmsum_n20_local512_hook_c1024",
        QMSUM_RUNS / "random_qmsum_n20_local512_hook_c1024_seed43",
        QMSUM_RUNS / "random_qmsum_n20_local512_hook_c1024_seed44",
        QMSUM_RUNS / "random_qmsum_n20_local512_hook_c1024_seed45",
    ],
    256: _qmsum_random_seed_dirs(256) or [
        QMSUM_RUNS / "random_qmsum_n20_local256_hook_c1024",
        QMSUM_RUNS / "random_qmsum_n20_local256_hook_c1024_seed43",
        QMSUM_RUNS / "random_qmsum_n20_local256_hook_c1024_seed44",
        QMSUM_RUNS / "random_qmsum_n20_local256_hook_c1024_seed45",
    ],
}

GOV_RANDOM = {
    512: GOV_RUNS / "random_gov_report_n20_local512_hook_c1024",
    1024: GOV_RUNS / "random_gov_report_n20_local1024_hook_c1024",
}


def _gov_random_seed_dirs(local: int) -> list[Path]:
    return _discover_random_seed_dirs(local, dataset="govreport")

GOV_JUDGE_RUNS = {
    "Qwen": "qwen_prefill_aligned_v2",
    "Gemini": "gemini31pro_yxai_prefill_v1",
}
QMSUM_JUDGE_RUNS = {
    "gpt-5.3": "gpt53_prefill_aligned_v3_full",
    "Qwen": "qwen_prefill_aligned_v2",
}

GOV_L512_RANKKV = [
    ("gov_v001_gov_report_n20_ndcg095_local512_hook_c1024", "RankKV v001 · δ=0.95 · local=512", ""),
    ("gov_v002_gov_report_n20_ndcg090_local512_hook_c1024", "RankKV v002 · δ=0.90 · local=512", "**"),
    ("gov_v003_gov_report_n20_ndcg085_local512_hook_c1024", "RankKV v003 · δ=0.85 · local=512", ""),
    ("gov_v004_gov_report_n20_ndcg080_local512_hook_c1024", "RankKV v004 · δ=0.80 · local=512", ""),
]
GOV_L1024_RANKKV = [
    ("gov_2v001_gov_report_n20_ndcg095_local1024_hook_c1024", "RankKV 2v001 · δ=0.95 · local=1024", ""),
    ("gov_2v002_gov_report_n20_ndcg090_local1024_hook_c1024", "RankKV 2v002 · δ=0.90 · local=1024", ""),
    ("gov_2v003_gov_report_n20_ndcg085_local1024_hook_c1024", "RankKV 2v003 · δ=0.85 · local=1024", "**"),
    ("gov_2v004_gov_report_n20_ndcg080_local1024_hook_c1024", "RankKV 2v004 · δ=0.80 · local=1024", ""),
]

QMSUM_L512_RANKKV = [
    ("v011_qmsum_n20_hook_c1024_ndcg095_local512", "RankKV v011 · δ=0.95 · local=512", ""),
    ("v005_qmsum_n20_hook_c1024_local512", "RankKV v005 · δ=0.90 · local=512", ""),
    ("v008_qmsum_n20_hook_c1024_ndcg085_local512", "RankKV v008 · δ=0.85 · local=512", "★"),
    ("v009_qmsum_n20_hook_c1024_ndcg08_local512", "RankKV v009 · δ=0.80 · local=512", ""),
]
QMSUM_L256_RANKKV = [
    ("v012_qmsum_n20_hook_c1024_ndcg095_local256", "RankKV v012 · δ=0.95 · local=256", ""),
    ("v007_qmsum_n20_hook_c1024", "RankKV v007 · δ=0.90 · local=256", ""),
    ("v010_qmsum_n20_hook_c1024_ndcg085", "RankKV v010 · δ=0.85 · local=256", ""),
    ("v006_qmsum_n20_hook_c1024_ndcg08", "RankKV v006 · δ=0.80 · local=256", ""),
]

GOV_V2O = {
    512: GOV_RUNS / "gov_v2o_gov_report_n20_local512_hook_c1024",
    1024: GOV_RUNS / "rankkv_mu_inf_gov_report_n20_local1024_hook_c1024",
}
QMSUM_V2O = {
    512: QMSUM_RUNS / "v2o_qmsum_n20_hook_c1024_local512",
    256: QMSUM_RUNS / "rankkv_mu_inf_qmsum_n20_hook_c1024_local256",
}

# Canonical merged headroom for Full/H2O anchor rows (reppen-patched; independent of δ grid order).
GOV_ANCHOR_L512 = "gov_v003_gov_report_n20_ndcg085_local512_hook_c1024"
GOV_ANCHOR_L1024 = "gov_2v003_gov_report_n20_ndcg085_local1024_hook_c1024"
QMSUM_ANCHOR_L512 = "v008_qmsum_n20_hook_c1024_ndcg085_local512"
QMSUM_ANCHOR_L256 = "v007_qmsum_n20_hook_c1024"
# True H2O @ local=256 (v007/v006 RankKV-only runs seeded L512 H2O by mistake).
QMSUM_H2O_ANCHOR_L256 = "random_qmsum_n20_local256_hook_c1024_seed43"


def _qmsum_full_anchor_rows() -> list[dict]:
    return _load_run_rows(QMSUM_RUNS / QMSUM_ANCHOR_L512)


def _qmsum_h2o_anchor_ver(local: int) -> str:
    if local == 512:
        return QMSUM_ANCHOR_L512
    if local == 256:
        return QMSUM_H2O_ANCHOR_L256
    raise ValueError(f"unsupported QMSum local axis: {local}")


def _assert_h2o_local(rows: list[dict], local: int, ver: str) -> None:
    sub = [r for r in rows if r.get("strategy") == "h2o_dynamic_per_layer" and not r.get("error")]
    if not sub:
        return
    locals_ = {str(r.get("local_size")) for r in sub}
    if locals_ != {str(local)}:
        raise ValueError(
            f"H2O local_size mismatch in {ver}: table axis L{local}, headroom has {sorted(locals_)}",
        )


def _load_run_rows(run_dir: Path) -> list[dict]:
    merged = run_dir / "headroom.json"
    if merged.is_file():
        return _read_headroom(merged)
    pass_dir = run_dir / "passes"
    if pass_dir.is_dir():
        rows: list[dict] = []
        for p in sorted(pass_dir.glob("headroom_*.json")):
            rows.extend(_read_headroom(p))
        return rows
        return []


def _extract_section(md: str, section_title: str) -> list[str] | None:
    lines = md.splitlines()
    start = next((i for i, ln in enumerate(lines) if ln.strip() == f"## {section_title}"), None)
    if start is None:
        return None
    end = len(lines)
    for j in range(start + 1, len(lines)):
        if lines[j].strip() == "---" or (lines[j].startswith("## ") and j > start):
            end = j
            break
    block = lines[start:end]
    if any("_pending runs_" in ln for ln in block):
        return None
    return block


def _num_cell(cell: str) -> float | None:
    s = cell.replace("**", "").replace("★", "").replace("−", "-").replace(",", "").strip()
    if not s or s == "—":
        return None
    s = s.split()[0]
    try:
        return float(s)
    except ValueError:
        return None


def _parse_table_row(section_md: str, label_substr: str, judges: list[str], *, gov: bool) -> dict[str, float | None] | None:
    header: list[str] | None = None
    for raw in section_md.splitlines():
        if not raw.startswith("|"):
            continue
        cells = [c.strip() for c in raw.strip().strip("|").split("|")]
        if cells and cells[0] == "方法":
            header = cells
            continue
        if header is None or label_substr not in cells[0]:
            continue
        idx = {h: i for i, h in enumerate(header)}

        def get(prefix: str) -> float | None:
            for h, i in idx.items():
                if h.startswith(prefix) and i < len(cells):
                    return _num_cell(cells[i])
            return None

        out: dict[str, float | None] = {
            "ns": get("NativeScore"),
            "fd": get("FactDensity"),
            "fr": get("FactRecall"),
            "u": get("UnsupportedRate"),
            "olen": get("OutputLength"),
            "r_a": get("NS回收比"),
            "r_b": get("FR回收比"),
            "r_u": get("忠实回收比"),
            "fri_g": get("FRI_global"),
        }
        if gov:
            pass  # Tail/Head not shown in master table (v4 diagnostic only)
        for j in judges:
            for prefix, key in (
                ("JudgeValid", f"jv_{j}"),
                ("JudgeFactRecall", f"jfr_{j}"),
                ("JudgeUnsupported", f"ju_{j}"),
                ("JudgeFRI", f"jfri_{j}"),
            ):
                for h, i in idx.items():
                    if h.startswith(prefix) and f"({j})" in h and i < len(cells):
                        out[key] = _num_cell(cells[i])
        return out
    return None


def _ndcg_prefill_per_sample(row: dict) -> float | None:
    """Prefill-compression event NDCG (32-layer mean) for one sample."""
    pe = row.get("ndcg_prefill_event")
    if pe not in (None, ""):
        return float(pe)
    ev = row.get("eviction_events")
    if ev not in (None, "") and int(ev) == 1:
        ae = row.get("ndcg_mean_after_eviction")
        if ae not in (None, ""):
            return float(ae)
    return None


def _ndcg_prefill_min_per_sample(row: dict) -> float | None:
    """Worst-layer NDCG at the prefill-compression event for one sample."""
    lo = row.get("ndcg_prefill_event_min")
    if lo not in (None, ""):
        return float(lo)
    ev = row.get("eviction_events")
    if ev not in (None, "") and int(ev) == 1:
        ae = row.get("ndcg_min_after_eviction")
        if ae not in (None, ""):
            return float(ae)
    return None


def _ndcg_aggregate(sub: list[dict]) -> tuple[float | None, float | None, float | None]:
    """Prefill-compression NDCG: 32-layer mean per sample, then mean across samples.

    Uses ``ndcg_prefill_event`` when logged; falls back to ``ndcg_mean_after_eviction``
    only when ``eviction_events==1`` (single budget-binding event). All-events mean
    mixes decode micro-evictions (~1.0 under n_buffer=0) and is **not** reported.
  """
    means: list[float] = []
    mins: list[float] = []
    for r in sub:
        m = _ndcg_prefill_per_sample(r)
        if m is not None:
            means.append(m)
            lo = _ndcg_prefill_min_per_sample(r)
            if lo is not None:
                mins.append(lo)
    if not means:
        return None, None, None
    return statistics.fmean(means), min(mins) if mins else None, max(means)


def _ndcg_aggregate_mu_inf(sub: list[dict]) -> tuple[float | None, float | None, float | None]:
    """Alias: μ→∞ uses the same prefill-event NDCG semantics as RankKV / Random."""
    return _ndcg_aggregate(sub)


def _ndcg_cells(m: dict[str, float | None]) -> list[str]:
    if m.get("ndcg_mean") is None:
        return ["—", "—"]
    lo, hi = m.get("ndcg_lo"), m.get("ndcg_hi")
    if lo is None or hi is None:
        return [_fmt(m["ndcg_mean"]), "—"]
    return [_fmt(m["ndcg_mean"]), f"[{_fmt(lo)}, {_fmt(hi)}]"]


def _rep4_cell(m: dict[str, float | None]) -> str:
    return _fmt(m.get("rep4"))


def _random_seed_from_dir(d: Path) -> int:
    m = re.search(r"_seed(\d+)$", d.name)
    return int(m.group(1)) if m else 42


def _aggregate_ndcg_multiseed(dicts: list[dict[str, float | None]]) -> tuple[float | None, float | None, float | None]:
    means = [float(d["ndcg_mean"]) for d in dicts if d.get("ndcg_mean") is not None]
    los = [float(d["ndcg_lo"]) for d in dicts if d.get("ndcg_lo") is not None]
    his = [float(d["ndcg_hi"]) for d in dicts if d.get("ndcg_hi") is not None]
    if not means:
        return None, None, None
    return statistics.fmean(means), min(los) if los else None, max(his) if his else None


def _insert_global_ratio_columns(section_lines: list[str]) -> list[str]:
    section_lines = _insert_ndcg_columns(section_lines)
    section_lines = _insert_rep4_column(section_lines)
    if any(ln.startswith("| 方法") and "NS回收比" in ln for ln in section_lines):
        return section_lines
    out: list[str] = []
    fri_idx: int | None = None
    for ln in section_lines:
        if ln.startswith("| 方法"):
            headers = [c.strip() for c in ln.strip().strip("|").split("|")]
            try:
                fri_idx = next(i for i, h in enumerate(headers) if h.startswith("FRI_global") or h == "ΔFRI")
            except StopIteration:
                return section_lines
            headers = headers[:fri_idx] + GLOBAL_RATIO_HEADERS + headers[fri_idx:]
            out.append("| " + " | ".join(headers) + " |")
            continue
        if ln.startswith("|---"):
            if out and out[-1].startswith("| 方法"):
                ncols = len(out[-1].strip().strip("|").split("|"))
                out.append("|" + "|".join(["---"] * ncols) + "|")
            else:
                out.append(ln)
            continue
        if ln.startswith("|") and fri_idx is not None and not ln.startswith("| 方法"):
            cells = [c.strip() for c in ln.strip().strip("|").split("|")]
            if len(cells) > fri_idx:
                cells = cells[:fri_idx] + ["—", "—", "—"] + cells[fri_idx:]
            out.append("| " + " | ".join(cells) + " |")
            continue
        out.append(ln)
    return out


def _insert_ndcg_columns(section_lines: list[str]) -> list[str]:
    if any(ln.startswith("| 方法") and "NDCG@B mean" in ln for ln in section_lines):
        return section_lines
    out: list[str] = []
    insert_idx: int | None = None
    for ln in section_lines:
        if ln.startswith("| 方法"):
            headers = [c.strip() for c in ln.strip().strip("|").split("|")]
            try:
                insert_idx = next(i for i, h in enumerate(headers) if h.startswith("NS回收比"))
            except StopIteration:
                try:
                    insert_idx = next(i for i, h in enumerate(headers) if h.startswith("FRI_global") or h == "ΔFRI")
                except StopIteration:
                    return section_lines
            headers = headers[:insert_idx] + NDCG_HEADERS + headers[insert_idx:]
            out.append("| " + " | ".join(headers) + " |")
            continue
        if ln.startswith("|---"):
            if out and out[-1].startswith("| 方法"):
                ncols = len(out[-1].strip().strip("|").split("|"))
                out.append("|" + "|".join(["---"] * ncols) + "|")
            else:
                out.append(ln)
            continue
        if ln.startswith("|") and insert_idx is not None and not ln.startswith("| 方法"):
            cells = [c.strip() for c in ln.strip().strip("|").split("|")]
            if len(cells) > insert_idx:
                cells = cells[:insert_idx] + ["—", "—"] + cells[insert_idx:]
            out.append("| " + " | ".join(cells) + " |")
            continue
        out.append(ln)
    return out


def _insert_rep4_column(section_lines: list[str]) -> list[str]:
    if any(ln.startswith("| 方法") and REP4_HEADER in ln for ln in section_lines):
        return section_lines
    out: list[str] = []
    insert_idx: int | None = None
    for ln in section_lines:
        if ln.startswith("| 方法"):
            headers = [c.strip() for c in ln.strip().strip("|").split("|")]
            try:
                insert_idx = next(i for i, h in enumerate(headers) if h.startswith("NS回收比"))
            except StopIteration:
                try:
                    insert_idx = next(i for i, h in enumerate(headers) if h.startswith("FRI_global") or h == "ΔFRI")
                except StopIteration:
                    return section_lines
            headers = headers[:insert_idx] + [REP4_HEADER] + headers[insert_idx:]
            out.append("| " + " | ".join(headers) + " |")
            continue
        if ln.startswith("|---"):
            if out and out[-1].startswith("| 方法"):
                ncols = len(out[-1].strip().strip("|").split("|"))
                out.append("|" + "|".join(["---"] * ncols) + "|")
            else:
                out.append(ln)
            continue
        if ln.startswith("|") and insert_idx is not None and not ln.startswith("| 方法"):
            cells = [c.strip() for c in ln.strip().strip("|").split("|")]
            if len(cells) > insert_idx:
                cells = cells[:insert_idx] + ["—"] + cells[insert_idx:]
            out.append("| " + " | ".join(cells) + " |")
            continue
        out.append(ln)
    return out


def _header_index(headers: list[str], prefix: str) -> int | None:
    for i, h in enumerate(headers):
        if h.startswith(prefix):
            return i
    return None


def _enrich_preserved_section_global_ratios(
    section_lines: list[str],
    *,
    local: int,
    anchor_ver: str,
    rankkv_rows: list[tuple[str, str, str]],
    runs_root: Path,
    random_dirs: list[Path] | None,
    v2o_dir: Path | None,
    full_anchor_ver: str | None = None,
    h2o_anchor_ver: str | None = None,
) -> list[str]:
    if not any(ln.startswith("| 方法") and "NS回收比" in ln for ln in section_lines):
        section_lines = _insert_global_ratio_columns(section_lines)
    full_ver = full_anchor_ver or anchor_ver
    h2o_ver = h2o_anchor_ver or anchor_ver
    full_anchor_rows = _load_run_rows(runs_root / full_ver)
    h2o_anchor_rows = (
        full_anchor_rows if h2o_ver == full_ver else _load_run_rows(runs_root / h2o_ver)
    )
    m_h2o_ref: dict[str, float | None] | None = None
    if full_anchor_rows and h2o_anchor_rows:
        fri_h2o = _fri_pairing_rows(full_anchor_rows, h2o_anchor_rows, "h2o_dynamic_per_layer")
        ra, rb, ru = _proxy_global_ratios(fri_h2o, "h2o_dynamic_per_layer")
        m_h2o_ref = {"r_a": ra, "r_b": rb, "r_u": ru}
    header_map: dict[str, int] = {}
    out: list[str] = []
    for ln in section_lines:
        if ln.startswith("| 方法"):
            headers = [c.strip() for c in ln.strip().strip("|").split("|")]
            header_map = {
                "ndcg_mean": _header_index(headers, "NDCG@B mean"),
                "ndcg_range": _header_index(headers, "NDCG@B [min"),
                "rep4": _header_index(headers, REP4_HEADER),
                "r_a": _header_index(headers, "NS回收比"),
                "r_b": _header_index(headers, "FR回收比"),
                "r_u": _header_index(headers, "忠实回收比"),
            }
            out.append(ln)
            continue
        if not ln.startswith("|") or ln.startswith("|---") or not header_map:
            out.append(ln)
            continue
        cells = [c.strip() for c in ln.strip().strip("|").split("|")]
        if not cells or cells[0] == "方法":
            out.append(ln)
            continue
        method = cells[0].replace("**", "").replace("★", "").strip()
        strat = None
        run_dir: Path | None = None
        row_kind = "rankkv"
        if "Random" in method and random_dirs:
            complete = [d for d in random_dirs if (d / "headroom.json").is_file()]
            m_rand = _metrics_random_multiseed(complete, {}, with_tail_head=False)
            if m_rand and header_map["ndcg_mean"] is not None:
                ndcg_cells = _ndcg_cells(m_rand)
                cells[header_map["ndcg_mean"]] = ndcg_cells[0]
                if header_map["ndcg_range"] is not None:
                    cells[header_map["ndcg_range"]] = ndcg_cells[1]
            if m_rand and header_map["r_a"] is not None:
                ratio_cells = _global_ratio_cells(m_rand, m_h2o_ref, row_kind="rankkv")
                cells[header_map["r_a"]] = ratio_cells[0]
                cells[header_map["r_b"]] = ratio_cells[1]
                cells[header_map["r_u"]] = ratio_cells[2]
            out.append("| " + " | ".join(cells) + " |")
            continue
        if method.startswith("Full KV"):
            comps = (1.0, 1.0, 1.0)
            ndcg_m = (1.0, 1.0, 1.0)
            row_kind = "full"
        elif method.startswith(f"H2O · local={local}"):
            run_dir = runs_root / h2o_ver
            strat = "h2o_dynamic_per_layer"
            fri_rows = _fri_pairing_rows(full_anchor_rows, h2o_anchor_rows, strat)
            comps = _proxy_global_ratios(fri_rows, strat)
            ndcg_m = _ndcg_aggregate([r for r in h2o_anchor_rows if r.get("strategy") == strat])
            if ndcg_m[0] is None:
                ndcg_m = (1.0, 1.0, 1.0)
            row_kind = "h2o"
        elif "μ→∞" in method and v2o_dir is not None:
            run_dir = v2o_dir
            strat = MU_INF_STRAT
            fri_rows = _fri_pairing_rows(full_anchor_rows, _load_run_rows(run_dir), strat)
            comps = _proxy_global_ratios(fri_rows, strat)
            ndcg_m = _ndcg_aggregate(
                [r for r in _load_run_rows(run_dir) if r.get("strategy") == strat],
            )
        else:
            comps = (None, None, None)
            ndcg_m = (None, None, None)
            for ver, label, _star in rankkv_rows:
                if label in method or label.split("·")[0].strip() in method:
                    run_dir = runs_root / ver
                    strat = "rankkv_dynamic_per_layer"
                    fri_rows = _fri_pairing_rows(full_anchor_rows, _load_run_rows(run_dir), strat)
                    comps = _proxy_global_ratios(fri_rows, strat)
                    ndcg_m = _ndcg_aggregate(
                        [r for r in _load_run_rows(run_dir) if r.get("strategy") == strat],
                    )
                    break
        if header_map["r_a"] is not None:
            m_ratio = {"r_a": comps[0], "r_b": comps[1], "r_u": comps[2]}
            ratio_cells = _global_ratio_cells(m_ratio, m_h2o_ref, row_kind=row_kind)
            cells[header_map["r_a"]] = ratio_cells[0]
            cells[header_map["r_b"]] = ratio_cells[1]
            cells[header_map["r_u"]] = ratio_cells[2]
        if header_map["ndcg_mean"] is not None and ndcg_m[0] is not None:
            ndcg_cells = _ndcg_cells({"ndcg_mean": ndcg_m[0], "ndcg_lo": ndcg_m[1], "ndcg_hi": ndcg_m[2]})
            cells[header_map["ndcg_mean"]] = ndcg_cells[0]
            if header_map["ndcg_range"] is not None:
                cells[header_map["ndcg_range"]] = ndcg_cells[1]
        out.append("| " + " | ".join(cells) + " |")
    return out


def _upsert_random_row(section_lines: list[str], random_row: str, random_label: str) -> list[str]:
    return _upsert_random_rows(section_lines, [random_row], random_label)


def _upsert_random_rows(section_lines: list[str], random_rows: list[str], random_label: str) -> list[str]:
    out: list[str] = []
    replaced = False
    for ln in section_lines:
        if ln.startswith("|") and "Random" in ln:
            if not replaced:
                out.extend(random_rows)
                replaced = True
            continue
        if not replaced and ln.startswith("|") and "μ→∞" in ln:
            out.extend(random_rows)
            replaced = True
        out.append(ln)
    if not replaced:
        final: list[str] = []
        for ln in out:
            if not replaced and ln.startswith("**扫一眼**"):
                final.extend(random_rows)
                replaced = True
            final.append(ln)
        return final if replaced else out + random_rows
    return out


def _gov_random_table_rows(
    bundle: dict,
    local: int,
    judges: list[str],
    *,
    m_full: dict,
    m_h2o: dict,
) -> list[str]:
    rows: list[str] = []
    n = bundle["n_seeds"]
    mean = bundle["mean"]
    if n >= RANDOM_MIN_SEEDS:
        rows.append(
            f"| **Random · {n}-seed mean · local={local}** | "
            + " | ".join(_gov_row_cells(mean, judges, ref_full=m_full, ref_h2o=m_h2o, row_kind="rankkv"))
            + " |"
        )
    else:
        rows.append(
            f"| _Random · {n}/{RANDOM_MIN_SEEDS} seeds（mean 待补齐）· local={local}_ | "
            + " | ".join(["—"] * (len(_gov_headers(judges)) - 1))
            + " |"
        )
    if n >= 2:
        rows.append(
            f"| Random · best seed={bundle['best_seed']} (FRI_global↑) | "
            + " | ".join(_gov_row_cells(bundle["best"], judges, ref_full=m_full, ref_h2o=m_h2o, row_kind="rankkv"))
            + " |"
        )
        rows.append(
            f"| Random · worst seed={bundle['worst_seed']} (FRI_global↓) | "
            + " | ".join(_gov_row_cells(bundle["worst"], judges, ref_full=m_full, ref_h2o=m_h2o, row_kind="rankkv"))
            + " |"
        )
    return rows


def _qmsum_random_table_rows(
    bundle: dict,
    local: int,
    judges: list[str],
    *,
    m_full: dict,
    m_h2o: dict,
) -> list[str]:
    rows: list[str] = []
    n = bundle["n_seeds"]
    mean = bundle["mean"]
    if n >= RANDOM_MIN_SEEDS:
        rows.append(
            f"| **Random · {n}-seed mean · local={local}** | "
            + " | ".join(_qmsum_row_cells(mean, judges, ref_full=m_full, ref_h2o=m_h2o, row_kind="rankkv"))
            + " |"
        )
    else:
        rows.append(
            f"| _Random · {n}/{RANDOM_MIN_SEEDS} seeds（mean 待补齐）· local={local}_ | "
            + " | ".join(["—"] * (len(_qmsum_headers(judges)) - 1))
            + " |"
        )
    if n >= 2:
        rows.append(
            f"| Random · best seed={bundle['best_seed']} (FRI_global↑) | "
            + " | ".join(_qmsum_row_cells(bundle["best"], judges, ref_full=m_full, ref_h2o=m_h2o, row_kind="rankkv"))
            + " |"
        )
        rows.append(
            f"| Random · worst seed={bundle['worst_seed']} (FRI_global↓) | "
            + " | ".join(_qmsum_row_cells(bundle["worst"], judges, ref_full=m_full, ref_h2o=m_h2o, row_kind="rankkv"))
            + " |"
        )
    return rows


def _fmean(vals: list[float]) -> float | None:
    return statistics.fmean(vals) if vals else None


def _aggregate_metric_dicts(dicts: list[dict[str, float | None]]) -> dict[str, float | None]:
    if not dicts:
        return {}
    keys = dicts[0].keys()
    out: dict[str, float | None] = {}
    for k in keys:
        vals = [float(d[k]) for d in dicts if d.get(k) is not None]
        out[k] = _fmean(vals) if vals else None
    return out


def _metrics_random_multiseed(
    seed_dirs: list[Path],
    judges: dict[str, str],
    *,
    with_tail_head: bool,
) -> dict[str, float | None] | None:
    """Mean proxy metrics across complete random seed runs (FRI paired per-seed Full)."""
    bundle = _metrics_random_multiseed_bundle(seed_dirs, judges, with_tail_head=with_tail_head)
    return bundle["mean"] if bundle else None


def _metrics_random_multiseed_bundle(
    seed_dirs: list[Path],
    judges: dict[str, str],
    *,
    with_tail_head: bool,
    anchor_rows: list[dict] | None = None,
) -> dict | None:
    per_seed: list[tuple[int, dict[str, float | None]]] = []
    anchor_full = (
        [r for r in anchor_rows if r.get("strategy") == "full_kv"]
        if anchor_rows
        else []
    )
    for d in seed_dirs:
        hp = d / "headroom.json"
        if not hp.is_file():
            continue
        seed_rows = _read_headroom(hp)
        random_sub = [
            r for r in seed_rows
            if r.get("strategy") == RANDOM_STRAT and not r.get("error")
        ]
        if len(random_sub) < 20:
            continue
        if anchor_full:
            combined = anchor_full + random_sub
        else:
            full_h2o = [r for r in seed_rows if r.get("strategy") in ("full_kv", "h2o_dynamic_per_layer")]
            combined = full_h2o + random_sub
        per_seed.append((
            _random_seed_from_dir(d),
            _metrics(
                combined, RANDOM_STRAT, d.name, judges,
                with_tail_head=with_tail_head, run_dir=d,
                anchor_rows=anchor_rows,
            ),
        ))
    if not per_seed:
        return None
    per_seed_dicts = [m for _, m in per_seed]
    mean = _aggregate_metric_dicts(per_seed_dicts)
    nm, nl, nh = _aggregate_ndcg_multiseed(per_seed_dicts)
    mean["ndcg_mean"], mean["ndcg_lo"], mean["ndcg_hi"] = nm, nl, nh

    def _fri_key(item: tuple[int, dict]) -> float:
        v = item[1].get("fri_g")
        return float(v) if v is not None else -1.0

    best_seed, best_m = max(per_seed, key=_fri_key)
    worst_seed, worst_m = min(per_seed, key=_fri_key)
    return {
        "mean": mean,
        "best": best_m,
        "worst": worst_m,
        "best_seed": best_seed,
        "worst_seed": worst_seed,
        "n_seeds": len(per_seed),
    }


def _fmt_delta(x: float | None) -> str:
    if x is None:
        return "—"
    return f"{x:+.4f}".replace("-", "−")


def _global_ratio_cell(
    val: float | None,
    ref_h2o_val: float | None,
    *,
    show_arrow: bool,
) -> str:
    if val is None:
        return "—"
    base = _fmt(val)
    if not show_arrow or ref_h2o_val is None:
        return base
    if abs(val - ref_h2o_val) <= RATIO_ARROW_TOL:
        return f"{base} —"
    if val > ref_h2o_val:
        return f"{base} ↑"
    return f"{base} ↓"


def _global_ratio_cells(
    m: dict[str, float | None],
    ref_h2o: dict[str, float | None] | None,
    *,
    row_kind: str,
) -> list[str]:
    show_arrow = row_kind not in ("full", "h2o")
    return [
        _global_ratio_cell(m.get("r_a"), ref_h2o.get("r_a") if ref_h2o else None, show_arrow=show_arrow),
        _global_ratio_cell(m.get("r_b"), ref_h2o.get("r_b") if ref_h2o else None, show_arrow=show_arrow),
        _global_ratio_cell(m.get("r_u"), ref_h2o.get("r_u") if ref_h2o else None, show_arrow=show_arrow),
    ]


def _fri_pairing_rows(
    anchor_rows: list[dict],
    method_rows: list[dict],
    strat: str,
) -> list[dict]:
    """Rows for global ratios / FRI_global: always pair method vs canonical anchor Full."""
    anchor_full = [r for r in anchor_rows if r.get("strategy") == "full_kv"]
    cur = [r for r in method_rows if r.get("strategy") == strat]
    if anchor_full and cur:
        return anchor_full + cur
    return method_rows


def _metrics(
    rows: list[dict],
    strat: str,
    ver: str,
    judges: dict[str, str],
    *,
    with_tail_head: bool,
    judge_ver: str | None = None,
    run_dir: Path | None = None,
    anchor_rows: list[dict] | None = None,
) -> dict[str, float | None]:
    sub = [r for r in rows if r.get("strategy") == strat]
    fri_rows = (
        _fri_pairing_rows(anchor_rows, rows, strat)
        if anchor_rows is not None and strat not in ("full_kv",)
        else rows
    )
    fri_g = _proxy_fri_global(fri_rows, strat)
    ra, rb, ru = _proxy_global_ratios(fri_rows, strat)
    ndcg_mean, ndcg_lo, ndcg_hi = _ndcg_aggregate(sub)
    if strat == "full_kv" and ra is None:
        ra, rb, ru = 1.0, 1.0, 1.0
    if strat == "full_kv" and ndcg_mean is None:
        ndcg_mean, ndcg_lo, ndcg_hi = 1.0, 1.0, 1.0
    if strat == "h2o_dynamic_per_layer" and ndcg_mean is None:
        ndcg_mean, ndcg_lo, ndcg_hi = 1.0, 1.0, 1.0
    if strat == MU_INF_STRAT:
        ndcg_mean, ndcg_lo, ndcg_hi = _ndcg_aggregate_mu_inf(sub)
    jver = judge_ver or ver
    out: dict[str, float | None] = {
        "ns": _mean(sub, "NativeScore"),
        "fd": _mean(sub, "FactDensity"),
        "fr": _mean(sub, "FactRecall_proxy"),
        "u": _mean(sub, "UnsupportedRate_proxy"),
        "olen": _mean(sub, "OutputLength"),
        "ndcg_mean": ndcg_mean,
        "ndcg_lo": ndcg_lo,
        "ndcg_hi": ndcg_hi,
        "rep4": _mean(sub, "Rep4"),
        "r_a": ra,
        "r_b": rb,
        "r_u": ru,
        "fri_g": fri_g,
    }
    if with_tail_head:
        out["tail"] = _mean(sub, "TailFactRecall_proxy")
        out["head"] = _mean(sub, "HeadFactRecall_proxy")
    for j, run_id in judges.items():
        out[f"jv_{j}"] = _judge_mean(jver, strat, run_id, "JudgeValid")
        out[f"jfr_{j}"] = _judge_mean(jver, strat, run_id, "JudgeFactRecall")
        out[f"ju_{j}"] = _judge_mean(jver, strat, run_id, "JudgeUnsupported")
        jr = _load_judge(jver, run_id)
        out[f"jfri_{j}"] = _judge_fri(rows, strat, jr)
    return out


def _gov_row_cells(
    m: dict[str, float | None],
    judges: list[str],
    *,
    ref_full: dict[str, float | None] | None,
    ref_h2o: dict[str, float | None] | None,
    row_kind: str,
) -> list[str]:
    if row_kind == "full":
        d_ns = d_fr = d_u = d_fri = None
    elif row_kind == "h2o":
        d_ns = (m["ns"] or 0) - (ref_full["ns"] or 0) if ref_full else None
        d_fr = (m["fr"] or 0) - (ref_full["fr"] or 0) if ref_full else None
        d_u = (m["u"] or 0) - (ref_full["u"] or 0) if ref_full else None
        d_fri = (m["fri_g"] or 0) - (ref_full["fri_g"] or 0) if ref_full and m["fri_g"] is not None else None
    else:
        d_ns = (m["ns"] or 0) - (ref_h2o["ns"] or 0) if ref_h2o else None
        d_fr = (m["fr"] or 0) - (ref_h2o["fr"] or 0) if ref_h2o else None
        d_u = (m["u"] or 0) - (ref_h2o["u"] or 0) if ref_h2o else None
        d_fri = (m["fri_g"] or 0) - (ref_h2o["fri_g"] or 0) if ref_h2o and m["fri_g"] is not None else None

    cells = [
        _fmt(m["ns"]),
        *[ _fmt(m.get(f"jv_{j}")) for j in judges ],
        _fmt(m["fd"]),
        _fmt(m["fr"]),
        *[ _fmt(m.get(f"jfr_{j}")) for j in judges ],
        _fmt(m["u"]),
        *[ _fmt(m.get(f"ju_{j}")) for j in judges ],
        _fmt(m["olen"]),
        *_ndcg_cells(m),
        _rep4_cell(m),
        *_global_ratio_cells(m, ref_h2o, row_kind=row_kind),
        _fmt_delta(d_fri),
        _fmt(m["fri_g"]),
        *[ _fmt(m.get(f"jfri_{j}")) for j in judges ],
        _fmt_delta(d_ns),
        _fmt_delta(d_fr),
        _fmt_delta(d_u),
    ]
    return cells


def _qmsum_row_cells(
    m: dict[str, float | None],
    judges: list[str],
    *,
    ref_full: dict[str, float | None] | None,
    ref_h2o: dict[str, float | None] | None,
    row_kind: str,
) -> list[str]:
    if row_kind == "full":
        d_ns = d_fr = d_u = d_fri = None
    elif row_kind == "h2o":
        d_ns = (m["ns"] or 0) - (ref_full["ns"] or 0) if ref_full else None
        d_fr = (m["fr"] or 0) - (ref_full["fr"] or 0) if ref_full else None
        d_u = (m["u"] or 0) - (ref_full["u"] or 0) if ref_full else None
        d_fri = (m["fri_g"] or 0) - (ref_full["fri_g"] or 0) if ref_full and m["fri_g"] is not None else None
    else:
        d_ns = (m["ns"] or 0) - (ref_h2o["ns"] or 0) if ref_h2o else None
        d_fr = (m["fr"] or 0) - (ref_h2o["fr"] or 0) if ref_h2o else None
        d_u = (m["u"] or 0) - (ref_h2o["u"] or 0) if ref_h2o else None
        d_fri = (m["fri_g"] or 0) - (ref_h2o["fri_g"] or 0) if ref_h2o and m["fri_g"] is not None else None

    return [
        _fmt(m["ns"]),
        *[ _fmt(m.get(f"jv_{j}")) for j in judges ],
        _fmt(m["fd"]),
        _fmt(m["fr"]),
        *[ _fmt(m.get(f"jfr_{j}")) for j in judges ],
        _fmt(m["u"]),
        *[ _fmt(m.get(f"ju_{j}")) for j in judges ],
        _fmt(m["olen"]),
        *_ndcg_cells(m),
        _rep4_cell(m),
        *_global_ratio_cells(m, ref_h2o, row_kind=row_kind),
        _fmt_delta(d_fri),
        _fmt(m["fri_g"]),
        *[ _fmt(m.get(f"jfri_{j}")) for j in judges ],
        _fmt_delta(d_ns),
        _fmt_delta(d_fr),
        _fmt_delta(d_u),
    ]


def _gov_headers(judges: list[str]) -> list[str]:
    h = ["方法", "NativeScore↑"]
    for j in judges:
        h.append(f"JudgeValid↑({j})")
    h.extend(["FactDensity↑", "FactRecall↑"])
    for j in judges:
        h.append(f"JudgeFactRecall↑({j})")
    h.extend(["UnsupportedRate↓"])
    for j in judges:
        h.append(f"JudgeUnsupported↓({j})")
    h.extend([
        "OutputLength",
        *NDCG_HEADERS,
        REP4_HEADER,
        *GLOBAL_RATIO_HEADERS,
        "ΔFRI",
        "FRI_global (canonical)↑",
    ])
    for j in judges:
        h.append(f"JudgeFRI (sample)↑({j})")
    h.extend(["ΔNativeScore", "ΔFactRecall", "ΔUnsupportedRate"])
    return h


def _qmsum_headers(judges: list[str]) -> list[str]:
    h = ["方法", "NativeScore↑"]
    for j in judges:
        h.append(f"JudgeValid↑({j})")
    h.extend(["FactDensity↑", "FactRecall↑"])
    for j in judges:
        h.append(f"JudgeFactRecall↑({j})")
    h.extend(["UnsupportedRate↓"])
    for j in judges:
        h.append(f"JudgeUnsupported↓({j})")
    h.extend([
        "OutputLength",
        *NDCG_HEADERS,
        REP4_HEADER,
        *GLOBAL_RATIO_HEADERS,
        "ΔFRI",
        "FRI_global (canonical)↑",
    ])
    for j in judges:
        h.append(f"JudgeFRI (sample)↑({j})")
    h.extend(["ΔNativeScore", "ΔFactRecall", "ΔUnsupportedRate"])
    return h


def _gov_table_block(
    title: str,
    local: int,
    anchor_ver: str,
    rankkv_rows: list[tuple[str, str, str]],
    judges: list[str],
    *,
    judge_note: str,
    judge_anchor_ver: str | None,
    random_seed_dirs: list[Path] | None,
    v2o_dir: Path | None,
    glance: str,
    preserved_md: str | None = None,
) -> list[str]:
    anchor_rows = _load_run_rows(GOV_RUNS / anchor_ver)
    if not anchor_rows and preserved_md:
        sec = _extract_section(preserved_md, title)
        if sec:
            sec = _insert_global_ratio_columns(sec)
            sec = _enrich_preserved_section_global_ratios(
                sec,
                local=local,
                anchor_ver=anchor_ver,
                rankkv_rows=rankkv_rows,
                runs_root=GOV_RUNS,
                random_dirs=random_seed_dirs,
                v2o_dir=v2o_dir,
            )
            if random_seed_dirs:
                section_md = "\n".join(sec)
                m_full = _parse_table_row(section_md, "Full KV", judges, gov=True)
                m_h2o = _parse_table_row(section_md, f"H2O · local={local}", judges, gov=True)
                complete_dirs: list[Path] = []
                for d in random_seed_dirs:
                    hp = d / "headroom.json"
                    if not hp.is_file():
                        continue
                    n_rand = sum(
                        1 for r in _read_headroom(hp)
                        if r.get("strategy") == RANDOM_STRAT and not r.get("error")
                    )
                    if n_rand >= 20:
                        complete_dirs.append(d)
                m_rand = _metrics_random_multiseed_bundle(
                    complete_dirs, GOV_JUDGE_RUNS, with_tail_head=False,
                )
                if m_full and m_h2o and m_rand:
                    random_rows = _gov_random_table_rows(
                        m_rand, local, judges, m_full=m_full, m_h2o=m_h2o,
                    )
                    sec = _upsert_random_rows(sec, random_rows, "Random ·")
            return sec
    if not anchor_rows:
        return [f"## {title}", "", "_pending runs_", ""]

    m_full = _metrics(
        anchor_rows, "full_kv", anchor_ver, GOV_JUDGE_RUNS, with_tail_head=False,
        judge_ver=judge_anchor_ver, run_dir=GOV_RUNS / anchor_ver,
    )
    m_h2o = _metrics(
        anchor_rows, "h2o_dynamic_per_layer", anchor_ver, GOV_JUDGE_RUNS, with_tail_head=False,
        judge_ver=judge_anchor_ver, run_dir=GOV_RUNS / anchor_ver,
    )

    h2o_note = (
        f"*Δ 列：H2O 行 = −Full；RankKV 行 = −H2O L{local}"
        f"（H2O：NativeScore={_fmt(m_h2o['ns'])}, FactRecall={_fmt(m_h2o['fr'])}, "
        f"UnsupportedRate={_fmt(m_h2o['u'])}, FRI_global={_fmt(m_h2o['fri_g'])}）*"
    )
    hdr = _gov_headers(judges)
    lines = [f"## {title}", "", judge_note + h2o_note, "", "| " + " | ".join(hdr) + " |", "|" + "|".join(["---"] * len(hdr)) + "|"]

    lines.append("| **Full KV**（锚） | " + " | ".join(_gov_row_cells(m_full, judges, ref_full=None, ref_h2o=None, row_kind="full")) + " |")
    lines.append(f"| **H2O · local={local}** | " + " | ".join(_gov_row_cells(m_h2o, judges, ref_full=m_full, ref_h2o=None, row_kind="h2o")) + " |")

    for ver, label, bold in rankkv_rows:
        rows = _load_run_rows(GOV_RUNS / ver)
        if not rows:
            continue
        jver = ver if "v003_gov_report" in ver else None
        m_rk = _metrics(
            rows, "rankkv_dynamic_per_layer", ver, GOV_JUDGE_RUNS, with_tail_head=False,
            judge_ver=jver, run_dir=GOV_RUNS / ver, anchor_rows=anchor_rows,
        )
        ref_h2o = m_h2o
        if jver:
            ref_h2o = _metrics(
                rows, "h2o_dynamic_per_layer", ver, GOV_JUDGE_RUNS, with_tail_head=False,
                judge_ver=jver, run_dir=GOV_RUNS / ver, anchor_rows=anchor_rows,
            )
        star = bold
        disp = f"{star}{label}{star}" if star else label
        lines.append(f"| {disp} | " + " | ".join(_gov_row_cells(m_rk, judges, ref_full=m_full, ref_h2o=ref_h2o, row_kind="rankkv")) + " |")

    if random_seed_dirs:
        complete_dirs: list[Path] = []
        for d in random_seed_dirs:
            hp = d / "headroom.json"
            if not hp.is_file():
                continue
            n_rand = sum(
                1 for r in _read_headroom(hp)
                if r.get("strategy") == RANDOM_STRAT and not r.get("error")
            )
            if n_rand >= 20:
                complete_dirs.append(d)
        m_rand = _metrics_random_multiseed_bundle(
            complete_dirs, GOV_JUDGE_RUNS, with_tail_head=False, anchor_rows=anchor_rows,
        )
        if m_rand:
            lines.extend(_gov_random_table_rows(
                m_rand, local, judges, m_full=m_full, m_h2o=m_h2o,
            ))

    if v2o_dir and (v2o_dir / "headroom.json").is_file():
        vrows = _read_headroom(v2o_dir / "headroom.json")
        anchor_full = [r for r in anchor_rows if r.get("strategy") == "full_kv"]
        mu_rows = anchor_full + [r for r in vrows if r.get("strategy") == MU_INF_STRAT]
        m_mu = _metrics(
            mu_rows, MU_INF_STRAT, v2o_dir.name, GOV_JUDGE_RUNS, with_tail_head=False,
            run_dir=v2o_dir, anchor_rows=anchor_rows,
        )
        lines.append(
            f"| **RankKV · μ→∞ · local={local}** | "
            + " | ".join(_gov_row_cells(m_mu, judges, ref_full=m_full, ref_h2o=m_h2o, row_kind="rankkv"))
            + " |"
        )

    lines.extend(["", f"**扫一眼**：{glance}", ""])
    return lines


def _qmsum_table_block(
    title: str,
    local: int,
    anchor_ver: str,
    rankkv_rows: list[tuple[str, str, str]],
    judges: list[str],
    *,
    h2o_note_prefix: str,
    random_seed_dirs: list[Path] | None,
    v2o_dir: Path | None,
    glance: str,
    preserved_md: str | None = None,
) -> list[str]:
    anchor_rows = _load_run_rows(QMSUM_RUNS / anchor_ver)
    if not anchor_rows and preserved_md:
        sec = _extract_section(preserved_md, title)
        if sec:
            sec = _insert_global_ratio_columns(sec)
            sec = _enrich_preserved_section_global_ratios(
                sec,
                local=local,
                anchor_ver=anchor_ver,
                full_anchor_ver=QMSUM_ANCHOR_L512,
                h2o_anchor_ver=_qmsum_h2o_anchor_ver(local),
                rankkv_rows=rankkv_rows,
                runs_root=QMSUM_RUNS,
                random_dirs=random_seed_dirs,
                v2o_dir=v2o_dir,
            )
            if random_seed_dirs:
                section_md = "\n".join(sec)
                m_full = _parse_table_row(section_md, "Full KV", judges, gov=False)
                m_h2o = _parse_table_row(section_md, f"H2O · local={local}", judges, gov=False)
                complete_dirs: list[Path] = []
                for d in random_seed_dirs:
                    hp = d / "headroom.json"
                    if not hp.is_file():
                        continue
                    n_rand = sum(
                        1 for r in _read_headroom(hp)
                        if r.get("strategy") == RANDOM_STRAT and not r.get("error")
                    )
                    if n_rand >= 20:
                        complete_dirs.append(d)
                m_rand = _metrics_random_multiseed_bundle(
                    complete_dirs, QMSUM_JUDGE_RUNS, with_tail_head=False,
                )
                if m_full and m_h2o and m_rand:
                    random_rows = _qmsum_random_table_rows(
                        m_rand, local, judges, m_full=m_full, m_h2o=m_h2o,
                    )
                    sec = _upsert_random_rows(sec, random_rows, "Random ·")
            return sec
    if not anchor_rows:
        return [f"## {title}", "", "_pending runs_", ""]

    full_anchor_rows = _qmsum_full_anchor_rows()
    h2o_ver = _qmsum_h2o_anchor_ver(local)
    h2o_rows = _load_run_rows(QMSUM_RUNS / h2o_ver)
    _assert_h2o_local(h2o_rows, local, h2o_ver)

    m_full = _metrics(
        full_anchor_rows, "full_kv", QMSUM_ANCHOR_L512, QMSUM_JUDGE_RUNS, with_tail_head=False,
        run_dir=QMSUM_RUNS / QMSUM_ANCHOR_L512,
    )
    m_h2o = _metrics(
        h2o_rows, "h2o_dynamic_per_layer", h2o_ver, QMSUM_JUDGE_RUNS, with_tail_head=False,
        run_dir=QMSUM_RUNS / h2o_ver, anchor_rows=full_anchor_rows,
    )

    h2o_note = (
        f"{h2o_note_prefix}\n"
        f"*Δ 列：H2O 行 = −Full；RankKV 行 = −H2O L{local}"
        f"（H2O：NativeScore={_fmt(m_h2o['ns'])}, FactRecall={_fmt(m_h2o['fr'])}, "
        f"UnsupportedRate={_fmt(m_h2o['u'])}, FRI_global={_fmt(m_h2o['fri_g'])}）*"
    )
    hdr = _qmsum_headers(judges)
    lines = [f"## {title}", "", h2o_note, "", "| " + " | ".join(hdr) + " |", "|" + "|".join(["---"] * len(hdr)) + "|"]

    lines.append("| **Full KV**（锚） | " + " | ".join(_qmsum_row_cells(m_full, judges, ref_full=None, ref_h2o=None, row_kind="full")) + " |")
    lines.append(f"| **H2O · local={local}** | " + " | ".join(_qmsum_row_cells(m_h2o, judges, ref_full=m_full, ref_h2o=None, row_kind="h2o")) + " |")

    for ver, label, star in rankkv_rows:
        rows = _load_run_rows(QMSUM_RUNS / ver)
        if not rows:
            continue
        m_rk = _metrics(
            rows, "rankkv_dynamic_per_layer", ver, QMSUM_JUDGE_RUNS, with_tail_head=False,
            run_dir=QMSUM_RUNS / ver, anchor_rows=full_anchor_rows,
        )
        suffix = f" {star}" if star else ""
        lines.append(f"| {label}{suffix} | " + " | ".join(_qmsum_row_cells(m_rk, judges, ref_full=m_full, ref_h2o=m_h2o, row_kind="rankkv")) + " |")

    if random_seed_dirs:
        complete_dirs: list[Path] = []
        for d in random_seed_dirs:
            hp = d / "headroom.json"
            if not hp.is_file():
                continue
            n_rand = sum(
                1 for r in _read_headroom(hp)
                if r.get("strategy") == RANDOM_STRAT and not r.get("error")
            )
            if n_rand >= 20:
                complete_dirs.append(d)
        m_rand = _metrics_random_multiseed_bundle(
            complete_dirs, QMSUM_JUDGE_RUNS, with_tail_head=False, anchor_rows=full_anchor_rows,
        )
        if m_rand:
            lines.extend(_qmsum_random_table_rows(
                m_rand, local, judges, m_full=m_full, m_h2o=m_h2o,
            ))

    if v2o_dir and (v2o_dir / "headroom.json").is_file():
        vrows = _read_headroom(v2o_dir / "headroom.json")
        anchor_full = [r for r in anchor_rows if r.get("strategy") == "full_kv"]
        mu_rows = anchor_full + [r for r in vrows if r.get("strategy") == MU_INF_STRAT]
        m_mu = _metrics(
            mu_rows, MU_INF_STRAT, v2o_dir.name, QMSUM_JUDGE_RUNS, with_tail_head=False,
            run_dir=v2o_dir, anchor_rows=full_anchor_rows,
        )
        lines.append(
            f"| **RankKV · μ→∞ · local={local}** | "
            + " | ".join(_qmsum_row_cells(m_mu, judges, ref_full=m_full, ref_h2o=m_h2o, row_kind="rankkv"))
            + " |"
        )

    lines.extend(["", f"**扫一眼**：{glance}", ""])
    return lines


def _flatten_parts(parts: list) -> list[str]:
    out: list[str] = []
    for p in parts:
        if isinstance(p, list):
            out.extend(p)
        else:
            out.append(p)
    return out


def build_gov_master() -> str:
    judges = list(GOV_JUDGE_RUNS.keys())
    preserved_path = GOV_REPORTS / "gov_n20_master_metrics_table.md"
    preserved_md = preserved_path.read_text(encoding="utf-8") if preserved_path.is_file() else None
    parts = [
        "# GovReport 综合主表 — 双轴模板（v2）+ n=20 实例",
        "",
        "> **目标**：按 **local 轴拆成两张表**；Full / 各轴 H2O 各写一次；RankKV 只写绝对值 + 对匹配 H2O 的 Δ。",
        "> 协议：`rankkv_ab_v4` | n=20 | max_new_tokens=1024 | Tail/Head v4 仅 headroom/tidy，**主表不展示**",
        "> **FRI_global** = 列均值之比合成的全局 FRI（**canonical**，ΔFRI 基于此）；= geomean(NS回收比, FR回收比, 忠实回收比)",
        "> **NS/FR/忠实回收比** = 各 proxy 列均值相对 Full 的全局比值；RankKV / Random / μ→∞ 行在数值后标 **↑/↓**（相对同轴 H2O）",
        "> **JFRI** = Judge FRI（sample 级）",
        "> **NativeScore** = `rouge_l_f1_reppen_v1`（单参考 ROUGE-L + rep4 退化惩罚，τ=0.3）；**Rep4↓** = 4-gram 重复率（越高越退化）",
        "> **A 轴冻结（2026-06-16）**：`rouge_l_f1_reppen_v1` 取代裸 ROUGE-L；主表 NativeScore / 回收比 / FRI_global 已按 penalized 值重算",
        "> **NDCG@B** = sample 级 **prefill 压缩事件**的 attention-NDCG（32 层均值 / sample，再跨 sample 均值）；`[min,max]` 为同 run spread（Random 多 seed 为 seed-mean spread）",
        "> **NDCG 损失** = 1 − NDCG@B mean（锚 Full/H2O=1.0；H2O 按 top-attention ideal set 解析为 1.0）",
        "> **不用 all-events 均值**：`n_buffer=0` 下 decode 微驱逐（每次 1 token）会把 ``ndcg_mean_after_eviction`` 抬到 ≈1.0，掩盖 prefill 的真实 attention 牺牲",
        "> **RankKV δ** 为算法下界；Random / μ→∞ 无约束，需对照 NDCG 再读 FRI",
        "> **Random 行**：**≥10 seeds**（42–51）取 mean + 按 **FRI_global** 最高/最低 seed 各一行；不足 10 时 mean 行显示「待补齐」",
        "",
        "---",
        "",
        _gov_table_block(
            "表 A · GovReport n=20 · local=512",
            512,
            GOV_ANCHOR_L512,
            GOV_L512_RANKKV,
            judges,
            judge_note="*Judge：Qwen=`qwen_prefill_aligned_v2`，Gemini=`gemini31pro_yxai_prefill_v1`（仅 v003 有 judge 落盘）*\n",
            judge_anchor_ver="gov_v003_gov_report_n20_ndcg085_local512_hook_c1024",
            random_seed_dirs=_gov_random_seed_dirs(512),
            v2o_dir=GOV_V2O[512],
            glance="H2O ΔFactRecall = −0.027（B-gap NO-GO）；RankKV 4/4 ΔFRI>0；Random 10-seed mean FRI **0.927** ΔFRI **+0.014** vs H2O；NDCG Random **0.659**（RankKV δ 行待 GPU）。",
            preserved_md=preserved_md,
        ),
        "---",
        "",
        _gov_table_block(
            "表 B · GovReport n=20 · local=1024",
            1024,
            GOV_ANCHOR_L1024,
            GOV_L1024_RANKKV,
            judges,
            judge_note="*本轴暂无 judge 落盘（填 —）*\n",
            judge_anchor_ver=None,
            random_seed_dirs=_gov_random_seed_dirs(1024),
            v2o_dir=GOV_V2O[1024],
            glance="L1024 轴 4/4 ΔFRI(global)>0；轴内最佳 2v003；Random mean FRI **0.945** ΔFRI **+0.011**；RankKV δ 行 NDCG 待 GPU。",
            preserved_md=preserved_md,
        ),
        "## 一眼扫结论（n=20 Gov）",
        "",
        "| 问题 | 答案 |",
        "|------|------|",
        "| B-gap 成立？ | L512/L1024 gate NO-GO，方向有肉损 |",
        "| RankKV 回收？ | 两轴 8/8 ΔFRI(global)>0 |",
        "| 主报配置？ | 论文主行 **v003** L512；消融 v002 / 2v003 |",
        "| vs QMSum | 方向一致；Gov ΔFRI(global) 约为 QMSum v008 的 ~30% |",
        "| Random 10-seed | L512 mean FRI **0.927** ΔFRI **+0.014**；L1024 **0.945** / **+0.011** | 证明 headroom，弱战场下幅度小于 QMSum |",
        "",
        "## 附录索引",
        "",
        "- [core_metrics_gov_grid.md](core_metrics_gov_grid.md)",
        "- [qmsum_n20_master_metrics_table.md](../../qmsum/reports/qmsum_n20_master_metrics_table.md)",
        "",
    ]
    return "\n".join(_flatten_parts(parts))


def build_qmsum_master() -> str:
    judges = list(QMSUM_JUDGE_RUNS.keys())
    preserved_path = QMSUM_REPORTS / "qmsum_n20_master_metrics_table.md"
    preserved_md = preserved_path.read_text(encoding="utf-8") if preserved_path.is_file() else None
    parts = [
        "# QMSum 综合主表 — 双轴模板（v2）+ n=20 实例",
        "",
        "> canonical **v008 · δ=0.85 · local=512**",
        "> 协议：proxy `rankkv_ab_v3_proxy_rerun_ns_u_fullprompt` | n=20 | max_new_tokens=1024",
        "> Judge：gpt-5.3=`gpt53_prefill_aligned_v3_full`，Qwen=`qwen_prefill_aligned_v2`",
        "> **FRI_global** = 列均值之比合成的全局 FRI（**canonical**，ΔFRI 基于此）；= geomean(NS回收比, FR回收比, 忠实回收比)",
        "> **NS/FR/忠实回收比** = 各 proxy 列均值相对 Full 的全局比值；RankKV / Random / μ→∞ 行在数值后标 **↑/↓**（相对同轴 H2O）",
        "> **JFRI** = Judge FRI（sample 级）",
        "> **NativeScore** = `rouge_l_f1_reppen_v1`（单参考 ROUGE-L + rep4 退化惩罚，τ=0.3）；**Rep4↓** = 4-gram 重复率（越高越退化）",
        "> **A 轴冻结（2026-06-16）**：`rouge_l_f1_reppen_v1` 取代裸 ROUGE-L；主表 NativeScore / 回收比 / FRI_global 已按 penalized 值重算",
        "> **NDCG@B** = sample 级 **prefill 压缩事件**的 attention-NDCG（32 层均值 / sample，再跨 sample 均值）；`[min,max]` 为同 run spread（Random 多 seed 为 seed-mean spread）",
        "> **NDCG 损失** = 1 − NDCG@B mean（锚 Full/H2O=1.0；H2O 按 top-attention ideal set 解析为 1.0）",
        "> **不用 all-events 均值**：`n_buffer=0` 下 decode 微驱逐（每次 1 token）会把 ``ndcg_mean_after_eviction`` 抬到 ≈1.0，掩盖 prefill 的真实 attention 牺牲",
        "> **RankKV δ** 为算法下界；Random / μ→∞ 无约束，需对照 NDCG 再读 FRI",
        "> **Random 行**：**≥10 seeds**（42–51）取 mean + 按 **FRI_global** 最高/最低 seed 各一行；不足 10 时 mean 行显示「待补齐」",
        "> **U 口径**：`UnsupportedRate_proxy` grounding = **full prefill decode**（`prefill_grounding_text`；与模型初始输入 token 一致）",
        "",
        "---",
        "",
        _qmsum_table_block(
            "表 A · QMSum n=20 · local=512",
            512,
            QMSUM_ANCHOR_L512,
            QMSUM_L512_RANKKV,
            judges,
            h2o_note_prefix="*H2O 仅 `local_size` 一套；δ 只标注在 RankKV 行*",
            random_seed_dirs=QMSUM_RANDOM[512],
            v2o_dir=QMSUM_V2O[512],
            glance="B-gap PASS；v008 ΔFRI(global) 见表；NDCG(prefill) RankKV **0.851** vs Random **0.660**；FRI_global RankKV>Random>H2O。",
            preserved_md=preserved_md,
        ),
        "---",
        "",
        _qmsum_table_block(
            "表 B · QMSum n=20 · local=256",
            256,
            QMSUM_ANCHOR_L256,
            QMSUM_L256_RANKKV,
            judges,
            h2o_note_prefix=(
                "*H2O 仅 `local_size=256` 一套；"
                f"headroom=`{QMSUM_H2O_ANCHOR_L256}`（非 v007 内误贴的 L512 H2O）*"
            ),
            random_seed_dirs=QMSUM_RANDOM[256],
            v2o_dir=QMSUM_V2O[256],
            glance="L256 轴 RankKV 4/4 ΔFRI(global)>0；NDCG(prefill) RankKV v010 **0.851** vs Random **0.668**。",
            preserved_md=preserved_md,
        ),
        "## 一眼扫结论（n=20 QMSum）",
        "",
        "| 问题 | 答案 |",
        "|------|------|",
        "| B-gap 成立？ | L512 **PASS**；L256 边际 |",
        "| RankKV 回收？ | L512 见表内 v008 ΔFRI 列（FRI_global） |",
        "| 主报配置？ | **v008 · δ=0.85 · local=512** |",
        "| vs Gov v003 | 方向一致；QMSum ΔFRI(global) ≈ Gov 的 3–4× |",
        "",
        "## 附录索引",
        "",
        "- [fri_proxy_summary_v005_v010.md](fri_proxy_summary_v005_v010.md)",
        "- [gov_n20_master_metrics_table.md](../../govreport/reports/gov_n20_master_metrics_table.md)",
        "",
    ]
    return "\n".join(_flatten_parts(parts))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["gov", "qmsum", "all"], default="all")
    args = ap.parse_args()

    if args.dataset in ("gov", "all"):
        path = GOV_REPORTS / "gov_n20_master_metrics_table.md"
        path.write_text(build_gov_master(), encoding="utf-8")
        print(f"wrote {path}")

    if args.dataset in ("qmsum", "all"):
        path = QMSUM_REPORTS / "qmsum_n20_master_metrics_table.md"
        path.write_text(build_qmsum_master(), encoding="utf-8")
        print(f"wrote {path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
