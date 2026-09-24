#!/usr/bin/env python3
"""Calibrate quintile bin edges for per-layer keep-Gini adaptive delta.

Collects per-(sample, layer) ``keep_gini`` from prefill eviction events in a
headroom run (JSON NDJSON preferred; CSV ``eviction_layer_stats_json`` fallback),
computes four quintile boundaries, and writes
``rankkv/results/phase1/keep_gini_quintile_bins.json``.

Usage:
    python rankkv/scripts/calibrate_keep_gini_bins.py \
        --run-dir rankkv/experiments/phase1_bgap/qmsum/runs/v008_qmsum_n20_hook_c1024_ndcg085_local512 \
        [--output rankkv/results/phase1/keep_gini_quintile_bins.json]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rankkv.adaptive_delta import (  # noqa: E402
    DEFAULT_GINI_BIN_EDGES,
    DEFAULT_GINI_BIN_EDGES_D9,
    DEFAULT_GINI_BIN_EDGES_V2,
    DEFAULT_GINI_BIN_EDGES_V3,
    DEFAULT_GINI_BIN_EDGES_V4,
    DEFAULT_GINI_BIN_EDGES_V5,
    DELTA_TIERS,
    DELTA_TIERS_D9,
    DELTA_TIERS_V2,
    DELTA_TIERS_V3,
    DELTA_TIERS_V4,
    DELTA_TIERS_V5,
)

DEFAULT_OUTPUT = ROOT / "results" / "phase1" / "keep_gini_quintile_bins.json"
DEFAULT_OUTPUT_V2 = ROOT / "results" / "phase1" / "keep_gini_quartile_bins_v2.json"
DEFAULT_OUTPUT_V3 = ROOT / "results" / "phase1" / "keep_gini_tertile_bins_v3.json"
DEFAULT_OUTPUT_V4 = ROOT / "results" / "phase1" / "keep_gini_quintile_bins_v4.json"
DEFAULT_OUTPUT_V5 = ROOT / "results" / "phase1" / "keep_gini_sextile_bins_v5_safe.json"
DEFAULT_OUTPUT_D9 = ROOT / "results" / "phase1" / "keep_gini_nonile_bins_d9.json"
RK = "rankkv_dynamic_per_layer"


def _prefill_per_layer(sample_obj: dict) -> list[float]:
    raw = sample_obj.get("eviction_layer_stats_full_json") or sample_obj.get(
        "eviction_layer_stats_json"
    )
    if not raw:
        return []
    try:
        events = json.loads(raw) if isinstance(raw, str) else raw
    except json.JSONDecodeError:
        return []
    if not events:
        return []
    ev0 = events[0]
    if not isinstance(ev0, dict):
        return []
    out: list[float] = []
    for row in ev0.get("per_layer", []) or []:
        v = row.get("keep_gini")
        if v is None:
            continue
        out.append(float(v))
    return out


def _load_from_json(path: Path, strategy: str) -> list[float]:
    vals: list[float] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        if obj.get("error"):
            continue
        if strategy and obj.get("strategy") != strategy:
            continue
        vals.extend(_prefill_per_layer(obj))
    return vals


def _load_from_csv(path: Path, strategy: str) -> list[float]:
    vals: list[float] = []
    with path.open(encoding="utf-8") as fp:
        for row in csv.DictReader(fp):
            if strategy and row.get("strategy") != strategy:
                continue
            vals.extend(_prefill_per_layer(row))
    return vals


def collect_keep_gini(run_dir: Path, strategy: str) -> np.ndarray:
    candidates = [
        run_dir / "headroom.json",
        run_dir / "passes" / "headroom.json",
        run_dir / "passes" / f"headroom_{strategy}.json",
        run_dir / f"headroom_{strategy}.json",
    ]
    # Also accept a direct JSON/CSV path as --run-dir.
    if run_dir.is_file():
        candidates = [run_dir] + candidates
    for p in candidates:
        if p.is_file() and p.suffix == ".json":
            vals = _load_from_json(p, strategy)
            if vals:
                return np.asarray(vals, dtype=float)
    for p in [
        run_dir / "headroom.csv",
        run_dir / "passes" / "headroom.csv",
        run_dir / "passes" / f"headroom_{strategy}.csv",
        run_dir / f"headroom_{strategy}.csv",
    ]:
        if p.is_file():
            vals = _load_from_csv(p, strategy)
            if vals:
                return np.asarray(vals, dtype=float)
    return np.asarray([], dtype=float)


def quintile_edges(g: np.ndarray) -> tuple[float, float, float, float]:
    if g.size == 0:
        return DEFAULT_GINI_BIN_EDGES
    qs = [float(np.quantile(g, q)) for q in (0.2, 0.4, 0.6, 0.8)]
    # Enforce strict ascending (ties get tiny epsilon bumps).
    for i in range(1, 4):
        if qs[i] <= qs[i - 1]:
            qs[i] = qs[i - 1] + 1e-6
    return (qs[0], qs[1], qs[2], qs[3])


def quartile_edges(g: np.ndarray) -> tuple[float, float, float]:
    if g.size == 0:
        return DEFAULT_GINI_BIN_EDGES_V2
    qs = [float(np.quantile(g, q)) for q in (0.25, 0.50, 0.75)]
    for i in range(1, 3):
        if qs[i] <= qs[i - 1]:
            qs[i] = qs[i - 1] + 1e-6
    return (qs[0], qs[1], qs[2])


def tertile_edges(g: np.ndarray) -> tuple[float, float]:
    if g.size == 0:
        return DEFAULT_GINI_BIN_EDGES_V3
    qs = [float(np.quantile(g, q)) for q in (1.0 / 3.0, 2.0 / 3.0)]
    if qs[1] <= qs[0]:
        qs[1] = qs[0] + 1e-6
    return (qs[0], qs[1])


def sextile_edges(g: np.ndarray) -> tuple[float, float, float, float, float]:
    if g.size == 0:
        return DEFAULT_GINI_BIN_EDGES_V5
    qs = [float(np.quantile(g, q)) for q in (1 / 6, 2 / 6, 3 / 6, 4 / 6, 5 / 6)]
    for i in range(1, 5):
        if qs[i] <= qs[i - 1]:
            qs[i] = qs[i - 1] + 1e-6
    return (qs[0], qs[1], qs[2], qs[3], qs[4])


def nonile_edges(g: np.ndarray) -> tuple[float, ...]:
    if g.size == 0:
        return DEFAULT_GINI_BIN_EDGES_D9
    qs = [float(np.quantile(g, q / 9.0)) for q in range(1, 9)]
    for i in range(1, 8):
        if qs[i] <= qs[i - 1]:
            qs[i] = qs[i - 1] + 1e-6
    return tuple(qs)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--run-dir",
        type=Path,
        nargs="+",
        required=True,
        help="One or more run dirs with headroom.json/csv (values are pooled).",
    )
    ap.add_argument("--strategy", default=RK)
    ap.add_argument("--version", choices=("v1", "v2", "v3", "v4", "v5", "d9"), default="v1")
    ap.add_argument("--output", type=Path, default=None)
    ap.add_argument("--dry-run", action="store_true", help="Print edges only; do not write JSON.")
    args = ap.parse_args()

    if args.output is None:
        if args.version == "d9":
            args.output = DEFAULT_OUTPUT_D9
        elif args.version == "v5":
            args.output = DEFAULT_OUTPUT_V5
        elif args.version == "v4":
            args.output = DEFAULT_OUTPUT_V4
        elif args.version == "v3":
            args.output = DEFAULT_OUTPUT_V3
        elif args.version == "v2":
            args.output = DEFAULT_OUTPUT_V2
        else:
            args.output = DEFAULT_OUTPUT

    if args.version == "d9":
        delta_tiers = DELTA_TIERS_D9
        default_edges = DEFAULT_GINI_BIN_EDGES_D9
    elif args.version == "v5":
        delta_tiers = DELTA_TIERS_V5
        default_edges = DEFAULT_GINI_BIN_EDGES_V5
    elif args.version == "v4":
        delta_tiers = DELTA_TIERS_V4
        default_edges = DEFAULT_GINI_BIN_EDGES_V4
    elif args.version == "v3":
        delta_tiers = DELTA_TIERS_V3
        default_edges = DEFAULT_GINI_BIN_EDGES_V3
    elif args.version == "v2":
        delta_tiers = DELTA_TIERS_V2
        default_edges = DEFAULT_GINI_BIN_EDGES_V2
    else:
        delta_tiers = DELTA_TIERS
        default_edges = DEFAULT_GINI_BIN_EDGES

    pooled: list[float] = []
    for rd in args.run_dir:
        g = collect_keep_gini(rd, args.strategy)
        print(f"[calibrate_keep_gini] {rd}: n_layer={g.size}")
        pooled.extend(g.tolist())

    g = np.asarray(pooled, dtype=float)
    if g.size == 0:
        print(
            "[calibrate_keep_gini] no per-layer keep_gini found; "
            f"using default_edges={default_edges}",
            file=sys.stderr,
        )
        edges = default_edges
        source = "default"
    else:
        if args.version == "d9":
            edges = nonile_edges(g)
            source = "nonile"
        elif args.version == "v5":
            edges = sextile_edges(g)
            source = "sextile"
        elif args.version == "v4":
            edges = quintile_edges(g)
            source = "quintile"
        elif args.version == "v3":
            edges = tertile_edges(g)
            source = "tertile"
        elif args.version == "v2":
            edges = quartile_edges(g)
            source = "quartile"
        else:
            edges = quintile_edges(g)
            source = "quintile"
        print(
            f"[calibrate_keep_gini] pooled n={g.size} "
            f"min={g.min():.4f} median={float(np.median(g)):.4f} max={g.max():.4f}"
        )

    print(f"[calibrate_keep_gini] bin_edges={edges}")
    for i, d in enumerate(delta_tiers):
        lo = "-inf" if i == 0 else f"{edges[i - 1]:.4f}"
        hi = "inf" if i == len(delta_tiers) - 1 else f"{edges[i]:.4f}"
        print(f"  tier {i + 1}: g in ({lo}, {hi}] -> delta={d}")

    payload = {
        "version": args.version,
        "source": source,
        "strategy": args.strategy,
        "run_dirs": [str(p) for p in args.run_dir],
        "n_layer_values": int(g.size),
        "bin_edges": list(edges),
        "delta_tiers": list(delta_tiers),
        "note": (
            "D9 mid-dense: densify mid-range; retain 0.85 as rare top nonile"
            if args.version == "d9"
            else (
                "v5 safer dense: densify safe end; retain 0.85 as rare top sextile"
                if args.version == "v5"
                else None
            )
        ),
    }
    if payload["note"] is None:
        del payload["note"]
    if g.size:
        payload["gini_min"] = float(g.min())
        payload["gini_max"] = float(g.max())
        payload["gini_median"] = float(np.median(g))

    if args.dry_run:
        return 0

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[calibrate_keep_gini] wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
