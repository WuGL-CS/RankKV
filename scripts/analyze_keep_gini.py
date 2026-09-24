#!/usr/bin/env python3
"""Analyze per-layer keep-Gini from a window-mode Gini-probe run.

Reads the merged ``headroom.json`` (NDJSON) of a ``ndcg_mode=window`` run and
extracts per-(sample, layer) ``keep_gini`` from the prefill eviction event
(``eviction_layer_stats_full_json``[0].per_layer). Splits samples into
severe-5 vs robust-12 using the severe-5 subset file and reports whether the
Gini gate ``g0`` can separate the two groups.

Decision rule (severe = fragile, want W=0 to protect):
  - severe keep_gini LOW, robust HIGH, and severe.max < robust.min (or small overlap)
    -> g0 = severe.max + margin (gate severe to W=0, let robust swap).
  - heavy overlap -> Gini gate FAILS (report; fall back to decode-probe gating).

Usage:
    python rankkv/scripts/analyze_keep_gini.py \
        --run-dir rankkv/experiments/phase1_bgap/qmsum/runs/qmsum_g1strict_n17_window_g0100_wcap15_local512_hook_c1024 \
        --severe5 rankkv/experiments/phase1_bgap/qmsum/runs/qmsum_posndcg_severe5_probe/severe5_subset.txt \
        --subset rankkv/results/phase1/subsets/qmsum_g1_strict_n124_seed42.txt \
        --output-md rankkv/experiments/phase1_bgap/qmsum/reports/qmsum_g1strict_keep_gini_probe.md
"""
import argparse
import json
import statistics
from pathlib import Path

import numpy as np


def _load_layer_stats(sample_obj: dict) -> list[dict] | None:
    """Return per_layer rows of the prefill (event_idx=0) eviction event."""
    raw = sample_obj.get("eviction_layer_stats_full_json")
    if not raw:
        return None
    try:
        events = json.loads(raw) if isinstance(raw, str) else raw
    except json.JSONDecodeError:
        return None
    if not events:
        return None
    # event_idx=0 is the prefill compression event (appended before decode).
    ev0 = events[0]
    return ev0.get("per_layer", []) if isinstance(ev0, dict) else None


def _keep_gini_per_layer(per_layer: list[dict]) -> list[float]:
    out = []
    for r in per_layer:
        v = r.get("keep_gini")
        if v is None:
            continue
        out.append(float(v))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, help="window-mode run dir containing headroom.json")
    ap.add_argument("--severe5", required=True, help="severe-5 subset ids (one per line)")
    ap.add_argument("--subset", help="full G1 subset ids (for n robust = subset - severe5)")
    ap.add_argument("--output-md", help="markdown report path")
    ap.add_argument("--output-csv", help="optional per-sample CSV path")
    ap.add_argument("--margin", type=float, default=0.03, help="g0 margin above severe max")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    headroom = run_dir / "headroom.json"
    if not headroom.exists():
        # some runs nest under passes/
        alt = run_dir / "passes" / "headroom.json"
        if alt.exists():
            headroom = alt
        else:
            raise SystemExit(f"no headroom.json under {run_dir}")

    severe_ids = {ln.strip() for ln in Path(args.severe5).read_text().splitlines() if ln.strip()}
    subset_ids = (
        {ln.strip() for ln in Path(args.subset).read_text().splitlines() if ln.strip()}
        if args.subset
        else set()
    )

    # Per-layer keep_gini lives in the per-shard NDJSON (eviction_layer_stats_full_json);
    # the merged headroom.json strips it. Glob the shard jsons under passes/.
    passes_dir = run_dir / "passes"
    shard_jsons = sorted(passes_dir.glob("headroom_rankkv_dynamic_per_layer_shard*.json"))
    if not shard_jsons:
        # fall back to a single headroom.json (direct run_headroom output, not merged)
        if headroom.exists() and headroom.stat().st_size > 0:
            shard_jsons = [headroom]
        else:
            raise SystemExit(f"no shard jsons under {passes_dir} and no headroom.json")

    rows = []
    seen = set()
    for sj in shard_jsons:
        for line in sj.read_text().splitlines():
            if not line.strip():
                continue
            o = json.loads(line)
            if "_headroom_meta" in o:
                continue
            if o.get("error"):
                continue
            if o.get("strategy") != "rankkv_dynamic_per_layer":
                continue
            sid = o.get("sample_id") or o.get("sample") or ""
            if sid in seen:
                continue
            per_layer = _load_layer_stats(o)
            if not per_layer:
                continue
            kgs = _keep_gini_per_layer(per_layer)
            if not kgs:
                continue
            seen.add(sid)
            arr = np.asarray(kgs, dtype=float)
            w_ratios = [float(r.get("w_ratio", 0.0)) for r in per_layer]
            swaps = [int(r.get("swap_count", 0)) for r in per_layer]
            rows.append(
                {
                    "sample_id": sid,
                    "group": "severe" if sid in severe_ids else "robust",
                    "n_layers": len(kgs),
                    "keep_gini_mean": float(arr.mean()),
                    "keep_gini_min": float(arr.min()),
                    "keep_gini_max": float(arr.max()),
                    "keep_gini_median": float(np.median(arr)),
                    "keep_gini_std": float(arr.std()) if arr.size > 1 else 0.0,
                    "w_ratio_max": float(max(w_ratios)) if w_ratios else 0.0,
                    "swap_count_total": int(sum(swaps)),
                    "per_layer": arr,
                }
            )

    if not rows:
        raise SystemExit("no rankkv_dynamic_per_layer samples with keep_gini found")

    # sanity: probe should be pure H2O (W=0, swap=0)
    probe_pure = all(r["w_ratio_max"] == 0.0 and r["swap_count_total"] == 0 for r in rows)

    severe = [r for r in rows if r["group"] == "severe"]
    robust = [r for r in rows if r["group"] == "robust"]
    n_robust = len(robust)
    if subset_ids:
        # robust = subset - severe (sanity)
        n_robust_expected = len(subset_ids - severe_ids)
    else:
        n_robust_expected = n_robust

    def _stats(rs):
        if not rs:
            return None
        means = [r["keep_gini_mean"] for r in rs]
        return {
            "n": len(rs),
            "mean_of_means": float(statistics.mean(means)),
            "min_of_means": float(min(means)),
            "max_of_means": float(max(means)),
            "median_of_means": float(statistics.median(means)),
            "all_means": means,
        }

    s_stat = _stats(severe)
    r_stat = _stats(robust)

    # Decision: can g0 separate severe (low) from robust (high)?
    decision = "INCONCLUSIVE"
    g0_rec = None
    if s_stat and r_stat:
        s_max = s_stat["max_of_means"]
        r_min = r_stat["min_of_means"]
        if s_max < r_min:
            decision = "SEPARABLE"
            g0_rec = s_max + args.margin
        elif s_max < r_stat["median_of_means"]:
            decision = "PARTIALLY_SEPARABLE"
            g0_rec = s_max + args.margin
        else:
            decision = "OVERLAP_FAIL"
            g0_rec = None

    # per-layer view: do severe samples spike keep_gini on specific layers?
    n_layers = rows[0]["n_layers"] if rows else 0
    severe_layer_mean = (
        np.mean([r["per_layer"] for r in severe], axis=0).tolist() if severe else []
    )
    robust_layer_mean = (
        np.mean([r["per_layer"] for r in robust], axis=0).tolist() if robust else []
    )
    # layers where severe > robust (per-layer double-edge: severe opens window there)
    severe_higher_layers = (
        [i for i in range(n_layers) if severe_layer_mean[i] > robust_layer_mean[i]]
        if severe_layer_mean and robust_layer_mean
        else []
    )

    # ---- emit CSV ----
    if args.output_csv:
        import csv

        with open(args.output_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(
                ["sample_id", "group", "n_layers", "keep_gini_mean", "keep_gini_min",
                 "keep_gini_max", "keep_gini_median", "keep_gini_std", "w_ratio_max",
                 "swap_count_total"]
            )
            for r in rows:
                w.writerow(
                    [r["sample_id"], r["group"], r["n_layers"], round(r["keep_gini_mean"], 6),
                     round(r["keep_gini_min"], 6), round(r["keep_gini_max"], 6),
                     round(r["keep_gini_median"], 6), round(r["keep_gini_std"], 6),
                     round(r["w_ratio_max"], 6), r["swap_count_total"]]
                )

    # ---- emit markdown ----
    md = []
    md.append(f"# G1-strict keep-Gini probe ({run_dir.name})\n")
    md.append(f"- probe purity (W=0, swap=0 for all): **{probe_pure}**")
    md.append(f"- samples: severe={len(severe)} robust={len(robust)} (expected robust={n_robust_expected})")
    md.append(f"- per-layer keep-Gini over {n_layers} layers, prefill event (event_idx=0).\n")

    md.append("## Per-sample keep_gini_mean (sorted)\n")
    md.append("| sample_id | group | kg_mean | kg_min | kg_max | kg_median | w_ratio_max | swap_total |")
    md.append("|---|---|---|---|---|---|---|---|")
    for r in sorted(rows, key=lambda x: x["keep_gini_mean"]):
        sid = r["sample_id"][:16]
        md.append(
            f"| {sid} | {r['group']} | {r['keep_gini_mean']:.4f} | {r['keep_gini_min']:.4f} | "
            f"{r['keep_gini_max']:.4f} | {r['keep_gini_median']:.4f} | {r['w_ratio_max']:.4f} | "
            f"{r['swap_count_total']} |"
        )

    md.append("\n## Group summary (of per-sample kg_mean)\n")
    md.append("| group | n | mean | min | max | median |")
    md.append("|---|---|---|---|---|---|")
    for name, st in (("severe", s_stat), ("robust", r_stat)):
        if st:
            md.append(f"| {name} | {st['n']} | {st['mean_of_means']:.4f} | {st['min_of_means']:.4f} | "
                      f"{st['max_of_means']:.4f} | {st['median_of_means']:.4f} |")
    md.append("")
    if s_stat and r_stat:
        md.append(f"- severe max = {s_stat['max_of_means']:.4f}; robust min = {r_stat['min_of_means']:.4f}; "
                  f"robust median = {r_stat['median_of_means']:.4f}")

    md.append("\n## Decision\n")
    md.append(f"**{decision}**")
    if g0_rec is not None:
        md.append(f"- recommended **g0 = {g0_rec:.4f}** (severe max {s_stat['max_of_means']:.4f} + margin {args.margin}).")
        md.append("- severe (fragile) -> g<g0 -> W=0 (pure H2O, protected); "
                  "robust -> g>=g0 -> W>0 (回马枪 contests for FR).")
    else:
        md.append("- severe and robust keep_gini distributions overlap -> Gini gate cannot separate. "
                  "Fall back to decode-probe gating (not in window-mode plan scope).")

    md.append("\n## Per-layer double-edge check\n")
    if severe_layer_mean and robust_layer_mean:
        severe_mean = float(np.mean(severe_layer_mean))
        robust_mean = float(np.mean(robust_layer_mean))
        md.append(f"- severe layer-mean avg = {severe_mean:.4f}; robust layer-mean avg = {robust_mean:.4f}")
        md.append(f"- layers where severe keep_gini > robust: {len(severe_higher_layers)}/{n_layers} "
                  f"(indices: {severe_higher_layers[:12]}{'...' if len(severe_higher_layers)>12 else ''})")
        md.append("- if severe spikes on decode-critical layers, consider sample-level g0 "
                  "(any layer < g0 -> whole-sample W=0).")
    else:
        md.append("- (one group empty)")

    out = "\n".join(md) + "\n"
    if args.output_md:
        Path(args.output_md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output_md).write_text(out)
        print(f"wrote {args.output_md}")
    else:
        print(out)

    print(f"\nDECISION: {decision}" + (f"  g0={g0_rec:.4f}" if g0_rec is not None else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
