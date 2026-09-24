#!/usr/bin/env python3
"""Merge per-strategy headroom CSV passes into one file + NDJSON."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

# Long-table order: full_kv first, then h2o, then rankkv (matches pairwise comparison).
STRATEGY_ORDER: dict[str, int] = {
    "full_kv": 0,
    "h2o_dynamic_per_layer": 1,
    "marginal_vfill_dynamic_per_layer": 2,
    "rankkv_dynamic_per_layer": 3,
    "rankkv_freq_dynamic_per_layer": 4,
    "rankkv_value_dynamic_per_layer": 5,
    "v2o_dynamic_per_layer": 6,
    "random_dynamic_per_layer": 5,
}


def _strategy_sort_key(row: dict) -> tuple[str, int]:
    sid = (row.get("sample_id") or "").strip()
    strat = (row.get("strategy") or row.get("strategy_name") or "").strip()
    return (sid, STRATEGY_ORDER.get(strat, 99))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pass-dir", type=Path, required=True)
    ap.add_argument("--strategies", nargs="+", required=True)
    ap.add_argument("--output-csv", type=Path, required=True)
    ap.add_argument("--output-json", type=Path, required=True)
    ap.add_argument("--dataset", default="qmsum")
    args = ap.parse_args()

    rows: list[dict] = []
    fieldnames: list[str] = []
    seen_fields: set[str] = set()
    for strat in args.strategies:
        path = args.pass_dir / f"headroom_{strat}.csv"
        if not path.is_file():
            raise FileNotFoundError(path)
        reader = csv.DictReader(path.open(encoding="utf-8"))
        if reader.fieldnames:
            for key in reader.fieldnames:
                if key not in seen_fields:
                    seen_fields.add(key)
                    fieldnames.append(key)
        rows.extend(reader)

    if not rows:
        raise RuntimeError("no rows to merge")

    rows.sort(key=_strategy_sort_key)

    extra_cols = ["strategy_idx_in_sample"]
    for c in extra_cols:
        if c not in seen_fields:
            seen_fields.add(c)
            fieldnames.append(c)

    # strategy_idx_in_sample within each sample_id (0=full, 1=h2o, 2=rankkv, ...)
    per_sample: defaultdict[str, int] = defaultdict(int)
    for r in rows:
        sid = (r.get("sample_id") or "").strip()
        r["strategy_idx_in_sample"] = str(per_sample[sid])
        per_sample[sid] += 1

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", encoding="utf-8", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    with args.output_json.open("w", encoding="utf-8") as jf:
        meta = {
            "_headroom_meta": {
                "schema": "ndjson_v1",
                "dataset": args.dataset,
                "merged_from": args.strategies,
                "csv_path": str(args.output_csv),
            }
        }
        jf.write(json.dumps(meta, ensure_ascii=False) + "\n")
        for row in rows:
            jf.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"merged {len(rows)} rows -> {args.output_csv}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
