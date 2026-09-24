#!/usr/bin/env python3
"""Plot chunk-sweep wall time: legacy 32-layer tuple vs streaming hook (fixed)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results" / "phase1" / "chunk_sweep" / "chunk_sweep_timing_comparison.json"
OUT_DIR = ROOT / "results" / "phase1" / "chunk_sweep" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    }
)


def main() -> None:
    payload = json.loads(DATA.read_text(encoding="utf-8"))
    before = payload["breakdown_before_gpu_reduce"]
    after = payload["breakdown_after_gpu_reduce"]

    def col(rows, key):
        return [r[key] for r in rows]

    cs_before = col(before, "chunk_size")
    cs_after = col(after, "chunk_size")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

    # Panel A: total wall time vs C — before vs after fix.
    ax = axes[0]
    ax.plot(cs_before, col(before, "total_s"), "o-", color="#c44e52",
            lw=2, ms=7, label="Before fix (2D D2H + Python loop)")
    ax.plot(cs_after, col(after, "total_s"), "s-", color="#4c72b0",
            lw=2, ms=6, label="After fix (GPU col-sum reduce)")
    best = min(after, key=lambda r: r["total_s"])
    ax.scatter([best["chunk_size"]], [best["total_s"]], marker="*",
               s=200, c="#dca846", edgecolor="#7a5f1c", zorder=5,
               label=f"After-fix optimum C={best['chunk_size']} ({best['total_s']:.2f}s)")
    ax.set_xlabel("prefill_chunk_size (C)")
    ax.set_ylabel("Wall time (s)")
    ax.set_title("(A) Total prefill wall time vs C\n10008 prefill tok, single sample, A6000")
    ax.set_xscale("log", base=2)
    xticks = sorted(set(cs_before) | set(cs_after))
    ax.set_xticks(xticks)
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", framealpha=0.9, fontsize=8)

    # Panel B: stacked breakdown for AFTER-fix sweep.
    ax = axes[1]
    gpu = np.array(col(after, "gpu_s"))
    d2h = np.array(col(after, "d2h_s"))
    py = np.array(col(after, "py_acc_s"))
    x = np.arange(len(cs_after))
    ax.bar(x, gpu, color="#4c72b0", label="GPU compute")
    ax.bar(x, d2h, bottom=gpu, color="#dd8452", label="D2H + upcast")
    ax.bar(x, py, bottom=gpu + d2h, color="#55a868", label="Python accumulate")
    ax.set_xticks(x)
    ax.set_xticklabels([str(c) for c in cs_after], fontsize=8, rotation=0)
    ax.set_xlabel("prefill_chunk_size (C)")
    ax.set_ylabel("Wall time (s)")
    ax.set_title("(B) After fix: breakdown by stage\nGPU compute ≈ flat (as theory predicts)")
    ax.legend(loc="upper left", framealpha=0.9, fontsize=8)
    ax.grid(True, axis="y", alpha=0.3)
    for xi, total in zip(x, gpu + d2h + py):
        ax.text(xi, total + 0.1, f"{total:.2f}", ha="center", va="bottom", fontsize=8)

    # Panel C: speedup after / before (paired bars).
    ax = axes[2]
    common = sorted(set(cs_before) & set(cs_after))
    bmap = {r["chunk_size"]: r["total_s"] for r in before}
    amap = {r["chunk_size"]: r["total_s"] for r in after}
    spd = [bmap[c] / amap[c] for c in common]
    x2 = np.arange(len(common))
    bars = ax.bar(x2, spd, color="#937860", edgecolor="white")
    ax.axhline(1.0, color="grey", linestyle="--", alpha=0.6)
    ax.set_xticks(x2)
    ax.set_xticklabels([str(c) for c in common], fontsize=8)
    ax.set_xlabel("prefill_chunk_size (C)")
    ax.set_ylabel("Speedup (before / after)")
    ax.set_title("(C) Per-C speedup from GPU-side reduce\nLarger C benefits more")
    for b, s in zip(bars, spd):
        ax.text(b.get_x() + b.get_width() / 2, s + 0.05, f"{s:.2f}×",
                ha="center", va="bottom", fontsize=8)
    ax.set_ylim(0, max(spd) * 1.2)
    ax.grid(True, axis="y", alpha=0.3)

    fig.suptitle(
        "Prefill chunk sweep — fixing GPU↔CPU traffic restores the expected "
        "\"larger C → faster\" curve\n"
        "Root cause: per-chunk 2D D2H of [q_len, kv_len] + Python row-by-row accumulate. "
        "Fix: reduce on GPU (column sum) then D2H a [kv_len] vector.",
        fontsize=10.5,
        y=1.04,
    )
    fig.tight_layout()
    for ext in ("png", "pdf"):
        out = OUT_DIR / f"chunk_sweep_breakdown_before_vs_after.{ext}"
        fig.savefig(out)
        print(f"wrote {out}")
    plt.close(fig)


if __name__ == "__main__":
    main()
