from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from data.entity_annotation import extract_entity_spans
from rankkv.info_value import compute_context_idf


def _fit_line(x: np.ndarray, y: np.ndarray):
    if len(x) < 2:
        return None, None
    slope, intercept = np.polyfit(x, y, 1)
    x_line = np.linspace(float(x.min()), float(x.max()), 100)
    y_line = slope * x_line + intercept
    return x_line, y_line, slope, intercept


def _entity_token_mask(text: str, offsets: np.ndarray, span_shift: int = 0) -> np.ndarray:
    spans = extract_entity_spans(text)
    mask = np.zeros(len(offsets), dtype=bool)
    for idx, (start, end) in enumerate(offsets.tolist()):
        if end <= start:
            continue
        for span in spans:
            shifted_start = span["start"] + span_shift
            shifted_end = span["end"] + span_shift
            if start < shifted_end and end > shifted_start:
                mask[idx] = True
                break
    return mask


def plot_figure1(
    attention_data: list[dict],
    save_path: str | Path,
    n_samples: int = 5,
    attention_keep_ratio: float = 0.5,
    idf_quantile: float = 0.8,
):
    """Plot the Phase 1 Figure 1 as a 4-quadrant scatter of (attention, IDF).

    Quadrants are defined by:
      * vertical line: the attention cutoff corresponding to a compression
        ratio of ``attention_keep_ratio`` (tokens left of the line would be
        evicted by an H2O-style attention-greedy rule).
      * horizontal line: the IDF threshold corresponding to the top
        ``(1 - idf_quantile)`` fraction (the "high-IDF" zone).

    The upper-left quadrant is the "attention bubble" region: tokens that are
    informationally important (high IDF) but get dropped by attention-greedy
    eviction. That count, together with the random-baseline comparison in
    ``results/eviction_analysis.csv``, is the set-level evidence for Phase 1.
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6.5, 5.5))

    all_attn = []
    all_idf = []
    all_entity = []

    for sample in attention_data[:n_samples]:
        token_ids = np.asarray(sample["token_ids"])
        offsets = np.asarray(sample.get("offsets", []), dtype=np.int64)
        a_i = np.asarray(sample["a_i"], dtype=float)
        context_mask = np.asarray(
            sample.get("context_token_mask", np.ones(len(a_i), dtype=bool)), dtype=bool
        )
        token_ids = token_ids[context_mask]
        offsets = offsets[context_mask]
        a_i = a_i[context_mask]
        idf = compute_context_idf(token_ids.tolist())
        entity_mask = _entity_token_mask(
            sample.get("context") or sample.get("question") or "",
            offsets,
            span_shift=int(sample.get("context_char_start", 0)),
        )
        all_attn.append(a_i)
        all_idf.append(idf)
        all_entity.append(entity_mask)

    if not all_attn:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        return save_path

    attn = np.concatenate(all_attn)
    idf = np.concatenate(all_idf)
    entity = np.concatenate(all_entity)

    # Cutoffs
    attn_cutoff = float(np.quantile(attn, 1.0 - attention_keep_ratio))
    idf_cutoff = float(np.quantile(idf, idf_quantile))

    # Colors
    bubble_mask = (attn < attn_cutoff) & (idf >= idf_cutoff)
    kept_high_idf_mask = (attn >= attn_cutoff) & (idf >= idf_cutoff)
    low_idf_mask = idf < idf_cutoff

    ax.scatter(
        attn[low_idf_mask],
        idf[low_idf_mask],
        s=6,
        alpha=0.2,
        color="lightgray",
        label="low IDF",
    )
    ax.scatter(
        attn[kept_high_idf_mask],
        idf[kept_high_idf_mask],
        s=10,
        alpha=0.55,
        color="steelblue",
        label="high IDF, kept",
    )
    ax.scatter(
        attn[bubble_mask],
        idf[bubble_mask],
        s=18,
        alpha=0.75,
        color="crimson",
        marker="x",
        label="high IDF, evicted (attention bubble)",
    )
    # Entities get a black ring overlay
    if entity.any():
        ax.scatter(
            attn[entity],
            idf[entity],
            s=36,
            facecolors="none",
            edgecolors="black",
            linewidths=0.35,
            alpha=0.4,
            label="entity tokens",
        )

    ax.axvline(attn_cutoff, color="gray", linestyle="--", linewidth=1.0)
    ax.axhline(idf_cutoff, color="gray", linestyle="--", linewidth=1.0)

    # Regression line
    fit = _fit_line(attn, idf)
    if fit[0] is not None:
        x_line, y_line, slope, intercept = fit
        ax.plot(x_line, y_line, color="firebrick", linestyle=":", linewidth=1.2, alpha=0.8)

    # Annotate the bubble quadrant with the count
    n_bubble = int(bubble_mask.sum())
    n_high_idf = int((idf >= idf_cutoff).sum())
    bubble_ratio = n_bubble / max(n_high_idf, 1)
    ax.text(
        0.03,
        0.97,
        f"Attention bubble:\n{n_bubble}/{n_high_idf} "
        f"high-IDF tokens evicted\n({bubble_ratio * 100:.1f}% of high-IDF set)",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="crimson", alpha=0.85),
    )

    ax.set_xscale("log")
    ax.set_xlabel("Attention Score $a_i$ (log scale)")
    ax.set_ylabel("IDF (information value)")
    ax.set_title(
        f"Attention vs. IDF — H2O keep-ratio {attention_keep_ratio:.0%}, "
        f"IDF top {(1 - idf_quantile) * 100:.0f}%"
    )
    ax.legend(loc="lower right", fontsize=8, framealpha=0.9)
    ax.grid(True, alpha=0.15)
    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return save_path
