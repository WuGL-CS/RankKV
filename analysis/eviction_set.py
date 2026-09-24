"""Eviction-set analysis: quantify how many high-IDF tokens fall in the eviction zone.

This module provides the second line of evidence for Phase 1 beyond the
driving-Spearman statistic. The Spearman between attention and IDF inside the
eviction zone is a global rank-order test and can be diluted by structurally
prominent tokens even when the attention-monopoly mechanism is active. A more
direct diagnostic is:

    Among the top-k highest-IDF tokens in the context, what fraction ends up
    in the eviction zone (bottom-(1 - ratio) by attention)?

If attention and IDF were independent this fraction would be close to
(1 - ratio). Values noticeably above (1 - ratio) are the set-level signature of
attention monopoly (high-IDF content being systematically evicted).
"""

from __future__ import annotations

import numpy as np


def _compute_eviction_mask(a_i: np.ndarray, ratio: float) -> np.ndarray:
    n = len(a_i)
    budget = max(1, int(n * ratio))
    keep_idx = np.argpartition(a_i, -budget)[-budget:]
    evict_mask = np.ones(n, dtype=bool)
    evict_mask[keep_idx] = False
    return evict_mask


def compute_eviction_stats(
    a_i: np.ndarray,
    idf: np.ndarray,
    ratio: float = 0.5,
    idf_quantile: float = 0.8,
) -> dict:
    """Return eviction-set statistics for a single sample.

    Parameters
    ----------
    a_i : shape (n,), normalized attention scores (sum = 1).
    idf : shape (n,), information-value proxy (IDF).
    ratio : float, attention keep ratio (e.g. 0.5 = H2O 50% compression).
    idf_quantile : float in (0, 1), threshold for "high-IDF" tokens.

    Returns
    -------
    dict with keys:
        n_tokens, keep_ratio, evict_ratio,
        high_idf_count, evicted_high_idf_count, evicted_high_idf_ratio,
        random_baseline, lift (how much worse than chance).
    """
    a_i = np.asarray(a_i, dtype=float)
    idf = np.asarray(idf, dtype=float)
    if len(a_i) != len(idf):
        raise ValueError("a_i and idf must have the same length")

    evict_mask = _compute_eviction_mask(a_i, ratio)
    high_idf_threshold = float(np.quantile(idf, idf_quantile))
    high_idf_mask = idf >= high_idf_threshold

    high_idf_count = int(high_idf_mask.sum())
    evicted_high_idf = int((evict_mask & high_idf_mask).sum())
    evict_share = evicted_high_idf / max(high_idf_count, 1)
    random_baseline = 1.0 - ratio
    lift = evict_share - random_baseline

    return {
        "n_tokens": int(len(a_i)),
        "keep_ratio": float(ratio),
        "evict_ratio": float(1.0 - ratio),
        "idf_quantile": float(idf_quantile),
        "high_idf_threshold": high_idf_threshold,
        "high_idf_count": high_idf_count,
        "evicted_high_idf_count": evicted_high_idf,
        "evicted_high_idf_ratio": float(evict_share),
        "random_baseline": float(random_baseline),
        "lift_over_random": float(lift),
    }


def evict_high_idf_by_percentile(
    a_i: np.ndarray,
    idf: np.ndarray,
    ratio: float,
    idf_quantile: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (evict_mask, high_idf_mask) for downstream plotting."""
    a_i = np.asarray(a_i, dtype=float)
    idf = np.asarray(idf, dtype=float)
    evict_mask = _compute_eviction_mask(a_i, ratio)
    high_idf_mask = idf >= float(np.quantile(idf, idf_quantile))
    return evict_mask, high_idf_mask
