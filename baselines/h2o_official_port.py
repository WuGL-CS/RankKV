"""Pure-function port of FMInference/H2O ``H2OKVCache_LayerWise`` selection.

Source of truth (locked):
  repo: https://github.com/FMInference/H2O
  commit: ac75c2a8a9e76832b2a4139b9363373b56336bfb
  file: h2o_hf/utils_real_drop/modify_llama.py :: H2OKVCache_LayerWise

This port is for **keep-trace parity tests only**. It does not replace the
production ``H2OPolicy`` used by ``real_dynamic``.
"""

from __future__ import annotations

import numpy as np


OFFICIAL_H2O_COMMIT = "ac75c2a8a9e76832b2a4139b9363373b56336bfb"
OFFICIAL_H2O_REPO = "https://github.com/FMInference/H2O"
OFFICIAL_H2O_FILE = "h2o_hf/utils_real_drop/modify_llama.py"


def official_h2o_keep_indices(
    hh_score: np.ndarray,
    *,
    hh_size: int,
    recent_size: int,
) -> np.ndarray:
    """Return keep indices shaped ``[num_heads, cache_size]``.

    Mirrors ``H2OKVCache_LayerWise.__call__`` after the ``seq_len > cache_size``
    branch (lines 271–277): top-``hh_size`` from the non-recent prefix, plus the
    trailing ``recent_size`` window. No sink protection.
    """
    scores = np.asarray(hh_score, dtype=float)
    if scores.ndim == 1:
        scores = scores[None, :]
    if scores.ndim != 2:
        raise ValueError(f"hh_score must be 1D or 2D, got shape {scores.shape}")
    num_heads, seq_len = scores.shape
    cache_size = int(hh_size) + int(recent_size)
    if seq_len <= cache_size:
        # No eviction: keep everything (broadcast identical indices).
        idx = np.arange(seq_len, dtype=np.int64)
        return np.broadcast_to(idx, (num_heads, seq_len)).copy()
    if recent_size > seq_len:
        raise ValueError("recent_size cannot exceed seq_len")
    if hh_size <= 0:
        raise ValueError("hh_size must be > 0 when eviction fires")

    prefix_len = seq_len - recent_size
    select = scores[:, :prefix_len]
    # torch.topk returns largest; ties follow torch order. For set parity we
    # use argpartition then sort indices (same set as topk for unique scores).
    if hh_size >= prefix_len:
        keep_topk = np.broadcast_to(np.arange(prefix_len, dtype=np.int64), (num_heads, prefix_len)).copy()
    else:
        part = np.argpartition(select, -hh_size, axis=-1)[:, -hh_size:]
        keep_topk = np.sort(part, axis=-1)
    recent = np.arange(seq_len - recent_size, seq_len, dtype=np.int64)
    keep_recent = np.broadcast_to(recent, (num_heads, recent_size)).copy()
    return np.concatenate([keep_topk, keep_recent], axis=-1)


def official_h2o_keep_set_1d(
    scores_1d: np.ndarray,
    *,
    hh_size: int,
    recent_size: int,
) -> set[int]:
    """Single-head keep set (restricted parity regime)."""
    keep = official_h2o_keep_indices(
        np.asarray(scores_1d, dtype=float)[None, :],
        hh_size=hh_size,
        recent_size=recent_size,
    )[0]
    return {int(i) for i in keep.tolist()}
