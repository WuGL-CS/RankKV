"""Border-rho foam gate: base-agnostic post-processing throttle.

RankKV sits on top of any base keep/evict partition. ``border_rho_middle`` measures
how close the eviction-side mass is to the keep-tail mass along the partition border,
using the base's partition score ``s_base`` (H2O: raw cumulative attention).

Caller must pass **middle-region only** arrays (sink/local already stripped).
"""
from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

EPS = 1e-12


def border_rho_middle(
    s_base: np.ndarray,
    B_mid: int | None = None,
    keep_idx: np.ndarray | None = None,
) -> tuple[float, dict]:
    """Compute border-symmetric rho on the middle region.

    Parameters
    ----------
    s_base
        1D base partition scores on the middle region R (already without sink/local).
    B_mid
        Keep budget on R. Used when ``keep_idx`` is None: ``S* = top-B_mid(s_base)``.
    keep_idx
        Optional precomputed keep indices relative to the middle array (non-greedy bases).

    Returns
    -------
    rho, meta
        ``rho = sum(s_base[EvictHead_k]) / sum(s_base[KeepTail_k])`` with
        ``k = min(|S*|, |E|)``. If KeepTail mass < eps, returns ``rho=1.0``.
    """
    s = np.asarray(s_base, dtype=float).reshape(-1)
    n = int(s.size)
    if n == 0:
        meta = {
            "k": 0,
            "n_keep": 0,
            "n_evict": 0,
            "B_mid": 0,
            "sum_head": 0.0,
            "sum_tail": 0.0,
            "branch": "empty",
        }
        return 1.0, meta

    if keep_idx is not None:
        keep = np.unique(np.asarray(keep_idx, dtype=int).reshape(-1))
        if keep.size == 0 or np.any(keep < 0) or np.any(keep >= n):
            raise ValueError(f"keep_idx out of range for middle length {n}")
        n_keep = int(keep.size)
    else:
        if B_mid is None:
            raise ValueError("Provide B_mid or keep_idx")
        B = int(B_mid)
        if not (0 < B <= n):
            raise ValueError(f"B_mid must be in [1, {n}], got {B}")
        if B == n:
            keep = np.arange(n, dtype=int)
        else:
            keep = np.argpartition(s, -B)[-B:]
            keep = np.sort(keep)
        n_keep = B

    evict_mask = np.ones(n, dtype=bool)
    evict_mask[keep] = False
    evict = np.flatnonzero(evict_mask)
    n_evict = int(evict.size)
    k = int(min(n_keep, n_evict))
    if k <= 0:
        meta = {
            "k": 0,
            "n_keep": n_keep,
            "n_evict": n_evict,
            "B_mid": n_keep,
            "sum_head": 0.0,
            "sum_tail": 0.0,
            "branch": "no_border",
        }
        return 1.0, meta

    # KeepTail: k smallest s_base in S*
    keep_scores = s[keep]
    tail_local = np.argpartition(keep_scores, k - 1)[:k]
    keep_tail = keep[tail_local]
    sum_tail = float(s[keep_tail].sum())

    # EvictHead: k largest s_base in E
    evict_scores = s[evict]
    if k == n_evict:
        head_local = np.arange(n_evict)
    else:
        head_local = np.argpartition(evict_scores, -k)[-k:]
    evict_head = evict[head_local]
    sum_head = float(s[evict_head].sum())

    if sum_tail < EPS:
        rho = 1.0
        branch = "degenerate_tail"
    else:
        rho = float(sum_head / sum_tail)
        branch = "ok"

    meta = {
        "k": k,
        "n_keep": n_keep,
        "n_evict": n_evict,
        "B_mid": n_keep,
        "sum_head": sum_head,
        "sum_tail": sum_tail,
        "branch": branch,
    }
    return rho, meta


@runtime_checkable
class BasePartitionScore(Protocol):
    """Produce middle-region base partition scores for border-rho."""

    def middle_score(self, middle_attn_raw: np.ndarray) -> np.ndarray:
        """Return ``s_base`` aligned with the middle-region token axis."""
        ...


class H2OAttentionPartitionScore:
    """H2O instantiation: ``s_base = raw cumulative attention`` on middle region."""

    name = "h2o_attention"

    def middle_score(self, middle_attn_raw: np.ndarray) -> np.ndarray:
        return np.asarray(middle_attn_raw, dtype=float).reshape(-1)


class PyramidPartitionScore:
    """Stub: PyramidKV base score adapter (not wired this round)."""

    name = "pyramid_stub"

    def middle_score(self, middle_attn_raw: np.ndarray) -> np.ndarray:
        raise NotImplementedError(
            "PyramidPartitionScore is a stub; GPU A/B this round is H2O-instantiated only"
        )


class SnapKVPartitionScore:
    """Stub: SnapKV base score adapter (not wired this round)."""

    name = "snapkv_stub"

    def middle_score(self, middle_attn_raw: np.ndarray) -> np.ndarray:
        raise NotImplementedError(
            "SnapKVPartitionScore is a stub; GPU A/B this round is H2O-instantiated only"
        )


def default_partition_score_for_delta_mode(delta_mode: str) -> BasePartitionScore | None:
    """Return default adapter when rho gate is active; else None."""
    if delta_mode == "adaptive_border_rho_discrete_v1":
        return H2OAttentionPartitionScore()
    return None
