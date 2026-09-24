"""Prefill attention accumulation (chunk-semantic invariant). NumPy only — no torch/transformers."""

from __future__ import annotations

import numpy as np


def accumulate_prefill_attn_chunk(
    prefill_scores: dict[int, np.ndarray],
    layer_rows: dict[int, np.ndarray],
    *,
    t0: int,
    q_len: int,
) -> dict[int, np.ndarray]:
    """Merge one prefill chunk's per-layer attention rows into ``prefill_scores``.

    Two input shapes are accepted (semantically identical because attention is causal,
    masked positions are 0):
      * 2D ``[q_len, kv_len]`` rows — legacy path; we reduce by ``sum(axis=0)``.
      * 1D ``[kv_len]`` column sums — fast path, callers can pre-reduce on GPU and
        D2H only a single vector per layer per chunk (independent of ``q_len``).
    """
    _ = q_len  # kept for backwards-compat / chunk-semantic invariance signaling
    out = dict(prefill_scores)
    for layer_idx, rows in layer_rows.items():
        arr = np.asarray(rows, dtype=float)
        if arr.ndim == 2:
            col_sum = arr.sum(axis=0)
        elif arr.ndim == 1:
            col_sum = arr
        else:
            raise ValueError(
                f"layer {layer_idx}: expected 1d or 2d rows, got shape {arr.shape}"
            )
        kv_len = int(col_sum.shape[0])
        if kv_len < (t0 + 1):
            # all chunks must cover at least their own prefix; defensive only.
            raise ValueError(
                f"layer {layer_idx}: kv_len={kv_len} < t0+1={t0 + 1}"
            )
        cur = np.asarray(out.get(layer_idx, np.array([], dtype=float)), dtype=float)
        if cur.shape[0] < kv_len:
            grown = np.zeros(kv_len, dtype=float)
            grown[: cur.shape[0]] = cur
            cur = grown
        cur[:kv_len] += col_sum
        out[layer_idx] = cur
    return out


def accumulate_prefill_attn_heads_chunk(
    prefill_scores: dict[int, np.ndarray],
    layer_heads: dict[int, np.ndarray],
    *,
    t0: int,
    q_len: int,
) -> dict[int, np.ndarray]:
    """Merge one prefill chunk's per-head attention into ``prefill_scores`` as ``[H, T]``.

    Input per layer is ``[H, kv_len]`` (already reduced over query positions).
    Used by collapse-Ada strategies that need head-wise scores before Alg.2.
    """
    _ = q_len
    out = dict(prefill_scores)
    for layer_idx, heads in layer_heads.items():
        arr = np.asarray(heads, dtype=float)
        if arr.ndim != 2:
            raise ValueError(
                f"layer {layer_idx}: expected [H, kv_len] heads, got shape {arr.shape}"
            )
        h, kv_len = int(arr.shape[0]), int(arr.shape[1])
        if kv_len < (t0 + 1):
            raise ValueError(
                f"layer {layer_idx}: kv_len={kv_len} < t0+1={t0 + 1}"
            )
        cur = out.get(layer_idx)
        if cur is None or np.asarray(cur).size == 0:
            grown = np.zeros((h, kv_len), dtype=float)
        else:
            cur = np.asarray(cur, dtype=float)
            if cur.ndim != 2 or cur.shape[0] != h:
                raise ValueError(
                    f"layer {layer_idx}: cumulative heads shape {cur.shape} "
                    f"incompatible with chunk {arr.shape}"
                )
            if cur.shape[1] < kv_len:
                grown = np.zeros((h, kv_len), dtype=float)
                grown[:, : cur.shape[1]] = cur
            else:
                grown = cur
        grown[:, :kv_len] += arr
        out[layer_idx] = grown
    return out
