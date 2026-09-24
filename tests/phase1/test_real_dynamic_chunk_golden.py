"""Chunk-semantic golden: prefill attention accumulation is invariant to chunk size."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.prefill_accum import accumulate_prefill_attn_chunk


def _synthetic_causal_rows(t: int, n_layers: int = 4, seed: int = 0) -> dict[int, np.ndarray]:
    rng = np.random.default_rng(seed)
    out: dict[int, np.ndarray] = {}
    for layer in range(n_layers):
        rows = np.zeros((t, t), dtype=float)
        for q in range(t):
            logits = rng.standard_normal(q + 1)
            logits = np.exp(logits - logits.max())
            rows[q, : q + 1] = logits / logits.sum()
        out[layer] = rows
    return out


def _accumulate_by_chunks(
    layer_rows_full: dict[int, np.ndarray],
    chunk_size: int,
) -> dict[int, np.ndarray]:
    t = next(iter(layer_rows_full.values())).shape[0]
    scores: dict[int, np.ndarray] = {}
    for t0 in range(0, t, chunk_size):
        q_len = min(chunk_size, t - t0)
        chunk_rows = {
            li: rows[t0 : t0 + q_len] for li, rows in layer_rows_full.items()
        }
        scores = accumulate_prefill_attn_chunk(scores, chunk_rows, t0=t0, q_len=q_len)
    return scores


def test_chunk_golden_matches_single_shot():
    t = 32
    full = _synthetic_causal_rows(t)
    ref = _accumulate_by_chunks(full, chunk_size=t)
    for chunk in (1, 2, 4, 8, 16, 32):
        got = _accumulate_by_chunks(full, chunk_size=chunk)
        for layer in ref:
            np.testing.assert_allclose(
                ref[layer],
                got[layer],
                rtol=1e-6,
                atol=1e-8,
                err_msg=f"layer {layer} mismatch for chunk_size={chunk}",
            )


def test_chunk_golden_two_layers_partial_overlap():
    """Uneven last chunk still matches one-shot."""
    t = 17
    full = _synthetic_causal_rows(t, n_layers=2, seed=7)
    ref = _accumulate_by_chunks(full, chunk_size=17)
    got = _accumulate_by_chunks(full, chunk_size=5)
    for layer in ref:
        np.testing.assert_allclose(ref[layer], got[layer], rtol=1e-6, atol=1e-8)


def _accumulate_by_chunks_presummed(
    layer_rows_full: dict[int, np.ndarray],
    chunk_size: int,
) -> dict[int, np.ndarray]:
    """Same as _accumulate_by_chunks, but pre-reduce rows on the caller side
    (mimics GPU-side column-sum used in the fast path)."""
    t = next(iter(layer_rows_full.values())).shape[0]
    scores: dict[int, np.ndarray] = {}
    for t0 in range(0, t, chunk_size):
        q_len = min(chunk_size, t - t0)
        chunk_cols = {
            li: rows[t0 : t0 + q_len].sum(axis=0)
            for li, rows in layer_rows_full.items()
        }
        scores = accumulate_prefill_attn_chunk(scores, chunk_cols, t0=t0, q_len=q_len)
    return scores


def test_presummed_fast_path_matches_2d():
    """1D pre-reduced input must match the legacy 2D path exactly."""
    t = 32
    full = _synthetic_causal_rows(t)
    ref = _accumulate_by_chunks(full, chunk_size=t)
    for chunk in (1, 2, 4, 8, 16, 32):
        got = _accumulate_by_chunks_presummed(full, chunk_size=chunk)
        for layer in ref:
            np.testing.assert_allclose(
                ref[layer], got[layer], rtol=1e-6, atol=1e-8,
                err_msg=f"layer {layer} mismatch for chunk_size={chunk} (presummed)",
            )
