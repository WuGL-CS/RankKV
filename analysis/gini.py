import numpy as np


def attention_monopoly_index(a: np.ndarray, budget: int) -> float:
    a = np.asarray(a, dtype=float)
    top_idx = np.argpartition(a, -budget)[-budget:]
    s = a[top_idx]
    s = s / (s.sum() + 1e-10)
    n = len(s)
    diff_sum = np.sum(np.abs(s[:, None] - s[None, :]))
    return float(diff_sum / (2 * n * (s.sum() + 1e-10)))


def sample_monopoly_signal(
    prefill_scores: dict[int, np.ndarray],
    sink_size: int,
    local_size: int,
    budget_tokens: int,
) -> float:
    """Sample-level attention monopoly: mean middle-region Gini across available layers.

    On the streaming per-layer path only Layer 0 is populated at the delta-injection
    point (each layer is evicted right after its own chunk forward), so this returns
    the Layer-0 monopoly Gini -- the main failure layer where the monopoly phenomenon
    manifests. On the batch path all layers are populated, yielding a cross-layer mean.
    """
    b_eff = max(1, budget_tokens - sink_size - local_size)
    ginis: list[float] = []
    for layer_idx in sorted(prefill_scores):
        a = np.asarray(prefill_scores[layer_idx], dtype=float)
        # Collapse-Ada stores [H, T]; monopoly signal uses head-mean 1D.
        if a.ndim == 2:
            a = a.mean(axis=0)
        elif a.ndim != 1:
            continue
        if a.size <= sink_size + local_size:
            continue
        mid = a[sink_size : a.size - local_size]
        if mid.size < max(b_eff, 2):
            continue
        ginis.append(attention_monopoly_index(mid, b_eff))
    if not ginis:
        return 0.0
    return float(np.mean(ginis))
