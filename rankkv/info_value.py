from collections import Counter

import numpy as np


def minmax_norm(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return x
    xmin, xmax = float(x.min()), float(x.max())
    if xmax == xmin:
        return np.zeros_like(x)
    return (x - xmin) / (xmax - xmin)


def compute_context_idf(token_ids: list) -> np.ndarray:
    t = len(token_ids)
    if t == 0:
        return np.array([], dtype=float)
    token_counts = Counter(token_ids)
    return np.array([np.log(t / token_counts[token_id]) for token_id in token_ids], dtype=float)


def compute_info_value_scores(
    token_ids: list,
    entropy_scores: np.ndarray,
    gamma: tuple = (0.6, 0.4),
) -> np.ndarray:
    entropy_scores = np.asarray(entropy_scores, dtype=float)
    if len(token_ids) != len(entropy_scores):
        raise ValueError("token_ids and entropy_scores must have the same length")
    if len(gamma) != 2:
        raise ValueError("gamma must be a 2-tuple")

    gamma1, gamma2 = map(float, gamma)
    total_gamma = gamma1 + gamma2
    if total_gamma <= 0:
        raise ValueError("gamma weights must sum to a positive value")
    gamma1 /= total_gamma
    gamma2 /= total_gamma

    idf = compute_context_idf(token_ids)
    v = minmax_norm(idf) * gamma1 + minmax_norm(entropy_scores) * gamma2
    return v.astype(float)


def compute_qrel_from_attention(
    attn_matrix: np.ndarray,
    question_token_indices: np.ndarray,
    context_token_indices: np.ndarray,
) -> np.ndarray:
    attn_matrix = np.asarray(attn_matrix, dtype=float)
    question_token_indices = np.asarray(question_token_indices, dtype=int)
    context_token_indices = np.asarray(context_token_indices, dtype=int)
    if question_token_indices.size == 0 or context_token_indices.size == 0:
        return np.zeros(context_token_indices.size, dtype=float)
    sub = attn_matrix[question_token_indices, :][:, context_token_indices]
    scores = sub.mean(axis=0)
    return minmax_norm(scores)


def combine_value_scores(
    v_surf: np.ndarray,
    v_qrel: np.ndarray,
    alpha: float = 0.5,
) -> np.ndarray:
    v_surf = np.asarray(v_surf, dtype=float)
    v_qrel = np.asarray(v_qrel, dtype=float)
    if len(v_surf) != len(v_qrel):
        raise ValueError("v_surf and v_qrel must have the same length")
    return alpha * minmax_norm(v_surf) + (1 - alpha) * minmax_norm(v_qrel)


def compute_novelty_from_attention(
    attn_matrix: np.ndarray,
    context_token_indices: np.ndarray,
    window: int = 8,
) -> np.ndarray:
    attn_matrix = np.asarray(attn_matrix, dtype=float)
    context_token_indices = np.asarray(context_token_indices, dtype=int)
    n = context_token_indices.size
    if n == 0:
        return np.array([], dtype=float)
    cols = attn_matrix[:, context_token_indices]
    norms = np.linalg.norm(cols, axis=0, keepdims=True)
    norms = np.clip(norms, 1e-10, None)
    cols_normed = cols / norms
    novelty = np.ones(n, dtype=float)
    for i in range(n):
        start = max(0, i - window)
        if start == i:
            continue
        sims = cols_normed[:, start:i].T @ cols_normed[:, i]
        novelty[i] = 1.0 - float(sims.max())
    return minmax_norm(novelty)
