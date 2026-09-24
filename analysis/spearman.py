import numpy as np


def rank_correlation(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.shape != y.shape:
        raise ValueError("x and y must have the same shape")
    if x.ndim != 1:
        raise ValueError("x and y must be 1D arrays")

    x_rank = np.argsort(np.argsort(x))
    y_rank = np.argsort(np.argsort(y))
    x_centered = x_rank - x_rank.mean()
    y_centered = y_rank - y_rank.mean()
    denom = np.sqrt((x_centered**2).sum() * (y_centered**2).sum())
    if denom < 1e-10:
        return 0.0
    return float((x_centered * y_centered).sum() / denom)
