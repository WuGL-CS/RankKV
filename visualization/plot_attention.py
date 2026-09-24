from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot_attention_heatmap(attn_matrix: np.ndarray, tokens: list[str], save_path: str | Path, limit: int = 50):
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    n = min(limit, len(tokens), attn_matrix.shape[0], attn_matrix.shape[1])
    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(attn_matrix[:n, :n], cmap="hot", interpolation="nearest")
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(tokens[:n], rotation=90, fontsize=6)
    ax.set_yticklabels(tokens[:n], fontsize=6)
    plt.colorbar(im)
    plt.title("Attention Heatmap")
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_attention_bar(a: np.ndarray, tokens: list[str], save_path: str | Path, limit: int = 200):
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    n = min(limit, len(tokens), len(a))
    x = np.arange(n)
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.bar(x, a[:n], width=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(tokens[:n], rotation=90, fontsize=6)
    ax.set_ylabel("a_i")
    ax.set_title("Token-level Aggregated Attention")
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
