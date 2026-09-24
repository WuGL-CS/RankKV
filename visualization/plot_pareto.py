import numpy as np
import matplotlib.pyplot as plt


def plot_pareto_curve(a, v, B, save_path, n_points=50):
    a = np.asarray(a, dtype=float)
    v = np.asarray(v, dtype=float)
    mu_max = (a.max() - a.min()) / (v.max() - v.min() + 1e-10)
    mus = np.linspace(0, mu_max, n_points)

    ndcgs, sum_vs = [], []
    s_star = np.argpartition(a, -B)[-B:]
    a_ideal = a[s_star].sum()

    for mu in mus:
        r = a + mu * v
        s = np.argpartition(r, -B)[-B:]
        ndcgs.append(a[s].sum() / (a_ideal + 1e-10))
        sum_vs.append(v[s].sum())

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(ndcgs, sum_vs, "b-", linewidth=2, label="Pareto frontier")
    ax.axvline(x=0.9, color="red", linestyle="--", label=r"$\delta=0.9$")
    ax.set_xlabel("NDCG")
    ax.set_ylabel(r"$\sum v_i$")
    ax.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close(fig)
