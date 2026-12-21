"""Run one RankKV eviction on synthetic scores, without a model or GPU."""

import numpy as np

from rankkv import rankkv_single_layer
from rankkv.adaptive_delta import gini_to_delta_discrete_v2
from rankkv.algorithm import _gini


def main() -> None:
    # This pool excludes any protected sink and recent tokens.
    attention = np.array([1.00, 0.47, 0.43, 0.26, 0.16, 0.12, 0.09, 0.03])
    value = np.array([0.05, 0.10, 0.15, 0.01, 0.95, 0.35, 0.12, 0.05])
    budget = 4

    host = np.sort(np.argpartition(attention, -budget)[-budget:])
    delta = gini_to_delta_discrete_v2(_gini(attention[host]))
    kept, meta = rankkv_single_layer(attention, value, budget, delta=delta, return_meta=True)
    coverage = attention[kept].sum() / attention[host].sum()

    assert len(np.unique(kept)) == len(kept) == budget
    assert coverage >= delta
    assert meta["swap_count"] == len(np.setdiff1d(kept, host))
    print(f"Host keeps     {host.tolist()}")
    print(f"RankKV keeps   {np.sort(kept).tolist()}")
    print(f"Swaps          {meta['swap_count']}")
    print(f"Coverage       {coverage:.2%} (floor {delta:.2%})")


if __name__ == "__main__":
    main()
