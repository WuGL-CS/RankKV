"""Marginal v-fill policy: H2O anchor at B_anchor + max-v fill for extra capacity."""

from __future__ import annotations

import numpy as np

from eval.dynamic_policies import RankKVPolicy, _uniform_scale_for_ranking
from rankkv.algorithm import marginal_vfill_single_layer


class MarginalVFillPolicy(RankKVPolicy):
    """Foam capacity curve policy (Figure 2): attention anchor + pure v marginal fill."""

    name = "marginal_vfill"

    def __init__(
        self,
        budget: int,
        anchor_budget: int,
        sink_size: int,
        local_size: int,
        n_buffer: float = 0.0,
    ):
        super().__init__(
            budget=budget,
            sink_size=sink_size,
            local_size=local_size,
            delta=0.9,
            n_buffer=n_buffer,
        )
        if anchor_budget < 1:
            raise ValueError(f"anchor_budget must be >= 1, got {anchor_budget}")
        self.B_anchor = int(anchor_budget)

    def _select_keep(self, scores: np.ndarray, t: int) -> np.ndarray:
        if self.value_scores is None:
            raise RuntimeError("MarginalVFill requires value_scores before eviction")
        protected = self._protected_indices(t)
        middle = [i for i in range(t) if i not in protected]
        keep = np.zeros(t, dtype=bool)
        for idx in protected:
            keep[idx] = True
        b_eff = max(0, self.B - len(protected))
        if b_eff <= 0 or not middle:
            return keep
        if len(middle) <= b_eff:
            for idx in middle:
                keep[idx] = True
            return keep

        b_anchor_eff = max(0, min(b_eff, self.B_anchor - len(protected)))
        a_mid_raw = np.asarray(scores, dtype=float)[middle]
        v_mid_raw = np.asarray(self.value_scores, dtype=float)[middle]
        if v_mid_raw.shape[0] < a_mid_raw.shape[0]:
            v_mid_raw = np.append(v_mid_raw, np.zeros(a_mid_raw.shape[0] - v_mid_raw.shape[0]))
        v_mid = _uniform_scale_for_ranking(v_mid_raw[: a_mid_raw.shape[0]])

        chosen_local, select_meta = marginal_vfill_single_layer(
            a_mid_raw,
            v_mid,
            b_eff,
            max(1, b_anchor_eff),
            return_meta=True,
        )
        self.last_select_stats = {
            "mu_star": float(select_meta.get("mu_star", 0.0)),
            "ndcg_final": float(select_meta.get("ndcg_final", 1.0)),
            "set_ndcg": float(select_meta.get("set_ndcg", select_meta.get("ndcg_final", 1.0))),
            "bisect_iters": int(select_meta.get("bisect_iters", 0)),
            "expand_steps": 0,
            "ndcg_violation_flag": bool(select_meta.get("ndcg_violation_flag", False)),
            "branch": str(select_meta.get("branch", "")),
            "budget_eff": int(b_eff),
            "middle_size": int(len(middle)),
            "freq_gamma": 0.0,
            "ndcg_mode": "marginal_vfill",
            "swap_count": int(select_meta.get("swap_count", 0)),
            "pool_size": int(select_meta.get("pool_size", len(middle) - b_eff)),
            "swap_ratio": float(select_meta.get("swap_ratio", 0.0)),
            "keep_gini": 0.0,
            "w_ratio": float(select_meta.get("w_ratio", 0.0)),
            "swap_yield": float(select_meta.get("swap_yield", select_meta.get("swap_ratio", 0.0))),
            "keep_div": float(select_meta.get("keep_div", 0.0)),
            "fill_count": int(select_meta.get("fill_count", 0)),
            "anchor_ratio": float(select_meta.get("anchor_ratio", 0.0)),
        }
        for j in chosen_local:
            keep[middle[int(j)]] = True
        return keep
