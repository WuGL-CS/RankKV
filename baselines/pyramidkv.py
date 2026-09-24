"""Official PyramidKV macro schedule (KVCache-Factory faithful).

DEPRECATED: linear ``max_multiplier/min_multiplier`` homemade pyramid.
Use ``official_pyramidkv_layer_budget`` only.

Fair protocol (see ``.cursor/rules/rankkv-pyramidkv-fair-protocol.mdc``):
- Base capacity ``C`` matches H2O/RankKV uniform budget (``budget_ratio``).
- Only layer-wise ``{B_ℓ}`` differs (official beta=20 pyramid).
- ``local_size`` / ``sink_size`` aligned with the RankKV arm under comparison.
"""

from __future__ import annotations

import warnings

import numpy as np

from baselines.h2o import H2OPolicy

# Official PyramidKVCluster default (KVCache-Factory pyramidkv_utils.py).
OFFICIAL_PYRAMID_BETA = 20


def official_pyramidkv_layer_budget(
    budget: int,
    layer_idx: int,
    num_layers: int,
    *,
    sink_size: int = 0,
    local_size: int = 0,
    beta: int = OFFICIAL_PYRAMID_BETA,
) -> int:
    """Per-layer total KV budget under the official PyramidKV schedule.

    Mirrors ``PyramidKVCluster.update_kv`` capacity construction:
    ``min_num = (C - window) // beta``,
    ``max_num = (C - window) * 2 - min_num``,
    ``past_ℓ = max_num - ℓ * steps``,
    ``B_ℓ = past_ℓ + window`` (then floored by sink+local+1).

    ``budget`` is the shared base capacity ``C`` (same mean total as uniform H2O/RankKV).
    ``local_size`` plays the role of official ``window_size`` in the schedule math.
    """
    if budget <= 0:
        raise ValueError(f"budget must be > 0, got {budget}")
    if num_layers <= 0:
        raise ValueError(f"num_layers must be > 0, got {num_layers}")
    if beta <= 0:
        raise ValueError(f"beta must be > 0, got {beta}")
    li = int(layer_idx)
    if li < 0 or li >= int(num_layers):
        raise ValueError(f"layer_idx {layer_idx} outside [0, {num_layers})")

    C = int(budget)
    window = max(0, int(local_size))
    if C <= window:
        # Degenerate: keep at least sink+local+1.
        floor = max(1, int(sink_size) + int(local_size) + 1)
        return max(floor, C)

    mid = C - window
    min_num = mid // int(beta)
    max_num = mid * 2 - min_num
    if num_layers == 1:
        past = max_num
    else:
        steps = (max_num - min_num) / float(num_layers - 1)
        past = max_num - li * steps
    layer_total = int(round(past + window))
    floor = max(1, int(sink_size) + int(local_size) + 1)
    return max(floor, layer_total)


def pyramidkv_layer_budget(
    budget: int,
    layer_idx: int,
    num_layers: int,
    *,
    sink_size: int = 0,
    local_size: int = 0,
    max_multiplier: float = 1.5,
    min_multiplier: float = 0.5,
    beta: int = OFFICIAL_PYRAMID_BETA,
    schedule: str = "official",
) -> int:
    """Layer budget dispatcher.

    Default ``schedule='official'``. Homemade linear schedule is deprecated and
    raises if requested without ``force_deprecated_linear=True`` via kwargs.
    """
    if schedule in {"official", "official_beta20", "kvcache_factory"}:
        return official_pyramidkv_layer_budget(
            budget,
            layer_idx,
            num_layers,
            sink_size=sink_size,
            local_size=local_size,
            beta=beta,
        )
    if schedule in {"linear", "homemade", "deprecated_linear"}:
        warnings.warn(
            "Homemade linear PyramidKV schedule is DEPRECATED and must not be "
            "used for claims; use schedule='official'.",
            DeprecationWarning,
            stacklevel=2,
        )
        if budget <= 0:
            raise ValueError(f"budget must be > 0, got {budget}")
        if num_layers <= 0:
            raise ValueError(f"num_layers must be > 0, got {num_layers}")
        if not (0.0 < min_multiplier <= max_multiplier):
            raise ValueError(
                f"invalid multipliers: min={min_multiplier}, max={max_multiplier}"
            )
        li = int(layer_idx)
        if li < 0 or li >= int(num_layers):
            raise ValueError(f"layer_idx {layer_idx} outside [0, {num_layers})")
        if num_layers == 1:
            multiplier = 1.0
        else:
            frac = li / float(num_layers - 1)
            multiplier = max_multiplier - (max_multiplier - min_multiplier) * frac
        floor = max(1, int(sink_size) + int(local_size) + 1)
        return max(floor, int(round(int(budget) * multiplier)))
    raise ValueError(f"unknown pyramid schedule={schedule!r}")


class PyramidKVPolicy(H2OPolicy):
    """Layer-local greedy policy with official PyramidKV-assigned budget."""

    name = "pyramidkv"

    def __init__(
        self,
        budget: int,
        sink_size: int,
        local_size: int,
        *,
        layer_idx: int,
        num_layers: int,
        n_buffer: float = 0.0,
        beta: int = OFFICIAL_PYRAMID_BETA,
        schedule: str = "official",
        # Deprecated linear kwargs retained only to fail loudly if passed.
        max_multiplier: float | None = None,
        min_multiplier: float | None = None,
    ):
        if max_multiplier is not None or min_multiplier is not None:
            raise ValueError(
                "Homemade linear PyramidKV multipliers are deprecated. "
                "Use official schedule (beta=20); see rankkv-pyramidkv-fair-protocol."
            )
        layer_budget = pyramidkv_layer_budget(
            budget,
            layer_idx,
            num_layers,
            sink_size=sink_size,
            local_size=local_size,
            beta=beta,
            schedule=schedule,
        )
        super().__init__(
            budget=layer_budget,
            sink_size=sink_size,
            local_size=local_size,
            n_buffer=n_buffer,
        )
        self.global_budget = int(budget)
        self.layer_idx = int(layer_idx)
        self.num_layers = int(num_layers)
        self.beta = int(beta)
        self.schedule = str(schedule)

    def _select_keep(self, scores: np.ndarray, t: int) -> np.ndarray:
        keep = super()._select_keep(scores, t)
        if self.last_select_stats is None:
            self.last_select_stats = {}
        self.last_select_stats.update(
            {
                "branch": "official_pyramidkv_topk",
                "pyramid_schedule": self.schedule,
                "pyramid_beta": self.beta,
                "pyramid_layer_idx": self.layer_idx,
                "pyramid_num_layers": self.num_layers,
                "pyramid_global_budget": self.global_budget,
                "pyramid_layer_budget": self.B,
                "pyramid_budget_multiplier": self.B / max(float(self.global_budget), 1.0),
            }
        )
        return keep


def load_pyramidkv_baseline():
    return PyramidKVPolicy
