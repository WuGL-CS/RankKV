"""Diagnostic capture and layer-picking for RankKV eviction foam visualizations."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from rankkv.adaptive_delta import DELTA_TIERS_V2

DELTA_POLL_ORDER: tuple[float, ...] = tuple(DELTA_TIERS_V2)
MAX_PER_TIER_PER_ROUND = 2
TARGET_FIGS_PER_SAMPLE = 8
DELTA_TIER_EPS = 1e-4


def _delta_tier_key(delta_layer: float) -> float | None:
    for tier in DELTA_POLL_ORDER:
        if abs(float(delta_layer) - float(tier)) <= DELTA_TIER_EPS:
            return float(tier)
    return None


def _protected_indices(sink_size: int, local_size: int, t: int) -> set[int]:
    sink = set(range(min(int(sink_size), t)))
    local = set(range(max(0, t - int(local_size)), t))
    return sink | local


@dataclass
class EvictionVizCollector:
    """Accumulates per-layer prefill snapshots for one sample."""

    sample_id: str
    layers: dict[int, dict[str, Any]] = field(default_factory=dict)

    def record_layer(
        self,
        *,
        layer_idx: int,
        policy: object,
        keep_mask: np.ndarray,
        token_ids: list[int],
        sink_size: int,
        local_size: int,
        budget: int,
    ) -> None:
        cumulative = getattr(policy, "cumulative", None)
        if cumulative is None:
            return
        a_full = np.asarray(cumulative, dtype=float)
        v_raw = getattr(policy, "value_scores", None)
        if v_raw is None:
            v_full = np.zeros_like(a_full)
        else:
            v_full = np.asarray(v_raw, dtype=float)
            if v_full.shape[0] < a_full.shape[0]:
                v_full = np.pad(v_full, (0, a_full.shape[0] - v_full.shape[0]))
            elif v_full.shape[0] > a_full.shape[0]:
                v_full = v_full[: a_full.shape[0]]

        keep = np.asarray(keep_mask, dtype=bool)
        t = int(a_full.shape[0])
        if keep.shape[0] != t:
            m = min(keep.shape[0], t)
            fixed = np.zeros(t, dtype=bool)
            fixed[:m] = keep[:m]
            keep = fixed

        protected = _protected_indices(sink_size, local_size, t)
        middle = [i for i in range(t) if i not in protected]
        b_eff = max(0, int(budget) - len(protected))

        s_star_local: list[int] = []
        chosen_local: list[int] = []
        if middle and b_eff > 0:
            a_mid = a_full[middle]
            if len(middle) <= b_eff:
                s_star_local = list(range(len(middle)))
                chosen_local = [j for j in range(len(middle)) if keep[middle[j]]]
            else:
                s_star_local = np.argpartition(a_mid, -b_eff)[-b_eff:].tolist()
                s_star_local = sorted(int(x) for x in s_star_local)
                chosen_local = [j for j in range(len(middle)) if keep[middle[j]]]

        stats = dict(getattr(policy, "last_select_stats", None) or {})
        if "delta_layer" not in stats and hasattr(policy, "delta"):
            stats["delta_layer"] = float(getattr(policy, "delta", 0.9))

        tok = list(token_ids)
        if len(tok) < t:
            tok = tok + [0] * (t - len(tok))
        elif len(tok) > t:
            tok = tok[:t]

        self.layers[int(layer_idx)] = {
            "layer_idx": int(layer_idx),
            "seq_len": t,
            "sink_size": int(sink_size),
            "local_size": int(local_size),
            "budget": int(budget),
            "b_eff": int(b_eff),
            "a_full": a_full.tolist(),
            "v_full": v_full.tolist(),
            "keep_mask": keep.astype(bool).tolist(),
            "middle_indices": [int(x) for x in middle],
            "s_star_local": [int(x) for x in s_star_local],
            "chosen_local": [int(x) for x in chosen_local],
            "token_ids": [int(x) for x in tok],
            "stats": {k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in stats.items()},
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "n_layers": len(self.layers),
            "layers": {str(k): v for k, v in sorted(self.layers.items())},
        }

    def save(self, path: Path | str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path | str) -> EvictionVizCollector:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        col = cls(sample_id=str(data.get("sample_id", "")))
        for k, v in (data.get("layers") or {}).items():
            col.layers[int(k)] = v
        return col


def pick_layers_for_sample(
    snapshot: dict[str, Any] | EvictionVizCollector,
    *,
    target: int = TARGET_FIGS_PER_SAMPLE,
    max_per_tier: int = MAX_PER_TIER_PER_ROUND,
) -> list[dict[str, Any]]:
    """Poll δ tiers 1.0→0.95→0.90→0.85; up to 2 layers per tier per round until *target*."""
    if isinstance(snapshot, EvictionVizCollector):
        layers = snapshot.layers
    else:
        layers = {int(k): v for k, v in (snapshot.get("layers") or {}).items()}

    buckets: dict[float, list[dict[str, Any]]] = {t: [] for t in DELTA_POLL_ORDER}
    for layer_idx in sorted(layers):
        row = layers[layer_idx]
        stats = row.get("stats") or {}
        delta = float(stats.get("delta_layer", stats.get("delta", 0.0)))
        tier = _delta_tier_key(delta)
        if tier is None:
            continue
        entry = {
            "layer_idx": int(layer_idx),
            "delta_layer": tier,
            "ndcg_final": float(stats.get("ndcg_final", stats.get("set_ndcg", 1.0))),
            "set_ndcg": float(stats.get("set_ndcg", stats.get("ndcg_final", 1.0))),
            "mu_star": float(stats.get("mu_star", 0.0)),
            "swap_count": int(stats.get("swap_count", 0)),
            "keep_gini": float(stats.get("keep_gini", 0.0)),
            "branch": str(stats.get("branch", "")),
        }
        buckets[tier].append(entry)

    for tier in DELTA_POLL_ORDER:
        buckets[tier].sort(
            key=lambda x: (-x["swap_count"], -x["keep_gini"], x["layer_idx"])
        )

    picked: list[dict[str, Any]] = []
    picked_ids: set[int] = set()
    tier_counts: dict[float, int] = {t: 0 for t in DELTA_POLL_ORDER}

    while len(picked) < target:
        progress = False
        for tier in DELTA_POLL_ORDER:
            if len(picked) >= target:
                break
            if tier_counts[tier] >= max_per_tier:
                continue
            candidates = [c for c in buckets[tier] if c["layer_idx"] not in picked_ids]
            if not candidates:
                continue
            take = min(max_per_tier - tier_counts[tier], target - len(picked), len(candidates))
            for c in candidates[:take]:
                picked.append(c)
                picked_ids.add(c["layer_idx"])
                tier_counts[tier] += 1
                progress = True
        if not progress:
            break
        tier_counts = {t: 0 for t in DELTA_POLL_ORDER}

    return picked


def figure_filename(delta_layer: float, layer_idx: int) -> str:
    tier = _delta_tier_key(delta_layer) or float(delta_layer)
    return f"d{int(round(tier * 100)):03d}_L{int(layer_idx):02d}.png"
