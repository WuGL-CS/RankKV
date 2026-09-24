"""Collapse-faithful Ada-SnapKV (NeurIPS 2025 Feng et al. / FFY0/AdaKV).

Fair protocol: Ada Alg.2 allocates middle budget across heads; Snap-style pool
per head; collapse to 1D s_ada so bare and +G4 share the same layer mask.
+G4 must seed RankKV on the same s_ada (not raw mean-attn).
"""

from __future__ import annotations

import numpy as np

from baselines.h2o import H2OPolicy
from baselines.snapkv import _pool1d

OFFICIAL_ADA_KERNEL = 7
OFFICIAL_ADA_POOLING = "maxpool"
OFFICIAL_ADA_FLOOR_ALPHA = 0.5


def _redistribute_budget_to_target(
    budgets: np.ndarray,
    counts: np.ndarray,
    target_sum: int,
    cap: int,
) -> np.ndarray:
    """Same integer result as the old per-unit Python loop, in O(H).

    The legacy loop always adjusted the first eligible head in
    ``argsort(-(counts+1e-6))`` until that head hit 0 or ``cap``. Draining
    each head in that order is equivalent and avoids |diff| ≈ H·B iterations
    (Gov Qwen3-32B: ~4.5e5 Python steps per layer).
    """
    out = np.asarray(budgets, dtype=int).copy()
    diff = int(target_sum) - int(out.sum())
    if diff == 0:
        return out
    prefer = np.argsort(-(np.asarray(counts, dtype=float) + 1e-6))
    remaining = abs(diff)
    grow = diff > 0
    cap_i = int(cap)
    for hi in prefer:
        if remaining <= 0:
            break
        hi = int(hi)
        cur = int(out[hi])
        room = (cap_i - cur) if grow else cur
        if room <= 0:
            continue
        take = remaining if remaining < room else room
        out[hi] = cur + take if grow else cur - take
        remaining -= take
    return out


def ada_head_budgets(
    head_scores: np.ndarray,
    middle_budget: int,
    *,
    floor_alpha: float = OFFICIAL_ADA_FLOOR_ALPHA,
) -> np.ndarray:
    """Ada Algorithm 2 (+ floor mix) -> per-head middle budgets [H].

    k = H·B and floor_cap = α·B match FFY0/AdaKV ``AdaptiveSnapKVCluster``
    (not paper Alg.1's k=B). Collapse-to-1D then redistributes so
    ``sum(budgets) == B``. Do not change k/floor without a new run tag.
    """
    hs = np.asarray(head_scores, dtype=float)
    if hs.ndim != 2:
        raise ValueError(f"head_scores must be 2D [H,M], got shape {hs.shape}")
    h, m = hs.shape
    b = int(middle_budget)
    if h <= 0:
        raise ValueError("need at least one head")
    if b <= 0 or m <= 0:
        return np.zeros(h, dtype=int)
    if b >= m * h:
        return np.full(h, m, dtype=int)

    floor_ratio = float(floor_alpha)
    if not (0.0 <= floor_ratio <= 1.0):
        raise ValueError(f"floor_alpha must be in [0,1], got {floor_alpha}")
    floor_cap = int(b * floor_ratio)

    sorted_scores = np.take_along_axis(hs, np.argsort(-hs, axis=1), axis=1)
    flat = sorted_scores.reshape(-1)
    k = min(h * b, flat.size)
    top_idx = np.argpartition(-flat, kth=k - 1)[:k]
    head_ids = (top_idx // m).astype(int)
    counts = np.bincount(head_ids, minlength=h).astype(float)
    budgets = np.round(counts * (1.0 - floor_ratio) + float(floor_cap)).astype(int)
    budgets = np.clip(budgets, 0, m)
    return _redistribute_budget_to_target(budgets, counts, b, m)


def pool_heads(head_scores: np.ndarray, kernel_size: int, pooling: str) -> np.ndarray:
    hs = np.asarray(head_scores, dtype=float)
    if hs.ndim != 2:
        raise ValueError("head_scores must be [H, M]")
    # Vectorized reflect-pad + pool along last axis (same semantics as per-row `_pool1d`).
    k = int(kernel_size)
    if k <= 1:
        return hs.copy()
    pad = k // 2
    padded = np.pad(hs, ((0, 0), (pad, pad)), mode="reflect")
    # sliding_window_view: [H, M, k]
    windows = np.lib.stride_tricks.sliding_window_view(padded, k, axis=1)
    if pooling == "avgpool":
        return windows.mean(axis=-1)
    if pooling == "maxpool":
        return windows.max(axis=-1)
    raise ValueError(f"unsupported pooling={pooling!r}")


def collapse_ada_scores(
    head_scores: np.ndarray,
    head_budgets: np.ndarray,
) -> np.ndarray:
    """s_ada[i] = sum_h 1[i in TopK_h] * score[h, i]."""
    hs = np.asarray(head_scores, dtype=float)
    hb = np.asarray(head_budgets, dtype=int).reshape(-1)
    if hs.ndim != 2 or hb.shape[0] != hs.shape[0]:
        raise ValueError("head_scores [H,M] and head_budgets [H] required")
    h, m = hs.shape
    s = np.zeros(m, dtype=float)
    for hi in range(h):
        bh = int(hb[hi])
        if bh <= 0:
            continue
        if bh >= m:
            s += hs[hi]
            continue
        top = np.argpartition(-hs[hi], kth=bh - 1)[:bh]
        s[top] += hs[hi, top]
    return s


def ada_snap_collapse_from_heads(
    head_attn: np.ndarray,
    *,
    sink_size: int,
    local_size: int,
    budget: int,
    kernel_size: int = OFFICIAL_ADA_KERNEL,
    pooling: str = OFFICIAL_ADA_POOLING,
    floor_alpha: float = OFFICIAL_ADA_FLOOR_ALPHA,
) -> tuple[np.ndarray, dict]:
    """Collapse [H,T] head attn to s_ada [T] with protected ends boosted."""
    ha = np.asarray(head_attn, dtype=float)
    if ha.ndim != 2:
        raise ValueError(f"head_attn must be [H,T], got {ha.shape}")
    h, t = ha.shape
    sink = max(0, int(sink_size))
    local = max(0, int(local_size))
    B = int(budget)
    protected = set(range(min(sink, t))) | set(range(max(0, t - local), t))
    middle = [i for i in range(t) if i not in protected]
    s_ada = np.zeros(t, dtype=float)
    diag = {
        "ada_floor_alpha": float(floor_alpha),
        "ada_kernel": int(kernel_size),
        "ada_pooling": str(pooling),
        "ada_num_heads": int(h),
        "ada_middle": len(middle),
    }
    if not middle:
        for i in protected:
            s_ada[i] = 1.0
        diag["ada_head_budgets"] = []
        return s_ada, diag

    mid_idx = np.asarray(middle, dtype=int)
    pooled = pool_heads(ha[:, mid_idx], kernel_size, pooling)
    b_eff = max(0, B - len(protected))
    budgets = ada_head_budgets(pooled, b_eff, floor_alpha=floor_alpha)
    collapsed_mid = collapse_ada_scores(pooled, budgets)
    s_ada[mid_idx] = collapsed_mid
    prot_mass = float(collapsed_mid.max()) + 1.0 if collapsed_mid.size else 1.0
    for i in protected:
        s_ada[i] = prot_mass
    diag["ada_head_budgets"] = budgets.tolist()
    diag["ada_b_eff"] = int(b_eff)
    diag["ada_budget_sum"] = int(budgets.sum())
    return s_ada, diag


class AdaSnapKVPolicy(H2OPolicy):
    """Collapse-Ada bare arm: per-head cumulative -> s_ada -> top-k."""

    name = "ada_snapkv"

    def __init__(
        self,
        budget: int,
        sink_size: int,
        local_size: int,
        *,
        n_buffer: float = 0.0,
        kernel_size: int = OFFICIAL_ADA_KERNEL,
        pooling: str = OFFICIAL_ADA_POOLING,
        floor_alpha: float = OFFICIAL_ADA_FLOOR_ALPHA,
    ):
        super().__init__(
            budget=budget,
            sink_size=sink_size,
            local_size=local_size,
            n_buffer=n_buffer,
        )
        if pooling not in {"avgpool", "maxpool"}:
            raise ValueError(f"unsupported pooling={pooling!r}")
        self.kernel_size = int(kernel_size)
        self.pooling = str(pooling)
        self.floor_alpha = float(floor_alpha)
        self.cumulative_heads: np.ndarray | None = None
        self.cumulative_heads_t = None  # optional torch.Tensor on CUDA
        self._heads_storage = None  # over-allocated torch buffer; view is cumulative_heads_t
        self._heads_np_storage: np.ndarray | None = None
        self.last_s_ada: np.ndarray | None = None

    def _sync_heads_numpy_from_torch(self) -> np.ndarray:
        import torch

        if self.cumulative_heads_t is not None:
            self.cumulative_heads = self.cumulative_heads_t.detach().float().cpu().numpy()
        assert self.cumulative_heads is not None
        return self.cumulative_heads

    def _ensure_torch_heads_capacity(self, need_t: int, new) -> None:
        """Amortized growth: keep shape[1]==logical T via a storage view (no cat+1)."""
        import torch

        cur = self.cumulative_heads_t
        h = int(new.shape[0])
        prev_t = 0 if cur is None else int(cur.shape[1])
        storage = getattr(self, "_heads_storage", None)
        same_storage = (
            storage is not None
            and cur is not None
            and int(storage.shape[0]) == h
            and int(storage.shape[1]) >= int(need_t)
            and storage.device == new.device
            and storage.dtype == cur.dtype
            and cur.data_ptr() == storage.data_ptr()
        )
        if not same_storage:
            cap = int(need_t)
            if storage is not None:
                cap = max(cap, int(storage.shape[1]) * 2)
            cap = max(cap, prev_t, int(need_t))
            dtype = cur.dtype if cur is not None else new.dtype
            grown = torch.zeros((h, cap), device=new.device, dtype=dtype)
            if cur is not None and prev_t > 0:
                grown[:, :prev_t] = cur
            self._heads_storage = grown
        if int(need_t) > prev_t:
            self._heads_storage[:, prev_t:need_t] = 0
        self.cumulative_heads_t = self._heads_storage[:, :need_t]

    def _ensure_numpy_heads_capacity(self, need_t: int, h: int) -> None:
        cur = self.cumulative_heads
        prev_t = 0 if cur is None else int(cur.shape[1])
        storage = getattr(self, "_heads_np_storage", None)
        same_storage = (
            storage is not None
            and cur is not None
            and storage.shape[0] == h
            and storage.shape[1] >= int(need_t)
            and np.shares_memory(cur, storage)
        )
        if not same_storage:
            cap = int(need_t)
            if storage is not None:
                cap = max(cap, int(storage.shape[1]) * 2)
            cap = max(cap, prev_t, int(need_t))
            grown = np.zeros((h, cap), dtype=float)
            if cur is not None and prev_t > 0:
                grown[:, :prev_t] = cur
            self._heads_np_storage = grown
        if int(need_t) > prev_t:
            self._heads_np_storage[:, prev_t:need_t] = 0.0
        self.cumulative_heads = self._heads_np_storage[:, :need_t]

    def _accumulate_heads(self, new) -> int:
        """Accumulate new attn ([T]/[H,T] numpy or torch) into head buffers. Returns T."""
        import torch

        if isinstance(new, torch.Tensor):
            if self.cumulative_heads_t is None:
                if self.cumulative_heads is not None:
                    self.cumulative_heads_t = torch.as_tensor(
                        self.cumulative_heads, device=new.device, dtype=new.dtype
                    )
                    self._heads_storage = None
                else:
                    self.cumulative_heads_t = new.detach().clone()
                    self._heads_storage = None
                    return int(self.cumulative_heads_t.shape[1])
            h, prev_t = self.cumulative_heads_t.shape
            if new.ndim == 1:
                raise ValueError("torch path expects [H, T]")
            if new.shape[0] != h:
                raise ValueError(f"head dim {new.shape[0]} != {h}")
            if new.shape[1] == prev_t + 1:
                self._ensure_torch_heads_capacity(prev_t + 1, new)
                self.cumulative_heads_t.add_(new.to(dtype=self.cumulative_heads_t.dtype))
            elif new.shape[1] == prev_t:
                acc = new.to(dtype=self.cumulative_heads_t.dtype)
                try:
                    self.cumulative_heads_t.add_(acc)
                except RuntimeError:
                    self.cumulative_heads_t = self.cumulative_heads_t + acc
                    self._heads_storage = None
            else:
                raise ValueError(
                    f"2D attn T={new.shape[1]} incompatible with cache {prev_t}"
                )
            return int(self.cumulative_heads_t.shape[1])

        new = np.asarray(new, dtype=float)
        if self.cumulative_heads is None:
            if new.ndim == 1:
                self.cumulative_heads = new.reshape(1, -1).copy()
            else:
                self.cumulative_heads = new.copy()
            self._heads_np_storage = None
            return int(self.cumulative_heads.shape[1])
        h, prev_t = self.cumulative_heads.shape
        if new.ndim == 1:
            if new.shape[0] == prev_t + 1:
                self._ensure_numpy_heads_capacity(prev_t + 1, h)
                self.cumulative_heads += new.reshape(1, -1)
            elif new.shape[0] == prev_t:
                self.cumulative_heads += new.reshape(1, -1)
            else:
                raise ValueError(
                    f"1D attn len {new.shape[0]} incompatible with cache {prev_t}"
                )
        elif new.ndim == 2:
            if new.shape[0] != h:
                raise ValueError(f"head dim {new.shape[0]} != {h}")
            if new.shape[1] == prev_t + 1:
                self._ensure_numpy_heads_capacity(prev_t + 1, h)
                self.cumulative_heads += new
            elif new.shape[1] == prev_t:
                self.cumulative_heads += new
            else:
                raise ValueError(
                    f"2D attn T={new.shape[1]} incompatible with cache {prev_t}"
                )
        else:
            raise ValueError(f"unsupported attn shape {new.shape}")
        return int(self.cumulative_heads.shape[1])

    def initialize(self, prefill_attn_per_key: np.ndarray, **_) -> np.ndarray:
        attn = np.asarray(prefill_attn_per_key, dtype=float)
        if attn.ndim == 1:
            self.cumulative_heads = attn.reshape(1, -1).copy()
        elif attn.ndim == 2:
            self.cumulative_heads = attn.copy()
        else:
            raise ValueError(f"expected [T] or [H,T], got {attn.shape}")
        self.cumulative_heads_t = None
        self._heads_storage = None
        self._heads_np_storage = None
        t = self.cumulative_heads.shape[1]
        s_ada, diag = ada_snap_collapse_from_heads(
            self.cumulative_heads,
            sink_size=self.sink_size,
            local_size=self.local_size,
            budget=self.B,
            kernel_size=self.kernel_size,
            pooling=self.pooling,
            floor_alpha=self.floor_alpha,
        )
        self.cumulative = s_ada.copy()
        self.last_s_ada = s_ada
        keep = np.ones(t, dtype=bool)
        if t > self.B_max:
            keep = self._select_keep(s_ada, t)
        self.keep_mask = keep
        self.last_select_stats = dict(diag)
        self.last_select_stats["branch"] = "ada_snapkv_init"
        return keep

    def step(self, new_attn_to_cache) -> np.ndarray:
        if self.keep_mask is None:
            raise RuntimeError("policy not initialized")
        if self.cumulative_heads is None and self.cumulative_heads_t is None:
            raise RuntimeError("policy not initialized")
        t = self._accumulate_heads(new_attn_to_cache)
        if self.keep_mask.shape[0] < t:
            self.keep_mask = np.append(self.keep_mask, True)
        if int(self.keep_mask.sum()) <= self.B_max:
            if self.cumulative is not None and self.cumulative.shape[0] < t:
                self.cumulative = np.append(self.cumulative, 0.0)
            return self.keep_mask

        heads_np = self._sync_heads_numpy_from_torch()
        s_ada, diag = ada_snap_collapse_from_heads(
            heads_np,
            sink_size=self.sink_size,
            local_size=self.local_size,
            budget=self.B,
            kernel_size=self.kernel_size,
            pooling=self.pooling,
            floor_alpha=self.floor_alpha,
        )
        self.cumulative = s_ada.copy()
        self.last_s_ada = s_ada
        self.keep_mask = self._select_keep(s_ada, t)
        if self.last_select_stats is None:
            self.last_select_stats = {}
        self.last_select_stats.update(diag)
        self.last_select_stats["branch"] = "ada_snapkv_step"
        return self.keep_mask

    def _select_keep(self, scores: np.ndarray, t: int) -> np.ndarray:
        keep = self._seed_keep_from_score(scores, t)
        if self.last_select_stats is None:
            self.last_select_stats = {}
        self.last_select_stats.update(
            {
                "ada_floor_alpha": self.floor_alpha,
                "ada_kernel": self.kernel_size,
                "ada_pooling": self.pooling,
            }
        )
        return keep


class AdaSnapRankKVPolicy:
    """Ada-Snap + RankKV G4: same s_ada seed as bare Ada; micro = RankKV.

    Owns an inner RankKVPolicy; feeds collapsed Ada scores so S*/NDCG use
    s_ada (not raw mean-attn).
    """

    name = "ada_snap_rankkv"

    def __init__(self, *, rankkv_policy, **ada_kwargs):
        from eval.dynamic_policies import RankKVPolicy

        if not isinstance(rankkv_policy, RankKVPolicy):
            raise TypeError("rankkv_policy must be RankKVPolicy")
        self.inner = rankkv_policy
        self.kernel_size = int(ada_kwargs.get("kernel_size", OFFICIAL_ADA_KERNEL))
        self.pooling = str(ada_kwargs.get("pooling", OFFICIAL_ADA_POOLING))
        self.floor_alpha = float(ada_kwargs.get("floor_alpha", OFFICIAL_ADA_FLOOR_ALPHA))
        self.cumulative_heads: np.ndarray | None = None
        self.cumulative_heads_t = None
        self._heads_storage = None
        self._heads_np_storage: np.ndarray | None = None
        self.last_s_ada: np.ndarray | None = None

    @property
    def B(self):
        return self.inner.B

    @property
    def B_max(self):
        return self.inner.B_max

    @property
    def sink_size(self):
        return self.inner.sink_size

    @property
    def local_size(self):
        return self.inner.local_size

    @property
    def cumulative(self):
        return self.inner.cumulative

    @cumulative.setter
    def cumulative(self, value):
        self.inner.cumulative = value

    @property
    def keep_mask(self):
        return self.inner.keep_mask

    @keep_mask.setter
    def keep_mask(self, value):
        self.inner.keep_mask = value

    @property
    def last_select_stats(self):
        return self.inner.last_select_stats

    @last_select_stats.setter
    def last_select_stats(self, value):
        self.inner.last_select_stats = value

    def set_value_scores(self, value_scores):
        return self.inner.set_value_scores(value_scores)

    def set_surf_scores(self, surf_scores):
        return self.inner.set_surf_scores(surf_scores)

    def set_risk_scores(self, risk_scores):
        return self.inner.set_risk_scores(risk_scores)

    def _sync_heads_numpy_from_torch(self) -> np.ndarray:
        if self.cumulative_heads_t is not None:
            self.cumulative_heads = self.cumulative_heads_t.detach().float().cpu().numpy()
        assert self.cumulative_heads is not None
        return self.cumulative_heads

    def _accumulate_heads(self, new) -> int:
        # Reuse bare-arm logic via a temporary helper on AdaSnapKVPolicy methods.
        return AdaSnapKVPolicy._accumulate_heads(self, new)

    def _ensure_torch_heads_capacity(self, need_t: int, new) -> None:
        return AdaSnapKVPolicy._ensure_torch_heads_capacity(self, need_t, new)

    def _ensure_numpy_heads_capacity(self, need_t: int, h: int) -> None:
        return AdaSnapKVPolicy._ensure_numpy_heads_capacity(self, need_t, h)

    def initialize(self, prefill_attn_per_key: np.ndarray, **kwargs) -> np.ndarray:
        attn = np.asarray(prefill_attn_per_key, dtype=float)
        if attn.ndim == 1:
            self.cumulative_heads = attn.reshape(1, -1).copy()
        elif attn.ndim == 2:
            self.cumulative_heads = attn.copy()
        else:
            raise ValueError(f"expected [T] or [H,T], got {attn.shape}")
        self.cumulative_heads_t = None
        self._heads_storage = None
        self._heads_np_storage = None
        s_ada, diag = ada_snap_collapse_from_heads(
            self.cumulative_heads,
            sink_size=self.inner.sink_size,
            local_size=self.inner.local_size,
            budget=self.inner.B,
            kernel_size=self.kernel_size,
            pooling=self.pooling,
            floor_alpha=self.floor_alpha,
        )
        self.last_s_ada = s_ada
        keep = self.inner.initialize(s_ada, **kwargs)
        if self.inner.last_select_stats is None:
            self.inner.last_select_stats = {}
        self.inner.last_select_stats.update(diag)
        self.inner.last_select_stats["branch"] = "ada_snap_rankkv_init"
        return keep

    def step(self, new_attn_to_cache) -> np.ndarray:
        if self.inner.keep_mask is None:
            raise RuntimeError("policy not initialized")
        if self.cumulative_heads is None and self.cumulative_heads_t is None:
            raise RuntimeError("policy not initialized")
        t = self._accumulate_heads(new_attn_to_cache)
        if self.inner.keep_mask.shape[0] < t:
            self.inner.keep_mask = np.append(self.inner.keep_mask, True)
        if self.inner.value_scores is not None and self.inner.value_scores.shape[0] < t:
            self.inner.value_scores = np.append(self.inner.value_scores, 0.0)

        if int(self.inner.keep_mask.sum()) <= self.inner.B_max:
            if self.inner.cumulative is not None and self.inner.cumulative.shape[0] < t:
                self.inner.cumulative = np.append(self.inner.cumulative, 0.0)
            return self.inner.keep_mask

        heads_np = self._sync_heads_numpy_from_torch()
        s_ada, diag = ada_snap_collapse_from_heads(
            heads_np,
            sink_size=self.inner.sink_size,
            local_size=self.inner.local_size,
            budget=self.inner.B,
            kernel_size=self.kernel_size,
            pooling=self.pooling,
            floor_alpha=self.floor_alpha,
        )
        self.last_s_ada = s_ada
        self.inner.cumulative = s_ada.copy()
        self.inner.keep_mask = self.inner._select_keep(s_ada, t)
        if self.inner.last_select_stats is None:
            self.inner.last_select_stats = {}
        self.inner.last_select_stats.update(diag)
        self.inner.last_select_stats["branch"] = "ada_snap_rankkv_step"
        return self.inner.keep_mask


def load_ada_snapkv_baseline():
    return AdaSnapKVPolicy
