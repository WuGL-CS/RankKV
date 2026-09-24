"""H2O baseline: Heavy-Hitter Oracle (real, decode-time dynamic).

Reference: Zhang et al., NeurIPS 2023, "H2O: Heavy-Hitter Oracle for Efficient
Generative Inference of Large Language Models" (arXiv:2306.14048).

This is the **algorithm-faithful** policy used by ``rankkv.eval.real_dynamic``.
It is paired with **physical KV cache surgery** (``DynamicCache.key_cache`` /
``value_cache`` are sliced via ``index_select`` on the seq dimension), so the
underlying KV cache really shrinks during decode — no ``attention_mask=-inf``
hacks. This is what makes the regime apples-to-apples with the original H2O.

Policy summary:

- Cumulative attention scoring: at each decode step, the new query's attention
  to all currently-cached keys is added to a running accumulator.
- Eviction trigger: whenever the cache size exceeds ``B_max = floor(B*(1+n))``,
  drop the lowest-cumulative-attention tokens from the *middle* region. Sink
  (first ``sink_size``) and local (last ``local_size``) positions are protected
  by default, matching StreamingLLM-style protection adopted by the official
  H2O code.
- Layer scope: this policy maintains *one* keep mask shared across layers
  (global eviction). Per-layer / per-head eviction is a follow-up.
"""

from __future__ import annotations

from eval.dynamic_policies import _BasePolicy


class H2OPolicy(_BasePolicy):
    name: str = "h2o"

    def __init__(self, budget: int, sink_size: int, local_size: int, n_buffer: float = 0.1):
        super().__init__(budget=budget, sink_size=sink_size, local_size=local_size, n_buffer=n_buffer)
