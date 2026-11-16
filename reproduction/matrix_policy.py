"""Experiment-only host-preserving selectors; production and old campaigns stay immutable."""
import hashlib
import numpy as np

from criticalkv_policy import critical_selection
from fixed_lambda_policy import fixed_selection


def projected_norm(values, weight, num_heads, *, token_chunk=128, head_chunk=8):
    """Official GQA V@Wo L1; rectangular Wo and bounded temporary allocation.

    Return [batch, KV_heads, tokens], averaging query heads within each GQA group.
    Matmul uses model dtype; norms and means accumulate in float32.
    """
    import torch
    b, nk, length, dim = values.shape
    if num_heads % nk or weight.ndim != 2 or weight.shape[1] != num_heads * dim:
        raise ValueError('Invalid GQA/output projection dimensions')
    wo = weight.T.reshape(num_heads, dim, weight.shape[0])
    group = num_heads // nk
    output = torch.zeros((b, nk, length), dtype=torch.float32, device=values.device)
    # Avoid materializing [all_heads, chunk, hidden] on Qwen3.
    for ts in range(0, length, token_chunk):
        te = min(ts + token_chunk, length)
        norms = []
        for hs in range(0, num_heads, head_chunk):
            he = min(hs + head_chunk, num_heads)
            kv = torch.arange(hs, he, device=values.device) // group
            v = values[:, kv, ts:te]
            z = torch.matmul(v, wo[hs:he].unsqueeze(0))
            norms.append(z.float().abs().sum(-1))
        output[:, :, ts:te] = torch.cat(norms, dim=1).reshape(b, nk, group, te-ts).mean(2)
    if not torch.isfinite(output).all():
        raise ValueError('Nonfinite projected norm')
    return output


def host_scores(scores, host, sink, local):
    a = np.asarray(scores, float).copy()
    if host == 'snap':
        from baselines.snapkv import _pool1d, OFFICIAL_SNAPKV_KERNEL, OFFICIAL_SNAPKV_POOLING
        protected = set(range(min(sink, len(a)))) | set(range(max(0, len(a)-local), len(a)))
        mid = np.array([i for i in range(len(a)) if i not in protected], int)
        a[mid] = _pool1d(a[mid], OFFICIAL_SNAPKV_KERNEL, OFFICIAL_SNAPKV_POOLING)
    return a


def attention_keep(a, budget, sink, local, host):
    t = len(a)
    protected = set(range(min(sink, t))) | set(range(max(0, t-local), t))
    if t > budget and len(protected) > budget:
        raise ValueError('Protected region exceeds budget')
    mid = np.array([i for i in range(t) if i not in protected], int)
    b = min(max(0, budget-len(protected)), len(mid))
    keep = np.zeros(t, bool)
    keep[list(protected)] = True
    if b:
        # Preserve each bare host's tie rule, especially SnapKV argsort.
        ix = np.argsort(-a[mid])[:b] if host == 'snap' else np.argpartition(a[mid], -b)[-b:]
        keep[mid[ix]] = True
    return keep


def value_keep(a, v, budget, sink, local):
    t = len(a)
    protect = set(range(min(sink, t))) | set(range(max(0, t-local), t))
    if t > budget and len(protect) > budget:
        raise ValueError('Protected region exceeds budget')
    mid = np.array([i for i in range(t) if i not in protect], int)
    if len(mid) and mid[-1] >= len(v):
        raise ValueError('Missing value for eligible token')
    b = min(max(0, budget-len(protect)), len(mid))
    keep = np.zeros(t, bool)
    keep[list(protect)] = True
    if b:
        # Exact finite-objective limit: v first, a for equal v, position last.
        ix = np.lexsort((mid, -a[mid], -np.asarray(v)[mid]))[:b]
        keep[mid[ix]] = True
    return keep


def install(job, callback):
    import torch
    import eval.real_dynamic as rd
    import eval.dynamic_policies as dp
    from matrix_common import STRATEGIES
    original_factory = rd._policy_factory
    host, arm = job['host'], job['arm']
    evidence_layers = {0, job['num_layers']//2, job['num_layers']-1}

    class MatrixPolicy(dp.RankKVPolicy):
        def initialize(self, prefill_attn_per_key, v_override=None, **kwargs):
            if arm == 'criticalkv':
                self.value_scores = np.asarray(v_override, float)
                return dp._BasePolicy.initialize(self, prefill_attn_per_key)
            return super().initialize(prefill_attn_per_key, v_override=v_override, **kwargs)

        def _select_keep(self, scores, t):
            a = host_scores(scores, host, self.sink_size, self.local_size)
            if t != len(a) or self.freq_gamma or self.shuffle_v:
                raise ValueError('Unexpected selector modifier')
            baseline = attention_keep(a, self.B, self.sink_size, self.local_size, host)
            if arm == 'g4':
                keep = super()._select_keep(a, t)
                event = dict(self.last_select_stats or {})
            elif arm == 'host' or (arm == 'fixed_lambda' and job['lambda'] == 0) or (
                    arm == 'criticalkv' and job['first_stage_ratio'] == 1):
                keep, event = baseline, {}
            elif arm == 'fixed_lambda':
                keep, event = fixed_selection(a, self.value_scores, self.B, self.sink_size,
                                               self.local_size, job['lambda'])
                event = event or {}
            elif arm == 'value':
                keep = value_keep(a, self.value_scores, self.B, self.sink_size, self.local_size)
                event = {}
            elif arm == 'criticalkv':
                keep, event = critical_selection(a, self.value_scores, self.B, self.sink_size,
                                                 self.local_size, job['first_stage_ratio'], job['epsilon'])
            else:
                raise ValueError(arm)
            if keep.sum() != min(t, self.B):
                raise ValueError('Retained budget mismatch')
            protected = self._protected_indices(t)
            mid = np.array([i for i in range(t) if i not in protected], int)
            denom = a[mid][baseline[mid]].sum()
            coverage = float(a[mid][keep[mid]].sum()/denom) if denom > 0 else 1.
            event.update(method=arm, host=host, layer_idx=self.matrix_layer, budget=self.B,
                         selected_count=int(keep.sum()), candidate_count=t,
                         keep_sha256=hashlib.sha256(keep.tobytes()).hexdigest(),
                         signal='snap_pooled' if host == 'snap' else 'ada_collapse' if host == 'ada' else 'cumulative_attention',
                         solver_calls=int(arm == 'g4'), floor_enforced=arm == 'g4')
            if arm != 'g4':
                event.update(ndcg_final=coverage, set_ndcg=coverage, ndcg_violation_flag=False,
                             mu_star=job.get('lambda', 0.) if arm == 'fixed_lambda' else 0.,
                             branch='matrix_'+arm, bisect_iters=0, expand_steps=0)
            self.last_select_stats = event
            self.matrix_events = getattr(self, 'matrix_events', 0) + 1
            if self.matrix_events <= 2 and self.matrix_layer in evidence_layers:
                event = dict(event, attention=a.tolist(), selected=np.flatnonzero(keep).tolist(),
                             values=self.value_scores.tolist() if self.value_scores is not None else [],
                             sink=self.sink_size, local=self.local_size)
            callback(event)
            return keep

    def factory(**kw):
        if kw['strategy'] != STRATEGIES[host]:
            return original_factory(**kw)
        args = dict(budget=kw['budget'], sink_size=kw['sink_size'], local_size=kw['local_size'],
                    n_buffer=kw['overflow_ratio'], ndcg_mode='set',
                    delta_mode=kw['delta_mode'] if arm == 'g4' else 'fixed', delta=kw['delta'],
                    gini_bin_edges=kw['gini_bin_edges'], delta_tiers=kw['delta_tiers'])
        if host == 'pyramid':
            args['budget'] = rd.pyramidkv_layer_budget(kw['budget'], kw['layer_idx'], kw['num_layers'],
                                                     sink_size=kw['sink_size'], local_size=kw['local_size'])
        pol = MatrixPolicy(**args)
        pol.matrix_layer = kw['layer_idx']
        if host == 'ada':
            return rd.AdaSnapRankKVPolicy(rankkv_policy=pol, floor_alpha=rd.OFFICIAL_ADA_FLOOR_ALPHA)
        return pol

    rd._policy_factory = factory
    if host == 'ada':
        old_accumulate = rd._accumulate_prefill_heads_torch
        def accumulate(prefill_t, layer_idx, heads):
            return old_accumulate(prefill_t, layer_idx, heads.to(dtype=torch.float64))
        rd._accumulate_prefill_heads_torch = accumulate
    if arm == 'criticalkv':
        def hooks(model):
            handles, current = [], {}
            def make(li):
                def hook(module, args, kwargs):
                    hs = kwargs.get('hidden_states', args[0] if args else None)
                    if hs is None:
                        raise ValueError('Missing hidden states')
                    b, t, _ = hs.shape
                    nh, nk = module.config.num_attention_heads, module.config.num_key_value_heads
                    dim = module.v_proj.out_features // nk
                    if b != 1:
                        raise ValueError('Only single-prompt inference supported')
                    with torch.no_grad():
                        v = module.v_proj(hs).view(b, t, nk, dim).transpose(1, 2)
                        if job['model'] == 'llama8b':
                            # Preserve the exact previously accepted Llama kernel/chunk path.
                            from criticalkv_policy import projected_norm as legacy_norm
                            norm = legacy_norm(v, module.o_proj.weight, nh)
                        else:
                            norm = projected_norm(v, module.o_proj.weight, nh)
                        current[li] = norm.mean(1).squeeze(0).detach()
                return hook
            for li, layer in enumerate(model.model.layers):
                handles.append(layer.self_attn.register_forward_pre_hook(make(li), with_kwargs=True))
            return handles, current
        rd._install_vnorm_hooks = hooks
        def values(**kw):
            return np.asarray(kw['per_layer_vnorm'][kw['layer_idx']], float), 'critical_projected_l1_raw_head_mean'
        rd._build_rankkv_values_lazy = values
    if arm != 'g4':
        def forbidden(*args, **kwargs):
            raise RuntimeError('Coverage solver called by control arm')
        dp.rankkv_single_layer = forbidden
