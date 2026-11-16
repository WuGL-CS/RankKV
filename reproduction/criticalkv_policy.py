"""Explicit layer-shared, dynamic adaptation of CriticalKV; never the native press.

The official projected-value signal is retained. Attention source, protection,
head aggregation, and compression schedule follow the frozen matched H2O scene.
All patches are confined to the disposable generation subprocess.
"""
import hashlib
import numpy as np

METHOD = 'criticalkv_dynamic_adapted'


def projected_norm(values, weight, num_heads, *, chunk_size=256):
    """Official per-query-head V W_O L1, then GQA-group and KV-head means.

values: [batch, kv_heads, tokens, head_dim]; weight: o_proj [hidden, hidden].
The matmul uses model dtype; L1 accumulation/averaging use float32 to avoid
half-precision overflow. No min-max scaling or surface signal is applied.
"""
    import torch
    b, kvheads, length, dim = values.shape
    if num_heads % kvheads or weight.shape != (num_heads*dim, num_heads*dim):
        raise ValueError('Invalid GQA/output projection dimensions')
    wo = weight.T.reshape(num_heads, dim, num_heads*dim)
    group = num_heads // kvheads
    output = torch.empty((b, kvheads, length), dtype=torch.float32, device=values.device)
    for start in range(0, length, chunk_size):
        expanded = values[:,:,start:start+chunk_size].repeat_interleave(group,dim=1)
        z = torch.matmul(expanded,wo.unsqueeze(0))
        norms = z.float().abs().sum(-1)
        output[:,:,start:start+chunk_size] = norms.reshape(b,kvheads,group,-1).mean(2)
    if not torch.isfinite(output).all():
        raise ValueError('Nonfinite projected norm')
    return output


def critical_selection(scores, projected, budget, sink, local, ratio=.5, epsilon=1e-4):
    a, p = np.asarray(scores, float), np.asarray(projected, float)
    if a.ndim != 1 or p.ndim != 1 or budget <= 0 or not 0 <= ratio <= 1 or epsilon < 0:
        raise ValueError('Invalid CriticalKV inputs')
    if not np.isfinite(a).all() or not np.isfinite(p).all() or (a < 0).any() or (p < 0).any():
        raise ValueError('Invalid signal')
    t = len(a)
    protected = set(range(min(sink,t))) | set(range(max(0,t-local),t))
    if len(protected) > budget and t > budget:
        raise ValueError('Protected region exceeds budget')
    middle = np.array([i for i in range(t) if i not in protected], int)
    if len(middle) and middle[-1] >= len(p):
        raise ValueError('Missing projection for eligible token')
    keep = np.zeros(t, bool); keep[list(protected)] = True
    b = min(max(0,budget-len(protected)), len(middle))
    am = a[middle]
    normalized = a/a.sum() if a.sum() > 0 else np.zeros_like(a)
    score = (normalized[middle] + epsilon) * p[middle]
    baseline = np.argpartition(am,-b)[-b:] if b else np.array([],int)
    n1 = int(b*ratio)
    first = np.argpartition(am,-n1)[-n1:] if n1 else np.array([],int)
    remaining = np.setdiff1d(np.arange(len(middle)),first)
    n2 = b-n1
    second = remaining[np.argpartition(score[remaining],-n2)[-n2:]] if n2 else np.array([],int)
    chosen = np.concatenate([first,second]); keep[middle[chosen]] = True
    if keep.sum() != min(budget,t):
        raise ValueError('Invalid retained budget')
    if ratio == 1 and set(chosen) != set(baseline):
        raise ValueError('Identity branch differs from H2O')
    others = np.setdiff1d(remaining,second)
    if n2 and len(others) and score[second].min() < score[others].max():
        raise ValueError('Stage two violates top-k')
    coverage = float(am[chosen].sum()/am[baseline].sum()) if b and am[baseline].sum()>0 else 1.
    swaps = len(np.setdiff1d(chosen,baseline))
    event = dict(method=METHOD, first_stage_ratio=ratio, epsilon=epsilon,
        selected_count=int(keep.sum()),protected_count=len(protected),budget_eff=b,
        stage1_count=n1,stage2_count=n2,candidate_count=t,
        attention_sum=float(a.sum()),normalized_sum=float(normalized.sum()),
        projection_min=float(p[middle].min()) if len(middle) else None,
        projection_max=float(p[middle].max()) if len(middle) else None,
        floor_enforced=False,solver_calls=0,bisect_iters=0,expand_steps=0,
        mu_star=0.,ndcg_final=coverage,set_ndcg=coverage,ndcg_violation_flag=False,
        branch=METHOD,ndcg_mode='set',swap_count=swaps,pool_size=len(middle)-b,
        swap_ratio=swaps/max(1,len(middle)-b),keep_div=swaps/max(1,b),
        keep_sha256=hashlib.sha256(keep.tobytes()).hexdigest())
    return keep,event


def install(ratio, callback, *, evidence_events=2):
    """Use existing orchestration, but replace both signal and selector explicitly."""
    import torch
    import eval.real_dynamic as rd
    import eval.dynamic_policies as dp
    original_factory = rd._policy_factory
    projection_checks = []

    class CriticalPolicy(dp.RankKVPolicy):
        def initialize(self, prefill_attn_per_key, v_override=None, **kwargs):
            self.value_scores = np.asarray(v_override,float)
            return dp._BasePolicy.initialize(self,prefill_attn_per_key)

        def _select_keep(self,scores,t):
            if t != len(scores) or self.delta_mode != 'fixed' or self.freq_gamma or self.shuffle_v:
                raise ValueError('Unexpected policy modifiers')
            keep,event=critical_selection(scores,self.value_scores,self.B,self.sink_size,self.local_size,ratio)
            self.last_select_stats=event
            record=dict(event,layer_idx=self.critical_layer)
            # Save a few complete score vectors per layer for an independent oracle.
            n=getattr(self,'critical_events',0);self.critical_events=n+1
            if n < evidence_events and self.critical_layer in (0,15,31):
                record.update(attention=np.asarray(scores).tolist(),projection=self.value_scores.tolist(),
                              selected=np.flatnonzero(keep).tolist(),budget=self.B,sink=self.sink_size,local=self.local_size)
            callback(record)
            return keep

    def factory(**kw):
        if kw['strategy'] != 'rankkv_dynamic_per_layer':
            return original_factory(**kw)
        pol=CriticalPolicy(budget=kw['budget'],sink_size=kw['sink_size'],local_size=kw['local_size'],
                           n_buffer=kw['overflow_ratio'],delta_mode='fixed')
        pol.critical_layer=kw['layer_idx']
        return pol

    def hooks(model):
        handles=[]; current={}
        def make(li):
            def hook(module,args,kwargs):
                hs=kwargs.get('hidden_states',args[0] if args else None)
                if hs is None:raise ValueError('Missing hidden states')
                b,t,_=hs.shape;nh=module.config.num_attention_heads;nk=module.config.num_key_value_heads
                dim=module.v_proj.out_features//nk
                with torch.no_grad():
                    v=module.v_proj(hs).view(b,t,nk,dim).transpose(1,2)
                    norm=projected_norm(v,module.o_proj.weight,nh)
                    current[li]=norm.mean(1).squeeze(0).detach()
                if b != 1:raise ValueError('Only frozen single-prompt generation is supported')
            return hook
        for li,layer in enumerate(model.model.layers):
            handles.append(layer.self_attn.register_forward_pre_hook(make(li),with_kwargs=True))
        return handles,current

    def values(**kw):
        return np.asarray(kw['per_layer_vnorm'][kw['layer_idx']],float),'critical_projected_l1_raw_head_mean'

    def forbidden(*args,**kw):
        raise RuntimeError('RankKV solver unexpectedly used by CriticalKV')

    rd._policy_factory=factory
    rd._install_vnorm_hooks=hooks
    rd._build_rankkv_values_lazy=values
    dp.rankkv_single_layer=forbidden
    return projection_checks
