"""RankKV adapter beside verbatim official SnapKV/CriticalKV presses.

Stage 2 uses per-KV-head sets, the official 64-token observation window and
context-only prefill compression. G4 thresholds and value construction remain
fixed. This is an explicit port of the paper's layer-shared dynamic method.
"""
from collections import Counter
import contextlib
from pathlib import Path
import sys
import time

import numpy as np
import torch

from longbench_common import CODE, G4_EDGES, G4_TIERS, VENDOR, ids_sha, middle, read

OFFICIAL=CODE/'third_party/kvpress_official'
sys.path.insert(0,str(OFFICIAL))
from kvpress import CriticalKVPress, SnapKVPress
from kvpress.presses.scorer_press import ScorerPress
from rankkv.algorithm import _gini, rankkv_single_layer
from rankkv.info_value import minmax_norm
from eval.dynamic_policies import _uniform_scale_for_ranking


def context_question_input(sample,tokenizer,max_length=16384):
    template=read(VENDOR/'dataset2prompt.json')[sample['dataset']]
    prefix,suffix=template.split('{context}')
    context=prefix.format(**sample)+sample['context']
    question=suffix.format(**sample)
    if sample['dataset']=='trec':
        wrapped=(tokenizer.bos_token or '')+context
        qtext=question
    else:
        marker='\n<RANKKV_CONTEXT_BOUNDARY_20261109>'
        if marker in context:raise ValueError('Unexpected boundary marker')
        rendered=tokenizer.apply_chat_template([{'role':'user','content':context+marker}],
            add_generation_prompt=True,tokenize=False)
        wrapped,ending=rendered.split(marker)
        qtext=question+ending
    ctx=tokenizer.encode(wrapped,add_special_tokens=False)
    qids=tokenizer.encode(qtext,add_special_tokens=False)
    original=len(ctx)+len(qids)
    ctx=middle(ctx,max_length-len(qids))
    return dict(context_ids=ctx,question_ids=qids,input_ids=ctx+qids,
        input_sha256=ids_sha(ctx+qids),context_input_sha256=ids_sha(ctx),
        question_input_sha256=ids_sha(qids),prompt_tokens=len(ctx)+len(qids),
        original_prompt_tokens=original,truncated=len(ctx)+len(qids)<original)


class RankKVSnapPress(ScorerPress):
    """Rerank official SnapKV candidates before the original gather/crop point."""
    def __init__(self,press,context_ids,identity=False):
        self.press=press
        self.context_ids=list(context_ids)
        self.identity=identity
        self.events=[]
        self.feature_seconds=0.
        self.selection_seconds=0.

    @property
    def compression_ratio(self):return self.press.compression_ratio

    @compression_ratio.setter
    def compression_ratio(self,value):self.press.compression_ratio=value

    def compress(self,module,hidden_states,keys,values,attentions,kwargs):
        if self.compression_ratio==0:return keys,values
        start=time.perf_counter()
        scores=self.press.score(module,hidden_states,keys,values,attentions,kwargs)
        bsz,heads,length=scores.shape
        budget=int(length*(1-self.compression_ratio));window=self.press.window_size
        if bsz!=1 or length!=len(self.context_ids) or budget<=window:
            raise ValueError('Unsupported head batch, token alignment or budget')
        host=scores.topk(budget,dim=-1).indices
        an=scores.detach().float().cpu().numpy()
        # Native port: one value norm per KV head; GQA grouping follows official
        # SnapKV scores. Layer zero retains the frozen .7 IDF + .3 norm mixture.
        vn=values.norm(p=2,dim=-1).float().detach().cpu().numpy()[0]
        counts=Counter(self.context_ids)
        idf=minmax_norm(np.array([np.log(length/counts[t]) for t in self.context_ids]))
        self.feature_seconds+=time.perf_counter()-start
        start=time.perf_counter();chosen=[]
        for h in range(heads):
            a=an[0,h,:length-window].astype(float)
            host_head=host[0,h].detach().cpu().numpy()
            base=host_head[host_head<length-window]
            eff=budget-window
            window_tie=len(base)!=eff
            if window_tie and not getattr(self,'window_tie_host_identity',False):
                raise ValueError('Official host did not retain its full observation window')
            if window_tie and not bool((scores[0,h,-window:]==scores[0,h].max()).all()):
                raise ValueError('Missing observation window is not explained by official max-score ties')
            gini=_gini(a[base]);delta=G4_TIERS[int(np.searchsorted(G4_EDGES,gini,side='left'))]
            if window_tie or self.identity or delta==1.:
                selected=host_head
                coverage=1.
            else:
                norm=minmax_norm(vn[h])
                v=minmax_norm(.7*idf+.3*norm) if module.layer_idx==0 else norm
                local,meta=rankkv_single_layer(_uniform_scale_for_ranking(a),
                    _uniform_scale_for_ranking(v[:length-window]),eff,delta=delta,return_meta=True)
                wanted=np.concatenate([local,np.arange(length-window,length)])
                mask=torch.zeros(length,dtype=torch.bool,device=scores.device)
                mask[torch.tensor(wanted,device=scores.device)]=True
                # Keep original score order, as the official ScorerPress does.
                selected=scores[0,h].masked_fill(~mask,float('-inf')).topk(budget).indices.cpu().numpy()
                denom=float(a[base].sum())
                coverage=float(a[local].sum()/denom) if denom>0 else 1.
                if coverage+1e-9<delta or meta['ndcg_violation_flag']:
                    raise ValueError('Per-head coverage bound violated')
            protected_count=sum(i>=length-window for i in selected.tolist())
            if len(set(selected.tolist()))!=budget or (protected_count!=window and not window_tie):
                raise ValueError('Per-head physical budget/window violated')
            chosen.append(selected)
            event=dict(layer=module.layer_idx,head=h,budget=budget,
                candidate_count=length,protected_count=protected_count,keep_gini=gini,
                delta=1. if (self.identity or window_tie) else delta,coverage=coverage,
                selected_sha256=ids_sha(selected.tolist()))
            if window_tie:
                event.update(window_tie_host_identity=True,nominal_window_size=window,
                    max_tied_middle_count=int((a==float(scores[0,h].max())).sum()),
                    reason='official_topk_ties_omit_observation_window_tokens')
            self.events.append(event)
        indices=torch.tensor(np.stack(chosen)[None],device=keys.device).unsqueeze(-1).expand(-1,-1,-1,module.head_dim)
        self.selection_seconds+=time.perf_counter()-start
        return keys.gather(2,indices).contiguous(),values.gather(2,indices).contiguous()


def make_press(arm,ratio,context_ids,identity=False):
    if arm=='full':return None
    base=SnapKVPress(compression_ratio=1-ratio,window_size=64,kernel_size=5)
    if arm=='host':press=base
    elif arm=='criticalkv':press=CriticalKVPress(base,epsilon=1e-4,first_stage_ratio=.5)
    elif arm=='rankkv':press=RankKVSnapPress(base,context_ids,identity)
    else:raise ValueError('Unknown postprocessor')
    scored=base if arm=='rankkv' else press
    original_score=scored.score
    press.score_audits=[]
    def audited_score(module,*args,**kwargs):
        scores=original_score(module,*args,**kwargs)
        if not torch.isfinite(scores).all():raise ValueError('Non-finite official native scores')
        press.score_audits.append(dict(layer=module.layer_idx,finite=True,dtype=str(scores.dtype)))
        return scores
    scored.score=audited_score
    # Identical synchronization/timing boundary for all compressed arms.
    # The official press object and its selection implementation are preserved.
    original=press.compress
    press.compression_seconds=0.
    def timed(module,hidden_states,keys,values,attentions,kwargs):
        if keys.is_cuda:torch.cuda.synchronize(keys.device)
        start=time.perf_counter()
        result=original(module,hidden_states,keys,values,attentions,kwargs)
        if keys.is_cuda:torch.cuda.synchronize(keys.device)
        press.compression_seconds+=time.perf_counter()-start
        return result
    press.compress=timed
    return press


def context_only_generate(model,tokenizer,row,press,stops):
    """Official prefill hook and cache handling, with shared correct EOS stopping.

    Like upstream generate_answer, position_ids retain original context positions;
    cache_position is inferred from the physically compressed cache for masking.
    """
    from transformers import DynamicCache
    cache=DynamicCache()
    ctx=torch.tensor([row['context_ids']],device=model.device)
    qids=torch.tensor([row['question_ids']],device=model.device)
    with torch.inference_mode():
        with press(model) if press is not None else contextlib.nullcontext():
            model(input_ids=ctx,past_key_values=cache,use_cache=True,num_logits_to_keep=1)
        lengths=[cache.get_seq_length(i) for i in range(len(cache))]
        expected=len(row['context_ids']) if press is None else int(len(row['context_ids'])*(1-press.compression_ratio))
        if any(n!=expected for n in lengths):raise ValueError('Native press physical cache budget differs')
        positions=torch.arange(len(row['context_ids']),len(row['context_ids'])+qids.shape[1],device=model.device)[None]
        output=model(input_ids=qids,past_key_values=cache,position_ids=positions,
            use_cache=True,num_logits_to_keep=1)
        token=int(output.logits[0,-1].argmax());generated=[]
        for step in range(row['max_new_tokens']):
            generated.append(token)
            if token in stops or step+1==row['max_new_tokens']:break
            output=model(input_ids=torch.tensor([[token]],device=model.device),past_key_values=cache,
                position_ids=torch.tensor([[len(row['context_ids'])+qids.shape[1]+step]],device=model.device),
                use_cache=True,num_logits_to_keep=1)
            token=int(output.logits[0,-1].argmax())
    return tokenizer.decode(generated,skip_special_tokens=True),generated,dict(
        context_tokens=len(row['context_ids']),question_tokens=len(row['question_ids']),
        kept_tokens_by_layer=lengths,feature_seconds=getattr(press,'feature_seconds',None),
        compression_seconds=getattr(press,'compression_seconds',0.),
        score_audits=getattr(press,'score_audits',[]),
        selection_seconds=getattr(press,'selection_seconds',None),
        selection_events=getattr(press,'events',[]))
