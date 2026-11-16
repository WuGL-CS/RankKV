"""Independent scalar recomputation and bootstrap validation from raw rows."""
from collections import Counter
from statistics import mean
import math
import numpy as np
from fixed_lambda_audit import TASKS,METRICS

def fri(full,row):
    d=[float(full['NativeScore']),float(full['FactRecall_proxy']),1-float(full['UnsupportedRate_proxy'])]
    n=[float(row['NativeScore']),float(row['FactRecall_proxy']),1-float(row['UnsupportedRate_proxy'])]
    return None if any(v<=1e-9 for v in d) else math.prod(a/b for a,b in zip(n,d))**(1/3)

def audit_numerics(samples,rows,analysis):
    metadata={(ds,s['id']):s for ds in TASKS for s in samples[ds]}
    arms=sorted({arm for ds,arm,sid in rows});checked=0
    expected={(ds,arm,sid) for ds,sid in metadata for arm in arms}
    if set(rows)!=expected:raise ValueError('Unequal method support')
    if len(analysis['master'])!=len(arms) or {r['arm'] for r in analysis['master']}!=set(arms):
        raise ValueError('Master table support mismatch')
    if len(analysis['task_metrics'])!=len(TASKS)*len(arms) or {(r['dataset'],r['arm']) for r in analysis['task_metrics']}!={(ds,arm) for ds in TASKS for arm in arms}:
        raise ValueError('Task table support mismatch')
    def check(a,b,label):
        nonlocal checked
        checked+=1
        if a is None or b is None:
            if a is not None or b is not None:raise ValueError(label+': None mismatch')
        elif not math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-10):raise ValueError(label+': numeric mismatch')
    fields=(*METRICS,'official_rouge_l');task={};master={};membership={};fvalues={}
    for ds in TASKS:
        ids=[sid for task,sid in metadata if task==ds]
        full={k:mean(float(rows[(ds,'full',sid)][k]) for sid in ids) for k in fields}
        for arm in arms:
            values={k:mean(float(rows[(ds,arm,sid)][k]) for sid in ids) for k in fields};values['fri_global']=fri(full,values)
            task[(ds,arm)]=values
            for sid in ids:fvalues[(ds,arm,sid)]=fri(rows[(ds,'full',sid)],rows[(ds,arm,sid)])
        for sid in ids:
            v=fvalues[(ds,'host',sid)]
            membership[(ds,sid)]='undefined' if v is None else 'healthy' if v>.98 else 'unhealthy' if v<=.90 else 'middle'
    for arm in arms:master[arm]={k:mean(task[(ds,arm)][k] for ds in TASKS) for k in (*fields,'fri_global')}
    for row in analysis['task_metrics']:
        for k in (*fields,'fri_global'):check(row[k],task[(row['dataset'],row['arm'])][k],'task '+k)
    for row in analysis['master']:
        check(row['n'],len(metadata),'master n')
        for k in (*fields,'fri_global'):check(row[k],master[row['arm']][k],'master '+k)
    for row in analysis['master_comparisons']:
        check(row['mean'],master[row['arm']][row['metric']]-master[row['reference']][row['metric']],'direct master')
    reported={(r['dataset'],r['arm'],r['sample_id']) for r in analysis['per_sample']}
    if reported!=set(rows) or len(reported)!=len(analysis['per_sample']):raise ValueError('Per-sample support mismatch')
    for row in analysis['per_sample']:
        key=(row['dataset'],row['arm'],row['sample_id']);group=membership[(key[0],key[2])]
        if row['group']!=group:raise ValueError('Group not fixed by baseline')
        check(row['fri'],fvalues[key],'sample fri');check(row['rouge_l'],rows[key]['official_rouge_l'],'sample rouge')
    def selected(scope,group):
        return [key for key in metadata if (scope=='pooled_tasks' or key[0]==scope) and
                (group=='all_samples' or (group=='all_defined' and membership[key]!='undefined') or membership[key]==group)]
    for row in analysis['group_counts']:
        counts=Counter(membership[k] for k in selected(row['dataset'],'all_samples'))
        for g in ['healthy','unhealthy','middle','undefined']:check(row[g],counts[g],'group count')
    for row in analysis['groups']:
        keys=selected(row['dataset'],row['group']);arm=row['arm']
        check(row['n'],len(keys),'group support')
        check(row['mean_fri'],mean(fvalues[(ds,arm,sid)] for ds,sid in keys),'group mean FRI')
        check(row['delta_fri']['mean'],mean(fvalues[(ds,arm,sid)]-fvalues[(ds,'host',sid)] for ds,sid in keys),'group FRI change')
    for row in analysis['absolute_quality_groups']:
        keys=selected(row['dataset'],row['group'])
        check(row['n'],len(keys),'absolute group support')
        check(row['delta_rouge']['mean'],mean(rows[(ds,row['arm'],sid)]['official_rouge_l']-rows[(ds,row['reference'],sid)]['official_rouge_l'] for ds,sid in keys),'absolute group delta')
    for row in analysis['direct_group_fri']:
        keys=selected(row['dataset'],row['group'])
        check(row['g4_minus_critical']['mean'],mean(fvalues[(ds,'g4',sid)]-fvalues[(ds,'criticalkv',sid)] for ds,sid in keys),'direct group FRI')
        # Separate cluster-total implementation; never call the report's CI helper.
        buckets={}
        for ds,sid in keys:
            doc=ds+':'+metadata[(ds,sid)]['document_sha256']
            buckets.setdefault(doc,[]).append(fvalues[(ds,'g4',sid)]-fvalues[(ds,'criticalkv',sid)])
        if len(buckets)>1:
            sums=np.array([sum(v) for v in buckets.values()]);ns=np.array([len(v) for v in buckets.values()])
            ix=np.random.default_rng(20261108).integers(0,len(buckets),(10000,len(buckets)))
            draws=sums[ix].sum(1)/ns[ix].sum(1)
            check(row['g4_minus_critical']['lo'],float(np.quantile(draws,.025)),'direct group CI lower')
            check(row['g4_minus_critical']['hi'],float(np.quantile(draws,.975)),'direct group CI upper')
    # Independent primary bootstrap: sum paired score differences by document,
    # then expand the sampled document totals. No report summarizer is called.
    rng=np.random.default_rng(20261108);draws=np.zeros(10000)
    for ds in TASKS:
        docs=sorted({s['document_sha256'] for (task,sid),s in metadata.items() if task==ds})
        totals=[];counts=[]
        for doc in docs:
            ids=[sid for (task,sid),s in metadata.items() if task==ds and s['document_sha256']==doc]
            totals.append(sum(rows[(ds,'g4',sid)]['official_rouge_l']-rows[(ds,'criticalkv',sid)]['official_rouge_l'] for sid in ids));counts.append(len(ids))
        picks=rng.integers(0,len(docs),(10000,len(docs)))
        draws+=np.asarray(totals)[picks].sum(axis=1)/np.asarray(counts)[picks].sum(axis=1)/3
    primary=analysis['diagnostic_overall_rouge']
    check(primary['mean'],master['g4']['official_rouge_l']-master['criticalkv']['official_rouge_l'],'primary mean')
    check(primary['lo'],float(np.quantile(draws,.025)),'primary bootstrap lower')
    check(primary['hi'],float(np.quantile(draws,.975)),'primary bootstrap upper')
    return dict(complete=True,checked=checked,evaluation_prompts=len(metadata),arms=len(arms),
                overall_bootstrap_independently_recomputed=True,diagnostic_overall_rouge=primary)
