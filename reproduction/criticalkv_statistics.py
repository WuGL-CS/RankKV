"""Paired master and Matthew group statistics; no scalar winner criterion."""
import numpy as np
from fixed_lambda_audit import TASKS,METRICS
from matthew_metrics import ratios,damage_group,global_fri,cluster_ci
ALL_METRICS=(*METRICS,"official_rouge_l")

def summarize(samples,by,reps=10000):
    arms=sorted({arm for ds,arm in by});master=[];task=[];boot={};rng=np.random.default_rng(20261108)
    groups=[];counts=[];per_sample=[];absolute=[]
    for ds in TASKS:
        metadata={s['id']:s for s in samples[ds]};ids=sorted(metadata);docs=sorted({s['document_sha256'] for s in metadata.values()})
        if any(set(by[(ds,arm)])!=set(ids) for arm in arms):raise ValueError('Unequal method support')
        members=np.array([[metadata[sid]['document_sha256']==doc for sid in ids] for doc in docs],float)
        indices=rng.integers(0,len(docs),(reps,len(docs)))
        weights=members[indices].sum(axis=1);weights/=weights.sum(axis=1,keepdims=True)
        arrays={arm:np.array([[float(by[(ds,arm)][sid][k]) for k in ALL_METRICS] for sid in ids]) for arm in arms}
        full=weights@arrays['full'][:,:3];full[:,2]=1-full[:,2]
        for arm in arms:
            rows=[by[(ds,arm)][sid] for sid in ids]
            raw=weights@arrays[arm];adjusted=raw[:,:3].copy();adjusted[:,2]=1-adjusted[:,2]
            with np.errstate(divide='ignore',invalid='ignore'):fri=np.cbrt(np.prod(adjusted/full,axis=1))
            boot[(ds,arm)]={k:raw[:,i] for i,k in enumerate(ALL_METRICS)}|{'fri_global':fri}
            task.append(dict(dataset=ds,arm=arm,n=len(ids),**{k:float(np.mean([float(r[k]) for r in rows])) for k in ALL_METRICS},
                             fri_global=global_fri([by[(ds,'full')][sid] for sid in ids],rows)))
    for arm in arms:
        rows=[r for r in task if r['arm']==arm]
        master.append(dict(arm=arm,n=sum(r['n'] for r in rows),**{k:float(np.mean([r[k] for r in rows])) for k in (*ALL_METRICS,'fri_global')}))
    lookup={r['arm']:r for r in master};comparisons=[]
    pairs=[(a,'host') for a in arms]+[('g4','criticalkv')]
    for arm,ref in pairs:
        for metric in (*ALL_METRICS,'fri_global'):
            with np.errstate(invalid='ignore'):
                draws=sum(boot[(ds,arm)][metric]-boot[(ds,ref)][metric] for ds in TASKS)/len(TASKS)
            finite=np.isfinite(draws);invalid=int((~finite).sum())
            comparisons.append(dict(arm=arm,reference=ref,metric=metric,mean=lookup[arm][metric]-lookup[ref][metric],
                lo=None if invalid else float(np.quantile(draws,.025)),hi=None if invalid else float(np.quantile(draws,.975)),invalid_replicates=invalid))
    scopes=[(ds,[ds]) for ds in TASKS]+[('pooled_tasks',list(TASKS))]
    for scope,tasks in scopes:
        ids=[(ds,s['id']) for ds in tasks for s in samples[ds]]
        meta={(ds,s['id']):s for ds in tasks for s in samples[ds]}
        host_ratios={k:ratios(by[(k[0],'full')][k[1]],by[(k[0],'host')][k[1]]) for k in ids}
        membership={k:damage_group(v['fri']) if v is not None else 'undefined' for k,v in host_ratios.items()}
        counts.append(dict(dataset=scope,n=len(ids),**{g:sum(v==g for v in membership.values()) for g in ('healthy','unhealthy','middle','undefined')}))
        for arm in arms:
            f={k:ratios(by[(k[0],'full')][k[1]],by[(k[0],arm)][k[1]]) for k in ids}
            if scope!='pooled_tasks':
                per_sample.extend(dict(dataset=k[0],sample_id=k[1],arm=arm,group=membership[k],fri=f[k]['fri'] if f[k] is not None else None,
                                       rouge_l=by[(k[0],arm)][k[1]]['official_rouge_l']) for k in ids)
            for group in ('healthy','unhealthy','middle','all_defined'):
                keys=[k for k in ids if membership[k]!='undefined' and (group=='all_defined' or membership[k]==group)]
                if not keys:continue
                clusters=[k[0]+':'+meta[k]['document_sha256'] for k in keys]
                values=[f[k]['fri']-host_ratios[k]['fri'] for k in keys]
                groups.append(dict(dataset=scope,arm=arm,group=group,n=len(keys),mean_fri=float(np.mean([f[k]['fri'] for k in keys])),
                                   delta_fri=cluster_ci(values,clusters,reps=reps)))
            for a,ref in [(arm,'host')]+([('g4','criticalkv')] if arm=='g4' else []):
                for group in ('healthy','unhealthy','middle','undefined','all_samples'):
                    keys=[k for k in ids if group=='all_samples' or membership[k]==group]
                    if not keys:continue
                    clusters=[k[0]+':'+meta[k]['document_sha256'] for k in keys]
                    changes=[by[(k[0],a)][k[1]]['official_rouge_l']-by[(k[0],ref)][k[1]]['official_rouge_l'] for k in keys]
                    absolute.append(dict(dataset=scope,arm=a,reference=ref,group=group,n=len(keys),delta_rouge=cluster_ci(changes,clusters,reps=reps)))
    direct=[]
    for scope,tasks in scopes:
        records=[r for r in per_sample if r['dataset'] in tasks and r['arm']=='host']
        keyed={(r['dataset'],r['sample_id'],r['arm']):r for r in per_sample}
        meta={(ds,s['id']):s for ds in tasks for s in samples[ds]}
        for group in ('healthy','unhealthy','middle','all_defined'):
            selected=[r for r in records if r['fri'] is not None and (group=='all_defined' or r['group']==group)]
            if not selected:continue
            values=[keyed[(r['dataset'],r['sample_id'],'g4')]['fri']-keyed[(r['dataset'],r['sample_id'],'criticalkv')]['fri'] for r in selected]
            clusters=[r['dataset']+':'+meta[(r['dataset'],r['sample_id'])]['document_sha256'] for r in selected]
            direct.append(dict(dataset=scope,group=group,g4_minus_critical=cluster_ci(values,clusters,reps=reps)))
    primary=next(r for r in comparisons if r['arm']=='g4' and r['reference']=='criticalkv' and r['metric']=='official_rouge_l')
    return dict(master=master,task_metrics=task,master_comparisons=comparisons,groups=groups,group_counts=counts,
                absolute_quality_groups=absolute,direct_group_fri=direct,per_sample=per_sample,diagnostic_overall_rouge=primary)
