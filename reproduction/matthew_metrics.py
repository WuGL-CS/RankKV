"""Frozen host-defined damage groups and document-clustered paired summaries."""
from __future__ import annotations
import math
import numpy as np

EPS = 1e-9
KEYS = ('NativeScore', 'FactRecall_proxy', 'UnsupportedRate_proxy')


def ratios(full, cur, positive_only=False):
    f = np.array([float(full[k]) for k in KEYS])
    a = np.array([float(cur[k]) for k in KEYS])
    f[2], a[2] = 1-f[2], 1-a[2]
    if not np.all(np.isfinite(f)) or not np.all(np.isfinite(a)):
        raise ValueError('Nonfinite source metric')
    if np.any(f <= EPS):
        return None
    r = a/f
    if np.any(r < 0):
        raise ValueError('Negative recovery ratio')
    if positive_only and np.any(r <= 0):
        return None
    return dict(zip(('rA','rB','rU','fri'), [*r.tolist(), float(np.prod(r)**(1/3))]))


def damage_group(host_fri):
    # Use ratio boundaries to avoid floating subtraction moving exact 0.98/0.9.
    if host_fri > 0.98:
        return 'healthy'
    if host_fri <= 0.90:
        return 'unhealthy'
    return 'middle'


def global_fri(full, cur):
    if not full:
        return None
    fm = {k:float(np.mean([float(r[k]) for r in full])) for k in KEYS}
    cm = {k:float(np.mean([float(r[k]) for r in cur])) for k in KEYS}
    result = ratios(fm,cm)
    return result['fri'] if result else None


def cluster_ci(values, clusters, seed=20261108, reps=2000):
    """Resample source documents; preserve all questions within each document.

    Point estimate remains a prompt mean. Singleton clusters reduce to paired
    bootstrap. A single independent document has no estimable interval here.
    """
    if not values:
        return {'mean':None,'lo':None,'hi':None,'n':0,'n_documents':0}
    groups = {}
    for value, cluster in zip(values,clusters,strict=True):
        if not math.isfinite(value):
            raise ValueError('Nonfinite bootstrap value')
        groups.setdefault(cluster,[]).append(value)
    sums=np.array([sum(v) for v in groups.values()]); counts=np.array([len(v) for v in groups.values()])
    result={'mean':float(np.mean(values)),'n':len(values),'n_documents':len(groups),'lo':None,'hi':None}
    if len(groups)>1:
        ix=np.random.default_rng(seed).integers(0,len(groups),(reps,len(groups)))
        means=sums[ix].sum(axis=1)/counts[ix].sum(axis=1)
        result.update(lo=float(np.quantile(means,.025)),hi=float(np.quantile(means,.975)))
    return result
