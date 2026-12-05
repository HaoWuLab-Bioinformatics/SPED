"""Numerical scoring at condition level; resampling unit is a unique pair."""
from functools import lru_cache
from itertools import combinations

import numpy as np
import pandas as pd

from settings import ANALYSIS_MODELS, FOLDS, RUN, indexes, need, npz, table

BOOT_SEED = 6101
N_BOOT = 10_000
TIE = 1e-6


def mean(values, axis=None):
    x = np.asarray(values)
    valid = np.isfinite(x)
    n = valid.sum(axis=axis)
    s = np.where(valid, x, 0).sum(axis=axis)
    return np.divide(s, n, out=np.full(np.shape(s), np.nan), where=n>0)


def pearson(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    da = a-a.mean(axis=-1, keepdims=True)
    db = b-b.mean(axis=-1, keepdims=True)
    sa = np.sqrt(np.mean(da**2, axis=-1))
    sb = np.sqrt(np.mean(db**2, axis=-1))
    valid = ((sa > 1e-12+1e-10*np.maximum(1., np.max(abs(a),axis=-1))) &
             (sb > 1e-12+1e-10*np.maximum(1., np.max(abs(b),axis=-1))))
    cov = np.mean(da*db, axis=-1)
    return np.clip(np.divide(cov, sa*sb, out=np.full(cov.shape,np.nan), where=valid), -1, 1)


@lru_cache(maxsize=None)
def draws(n):
    return np.random.default_rng(BOOT_SEED).integers(0,n,size=(N_BOOT,n))


def percentile(sample):
    if len(sample)==0:
        return np.nan, np.nan
    return tuple(np.percentile(sample,[2.5,97.5]))


def ci(values):
    x = np.asarray(values)[np.isfinite(values)]
    return percentile(x[draws(len(x))].mean(axis=1)) if len(x) else (np.nan,np.nan)


def ratio_ci(base, model):
    base, model = np.asarray(base), np.asarray(model)
    if len(base)==0:
        return np.nan, np.nan
    d = draws(len(base))
    return percentile(100*(base[d]-model[d]).mean(axis=1)/base[d].mean(axis=1))


def outcomes(gain):
    return dict(wins=int((gain>TIE).sum()), ties=int((abs(gain)<=TIE).sum()),
                losses=int((gain<-TIE).sum()))


def masks_for_scope(dataset, counts):
    full = np.ones(len(counts), dtype=bool)
    all_reps = np.arange(4)
    if dataset=='norman':
        return {'all128': (all_reps, full)}
    return {'primary_ge30': (all_reps, counts>=30), 'primary_ge30_r2_r4': (all_reps[1:],counts>=30),
            'all44': (all_reps, full)}


def scope_frame(frame, reps, allowed):
    return frame[frame['repeat'].isin(reps+1) & frame.condition.isin(allowed)]


def pair_scores(frame, value, nrep):
    by = frame.groupby('condition', sort=True)[value]
    avg = by.mean()
    return avg.where(by.count()==nrep)


def base_summary(frame, names, keys, scopes, pack, metrics):
    rows=[]
    for scope,(reps,mask) in scopes.items():
        scoped=scope_frame(frame,reps,pack['conditions'][mask])
        for kvals, group in scoped.groupby(keys,sort=False):
            kvals=kvals if isinstance(kvals,tuple) else (kvals,)
            for metric in metrics:
                values=pair_scores(group,metric,len(reps))
                lo,hi=ci(values)
                rows.append(dict(dataset=names,scope=scope,**dict(zip(keys,kvals)),metric=metric,
                                 n_records=len(group),n_unique_pairs=len(values),
                                 n_genes_min=int(group.n_genes.min()),n_genes_max=int(group.n_genes.max()),
                                 n_valid_records=int(group[metric].notna().sum()),n_valid_pairs=int(values.count()),
                                 mean=values.mean(),ci95_low=lo,ci95_high=hi,bootstrap_reps=N_BOOT,
                                 bootstrap_seed=BOOT_SEED))
    return rows


def compare(wide, method, comparator, direction, n_repeats, ratios=False):
    valid = wide[[method,comparator]].dropna()
    gain = direction*(valid[method]-valid[comparator])
    lo,hi = ci(gain)
    row = dict(method=method,comparator=comparator,n_valid_pairs=len(gain),
               n_paired_records=len(gain)*n_repeats, mean_gain=gain.mean(),median_gain=gain.median(),
               ci95_low=lo,ci95_high=hi,**outcomes(gain),bootstrap_reps=N_BOOT,bootstrap_seed=BOOT_SEED)
    if ratios:
        means=valid.mean()
        l,h=ratio_ci(valid[comparator],valid[method])
        row.update(reduction_pct=100*gain.mean()/means[comparator] if means[comparator]>0 else np.nan,
                   reduction_pct_ci95_low=l,reduction_pct_ci95_high=h)
    return row


def comparison_rows(frame, labels, keys, reps, metrics, comparisons=None):
    out=[]
    groups = frame.groupby(keys,sort=False) if keys else [((),frame)]
    for values, group in groups:
        values=values if isinstance(values,tuple) else (values,)
        for metric in metrics:
            wide=pd.DataFrame({m: pair_scores(group[group.model==m],metric,len(reps)) for m in labels})
            directions=-1 if metric in ('MAE','RMSE','MSE','residual_MSE') else 1
            choices=comparisons if comparisons is not None else [(b,a) for a,b in combinations(labels,2)]
            for method,base in choices:
                out.append(dict(**dict(zip(keys,values)),metric=metric,
                                n_planned_pairs=len(wide),**compare(wide,method,base,directions,len(reps),
                                                                  ratios=metric=='residual_MSE')))
    return out


class PredictionSet:
    def __init__(self,dataset):
        self.dataset=dataset
        self.ref=npz(RUN/'cache'/f'{dataset}_references.npz')
        self.pairs=self.ref['conditions']
        shape=(4,len(self.pairs),2000)
        self.pred={m:np.full(shape,np.nan) for m in ANALYSIS_MODELS}
        self.fold=np.zeros((4,len(self.pairs)),dtype=int)
        self.archives={}
        for fold in FOLDS:
            r,f=int(fold[1])-1,int(fold[4])
            pack=npz(RUN/'cache'/'predictions'/f'{dataset}_{fold}.npz')
            need(np.array_equal(pack['genes'],self.ref['genes']),f'Unified genes {fold}')
            idx=indexes(self.pairs,pack['conditions'])
            need(not self.fold[r,idx].any(),f'Duplicate assignment {fold}')
            self.fold[r,idx]=f
            self.archives[fold]=pack
            for model in ANALYSIS_MODELS:
                self.pred[model][r,idx]=pack[f'p_{model}']
        need(self.fold.all() and all(np.isfinite(p).all() for p in self.pred.values()),'Incomplete coverage')
        self.scopes=masks_for_scope(dataset,self.ref['n_cells'])

    def row(self,r,i):
        return dict(dataset=self.dataset,repeat=r+1,fold=int(self.fold[r,i]),condition=self.pairs[i],
                    n_cells=int(self.ref['n_cells'][i]))
