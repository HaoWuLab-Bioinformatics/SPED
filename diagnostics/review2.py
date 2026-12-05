"""Empirical residual scores, symmetric component replacement and single-target drift."""
from itertools import permutations

import numpy as np
import pandas as pd

from settings import FOLDS, NEURAL, need, table
from pair_statistics import PredictionSet, ci, compare, comparison_rows, outcomes, pair_scores, pearson, ratio_ci, scope_frame

RESIDUAL_MODELS = ['Zero_Residual','SPED_b0','SPED_full','SPED_I_b0','SPED_I_full']
PAIRED = [(m,'Zero_Residual') for m in RESIDUAL_MODELS[1:]] + [
    ('SPED_full','SPED_b0'),('SPED_I_full','SPED_I_b0'),('SPED_I_full','SPED_full'),('SPED_I_b0','SPED_b0')]
ORDERS = tuple(permutations(range(3)))


def mse(a):
    return np.mean(np.square(a),axis=-1)


def strength(obs, primary, pairs, dataset):
    idx=np.flatnonzero(primary)
    ranked=idx[np.lexsort((pairs[idx],obs[idx]))]
    sizes=(43,42,43) if dataset=='norman' else (12,12,13)
    need(len(ranked)==sum(sizes),'Residual strength support')
    out=np.repeat('low_lt30',len(obs)).astype('<U12')
    for label, rows in zip(['weak','medium','strong'],np.split(ranked,np.cumsum(sizes)[:-1])):
        out[rows]=label
    return out


def shapley(error, changes):
    total=changes.sum(axis=0)
    closed=np.mean(changes*(2*error-total),axis=1)
    enumerated=np.zeros_like(closed)
    for order in ORDERS:
        e=error.copy()
        for index in order:
            nxt=e-changes[index]
            enumerated[index]+=mse(e)-mse(nxt)
            e=nxt
    enumerated/=len(ORDERS)
    err=float(np.max(abs(closed-enumerated)))
    need(err<1e-12,'Analytic and enumerated Shapley mismatch')
    return closed,err


def residues(bundle):
    ref=bundle.ref
    centers=ref['reference']
    y=ref['y_full']
    target_index={str(n).removesuffix('+ctrl'):i for i,n in enumerate(ref['single_names'])}
    decoder_index={n:i for i,n in enumerate(ref['targets'])}
    targets=[p.split('+') for p in bundle.pairs]
    ix=np.array([[target_index[a],target_index[b]] for a,b in targets])
    empirical=ref['single_means'][ix].sum(axis=1)-centers
    obs=y-empirical
    obs_mse=mse(obs)
    labels=strength(np.sqrt(obs_mse),ref['selected'],bundle.pairs,bundle.dataset)
    rows,attribution=[],[]
    for r in range(4):
        for i, (a,b) in enumerate(targets):
            info=dict(**bundle.row(r,i),strength_group=labels[i],observed_residual_RMS=np.sqrt(obs_mse[i]),
                      target_A=a,target_B=b)
            idx=np.array([decoder_index[a],decoder_index[b]])
            rows.append(dict(**info,model='Zero_Residual',residual_Pearson=np.nan,residual_MSE=obs_mse[i],
                             residual_Pearson_NA_reason='constant zero prediction',predicted_residual_RMS=0.))
            fold=bundle.archives[f'r{r+1}_f{bundle.fold[r,i]}']
            j=int(np.flatnonzero(fold['conditions']==bundle.pairs[i])[0])
            for method in NEURAL:
                endpoint={}
                for bgt in ('b0','full'):
                    name=f'{method}_{bgt}'
                    pred=bundle.pred[name][r,i]
                    p_resid=pred-empirical[i]
                    rp=float(pearson(obs[i],p_resid))
                    rows.append(dict(**info,model=name,residual_Pearson=rp,residual_MSE=mse(obs[i]-p_resid),
                                     residual_Pearson_NA_reason='' if np.isfinite(rp) else 'near-constant vector',
                                     predicted_residual_RMS=np.sqrt(mse(p_resid))))
                    effects=fold['d_'+name][idx].astype(np.float64)
                    branch=fold['i_'+name][j].astype(np.float64)
                    model_reference=fold['c_'+name].astype(np.float64)
                    rebuilt=model_reference+effects.sum(axis=0)+branch
                    gap=float(np.max(abs(pred-rebuilt)))
                    need(gap<1e-5,f'Archived double and decoded components differ {bundle.dataset} {name}')
                    # Exact FP64 counterfactuals from archived branch and decoded components.
                    endpoint[bgt]=(effects,branch,model_reference,rebuilt,pred,gap)
                effects0,i0,c0,p0,a0,gap0=endpoint['b0']
                effects1,i1,c1,p1,a1,gap1=endpoint['full']
                need(np.array_equal(c0,c1),'Model reference must be fixed across budgets')
                e=y[i]-p0
                u=np.vstack([effects1-effects0,i1-i0])
                phi,enum_err=shapley(e,u)
                analytic_gain=float(mse(y[i]-p0)-mse(y[i]-p1))
                archived_gain=float(mse(y[i]-a0)-mse(y[i]-a1))
                a_only,b_only=[float(mse(e)-mse(e-z)) for z in u[:2]]
                ab_only=float(mse(e)-mse(e-u[0]-u[1]))
                cross=float(-2*np.mean(u[0]*u[1]))
                correction=archived_gain-analytic_gain
                closure=abs(phi.sum()-analytic_gain)
                need(max(closure,abs(phi.sum()+correction-archived_gain),
                         abs(a_only+b_only+cross-ab_only))<1e-12,'Symmetric attribution closure')
                if method=='SPED':
                    need(not i0.any() and not i1.any() and abs(ab_only-analytic_gain)<1e-12,'SPED branch')
                attribution.append(dict(**info,method=method,archived_MSE_gain=archived_gain,
                                        reconstructed_MSE_b0=mse(y[i]-p0),reconstructed_MSE_full=mse(y[i]-p1),
                                        reconstructed_MSE_gain=analytic_gain,component_A_shapley=phi[0],
                                        component_B_shapley=phi[1],branch_I_shapley=phi[2],
                                        component_A_alone=a_only,component_B_alone=b_only,AB_cross_term=cross,
                                        AB_joint_gain=ab_only,explicit_branch_RMS_b0=np.sqrt(mse(i0)),
                                        explicit_branch_RMS_full=np.sqrt(mse(i1)),
                                        fp32_forward_reconciliation=correction,
                                        archived_vs_reconstructed_max_abs_b0=gap0,
                                        archived_vs_reconstructed_max_abs_full=gap1,
                                        formula_vs_six_orders_error=enum_err,shapley_closure_abs=closure))
    return pd.DataFrame(rows),pd.DataFrame(attribution)


def summaries(bundle, scores, attr):
    ref=bundle.ref
    output,paired,groups=[],[],[]
    for scope,(reps,mask) in bundle.scopes.items():
        sel=scope_frame(scores,reps,bundle.pairs[mask])
        effects=scope_frame(attr,reps,bundle.pairs[mask])
        paired.extend(dict(dataset=bundle.dataset,scope=scope,**v) for v in
                      comparison_rows(sel,RESIDUAL_MODELS,[],reps,['residual_MSE','residual_Pearson'],PAIRED))
        for group in ['overall',*sel.strength_group.unique()]:
            s=sel if group=='overall' else sel[sel.strength_group==group]
            wide_mse=pd.DataFrame({m:pair_scores(s[s.model==m],'residual_MSE',len(reps)) for m in RESIDUAL_MODELS})
            pool_mse=sel.pivot(index=['repeat','condition'],columns='model',values='residual_MSE')
            energy_share=wide_mse.Zero_Residual.sum()/pool_mse.Zero_Residual.sum()*len(reps)
            for m in RESIDUAL_MODELS:
                q=s[s.model==m]
                p=pair_scores(q,'residual_Pearson',len(reps))
                ms=wide_mse[m]
                lo_p,hi_p=ci(p)
                lo_m,hi_m=ci(ms)
                reduction=100*(wide_mse.Zero_Residual.mean()-ms.mean())/wide_mse.Zero_Residual.mean()
                l,h=ratio_ci(wide_mse.Zero_Residual,ms)
                gi=wide_mse.Zero_Residual-ms
                denom=(pool_mse.Zero_Residual-pool_mse[m]).sum()/len(reps)
                output.append(dict(dataset=bundle.dataset,scope=scope,strength_group=group,model=m,
                                   n_records=len(q),n_unique_pairs=len(ms),n_valid_residual_Pearson=int(p.count()),
                                   residual_Pearson=p.mean(),residual_Pearson_ci95_low=lo_p,residual_Pearson_ci95_high=hi_p,
                                   residual_MSE=ms.mean(),residual_MSE_ci95_low=lo_m,residual_MSE_ci95_high=hi_m,
                                   residual_MSE_reduction_vs_zero_pct=reduction,reduction_pct_ci95_low=l,
                                   reduction_pct_ci95_high=h,**outcomes(gi),
                                   pair_fraction=len(ms)/int(mask.sum()),observed_residual_energy_fraction=energy_share,
                                   share_of_total_MSE_gain_vs_zero=gi.sum()/denom if abs(denom)>1e-12 else np.nan))
            e=effects if group=='overall' else effects[effects.strength_group==group]
            for m,q in e.groupby('method',sort=False):
                totals=effects[effects.method==m].archived_MSE_gain.sum()/len(reps)
                stats=q.groupby('condition').mean(numeric_only=True)
                result=stats.mean().drop(['repeat','fold','n_cells']).to_dict()
                base=stats['reconstructed_MSE_b0']
                full=stats['reconstructed_MSE_full']
                ci_pct=ratio_ci(base,full)
                delta=stats['archived_MSE_gain']
                lo,hi=ci(delta)
                groups.append(dict(dataset=bundle.dataset,scope=scope,strength_group=group,method=m,
                                   n_records=len(q),n_unique_pairs=len(stats),**result,
                                   archived_MSE_gain_ci95_low=lo,archived_MSE_gain_ci95_high=hi,
                                   reduction_b0_to_full_pct=100*(base.mean()-full.mean())/base.mean(),
                                   reduction_b0_to_full_ci95_low=ci_pct[0],reduction_b0_to_full_ci95_high=ci_pct[1],
                                   share_of_total_b0_to_full_MSE_gain=delta.sum()/totals if abs(totals)>1e-12 else np.nan,
                                   **outcomes(delta)))
    d=bundle.dataset
    table(f'{d}_r2_residual_summary.tsv',output)
    table(f'{d}_r2_paired_comparisons.tsv',paired)
    table(f'{d}_r2_attribution_summary.tsv',groups)
    table(f'{d}_r2_per_pair.tsv',scores)
    table(f'{d}_r2_attribution_per_pair.tsv',attr)


def singles(bundle):
    ref=bundle.ref
    all_components=set('+'.join(bundle.pairs).split('+'))
    conditions=[n.removesuffix('+ctrl') for n in ref['single_names']]
    empirical_delta=ref['single_means']-ref['reference']
    idx=[conditions.index(n) for n in ref['targets']]
    y=empirical_delta[idx]
    rows=[]
    for fold in FOLDS:
        pack=bundle.archives[fold]
        fold_components=set('+'.join(pack['conditions']).split('+'))
        for method in NEURAL:
            metrics={}
            for b in ('b0','full'):
                pred=pack[f'd_{method}_{b}'].astype(np.float64)
                metrics.update({f'Pearson_{b}':pearson(y,pred),f'RMSE_{b}':np.sqrt(mse(y-pred)),
                                f'RMS_amplitude_ratio_{b}':np.sqrt(mse(pred)/mse(y))})
            for i,target in enumerate(ref['targets']):
                row=dict(dataset=bundle.dataset,method=method,repeat=int(fold[1]),fold=int(fold[4]),target=target,
                         supervised_at_both_budgets=True,in_test_pairs_this_fold=target in fold_components,
                         component_target=target in all_components,**{k:v[i] for k,v in metrics.items()})
                for k in ('Pearson','RMSE','RMS_amplitude_ratio'):
                    row[k+'_change']=row[k+'_full']-row[k+'_b0']
                rows.append(row)
    frame=pd.DataFrame(rows)
    pairs=frame[frame.in_test_pairs_this_fold]
    need(pairs.target.nunique()==(71 if bundle.dataset=='norman' else 10),'Component target inventory')
    details=[]
    for scope, group in [('test_component_folds',pairs),
                         ('all_folds_component_targets',frame[frame.component_target]),
                         ('all_training_singles',frame)]:
        for method,g in group.groupby('method',sort=False):
            values=g.groupby('target',sort=True).mean(numeric_only=True).drop(
                columns=['repeat','fold','component_target','in_test_pairs_this_fold','supervised_at_both_budgets'])
            counts=g.groupby('target').size()
            target=values.assign(n_fold_fits=counts).reset_index().assign(scope=scope,method=method,dataset=bundle.dataset)
            details.append(target)
    target=pd.concat(details,ignore_index=True)
    summary=[]
    for (s,m),g in target.groupby(['scope','method'],sort=False):
        keys=[k for k in g if k.startswith(('Pearson','RMSE','RMS_amplitude'))]
        summary.append(dict(dataset=bundle.dataset,scope=s,method=m,n_targets=len(g),n_fold_fits=int(g.n_fold_fits.sum()),
                            **g[keys].mean().to_dict(),rmse_worsened_targets=int((g.RMSE_change>1e-6).sum()),
                            rmse_tied_targets=int((g.RMSE_change.abs()<=1e-6).sum()),
                            rmse_improved_targets=int((g.RMSE_change<-1e-6).sum())))
    d=bundle.dataset
    table(f'{d}_single_target_drift.tsv',target)
    table(f'{d}_single_target_drift_per_fold.tsv',frame)
    table(f'{d}_single_target_drift_summary.tsv',summary)


def run(dataset):
    bundle=PredictionSet(dataset)
    scores,attr=residues(bundle)
    summaries(bundle,scores,attr)
    singles(bundle)
    print('REVIEW 2',dataset,len(scores),len(attr),flush=True)
