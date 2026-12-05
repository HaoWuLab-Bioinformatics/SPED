"""Gene-set calibration, shared label permutations and same-half technical reference."""
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from pair_statistics import (BOOT_SEED, N_BOOT, TIE, PredictionSet, base_summary, ci, compare, comparison_rows,
                             mean, outcomes, pair_scores, pearson, scope_frame)
from prepare_halves import seed
from settings import ANALYSIS_MODELS, FOLDS, RUN, fold_info, indexes, need, npz, table, writepack

PERMUTATIONS=1000
PERM_SEED=730031
DUP='Split_Half_Reference'
DUP0='Split_Half_Reference_b0_center'
SCORE_MODELS=ANALYSIS_MODELS+[DUP,DUP0]


def metric_names(dataset):
    common=['Pearson_ref','Pearson_centered_single','Pearson_centered_train_gm','MAE','RMSE']
    return common+(['Pearson_centered_train_double'] if dataset=='jz' else [])


def metrics(y,p,mask,centers):
    a,b=y[...,mask],p[...,mask]
    error=a-b
    values={k:pearson(a-c[mask],b-c[mask]) for k,c in centers.items()}
    values['MAE']=np.mean(abs(error),axis=-1)
    values['RMSE']=np.sqrt(np.mean(error**2,axis=-1))
    return values


def center_maps(bundle):
    ref=bundle.ref
    primary=dict(Pearson_ref=ref['reference'],Pearson_centered_single=ref['train_single_equal'])
    maps, audits = {}, []
    for fold in FOLDS:
        pack=bundle.archives[fold]
        fit=fold_info(bundle.dataset,fold)['train']
        need(set(fit).isdisjoint(pack['conditions']) and set(fit)|set(pack['conditions'])==set(bundle.pairs),
             f'Outer train/test for centering {fold}')
        idx=indexes(bundle.pairs,fit)
        global_mean=pack['p_Global_Mean_full'][0]
        need(np.all(global_mean==pack['p_Global_Mean_full']), 'Global Mean changed within fold')
        expected=np.average(np.vstack([ref['single_means'],ref['y_full'][idx]]),axis=0,
                            weights=np.r_[ref['single_counts'],ref['n_cells'][idx]])
        gm_gap=float(np.max(abs(expected-global_mean)))
        need(gm_gap<1e-6,f'Training Global Mean {fold} {gm_gap}')
        diag=dict(primary)
        if bundle.dataset=='jz':
            diag['Pearson_centered_train_double']=ref['y_full'][idx].mean(axis=0)
        zero={**diag,'Pearson_centered_train_gm':ref['train_single_cellweighted']}
        full={**diag,'Pearson_centered_train_gm':global_mean}
        maps[fold]={'b0':zero,'full':full}
        audits.append(dict(dataset=bundle.dataset,fold=fold,training_single_conditions=len(ref['single_names']),
                           training_double_conditions=len(fit),global_mean_max_abs_recomp=gm_gap))
    table(f'{bundle.dataset}_r3_center_audit.tsv',audits)
    writepack(RUN/'cache'/f'{bundle.dataset}_r3_centers.npz',**{
        f'{fold}_{budget}_{name}':ref for fold,m in maps.items()
        for budget,names in m.items() for name,ref in names.items()})
    return maps


def geneset(bundle,name,i=None):
    if name=='G1':
        return bundle.ref['mask_g1'][i]
    return bundle.ref['mask_'+name.lower()]


def full_cell(bundle,centers,gene_sets):
    rows=[]
    for r in range(4):
        for i in range(len(bundle.pairs)):
            point=bundle.row(r,i)
            fold=f'r{r+1}_f{point["fold"]}'
            for name in gene_sets:
                mask=geneset(bundle,name,i)
                for model in ANALYSIS_MODELS:
                    budget=model.rsplit('_',1)[1]
                    y=bundle.ref['y_full'][i]
                    p=bundle.pred[model][r,i]
                    score=metrics(y,p,mask,centers[fold][budget])
                    reason='prediction_or_truth_near_constant'
                    rows.append(dict(**point,gene_set=name,model=model,n_genes=int(mask.sum()),truth_kind='full_cell',**score,
                                     **{f'{k}_NA_reason':reason if not np.isfinite(v) else '' for k,v in score.items()
                                        if k.startswith('Pearson')}))
    return pd.DataFrame(rows)


def paired_tables(bundle,frame,metric_names_for_dataset):
    comparisons=[]
    effects=[]
    primary_model='SPED_full'
    choices=[(primary_model,m) for m in ANALYSIS_MODELS if m!=primary_model]
    remaining=[m for m in ANALYSIS_MODELS if m!=primary_model]
    choices += [(b,a) for a,b in combinations(remaining,2)]
    for scope,(reps,allowed) in bundle.scopes.items():
        sel=scope_frame(frame,reps,bundle.pairs[allowed])
        comparisons.extend(dict(dataset=bundle.dataset,scope=scope,**v) for v in
                           comparison_rows(sel,ANALYSIS_MODELS,['gene_set'],reps,metric_names_for_dataset,choices))
        for model,g in sel.groupby('model',sort=False):
            for gs,h in g.groupby('gene_set',sort=False):
                center_metrics=[m for m in metric_names_for_dataset if m.startswith('Pearson')]
                wide=pd.DataFrame({m:pair_scores(h,m,len(reps)) for m in center_metrics})
                for adjust in center_metrics[1:]:
                    effects.append(dict(dataset=bundle.dataset,scope=scope,model=model,gene_set=gs,
                                        contrast='center_minus_reference',metric='Pearson',
                                        **rename_comparison(compare(wide,adjust,'Pearson_ref',1,len(reps)))))
            for metric in metric_names_for_dataset:
                wide=pd.DataFrame({gs:pair_scores(h,metric,len(reps)) for gs,h in g.groupby('gene_set',sort=False)})
                for adjusted in [k for k in wide if k!='G0']:
                    direc=-1 if metric in ('MAE','RMSE') else 1
                    effects.append(dict(dataset=bundle.dataset,scope=scope,model=model,gene_set=adjusted,
                                        contrast='mask_vs_G0',metric=metric,
                                        **rename_comparison(compare(wide,adjusted,'G0',direc,len(reps)))))
    d=bundle.dataset
    table(f'{d}_r3_paired_comparisons.tsv',comparisons)
    table(f'{d}_r3_calibration_effects.tsv',effects)


def rename_comparison(row):
    row['level']=row.pop('method')
    row['reference_level']=row.pop('comparator')
    return row


def permutations(bundle,centers,gene_sets):
    rows, raw, archives=[],[],{}
    d=bundle.dataset
    cols=metric_names(d)
    y=bundle.ref['y_full']
    for scope,(reps,eligible) in bundle.scopes.items():
        for gs in gene_sets:
            mask=geneset(bundle,gs)
            sub={m:{key:np.full((PERMUTATIONS+1,4,len(y)),np.nan) for key in cols} for m in ANALYSIS_MODELS}
            for r in reps:
                for f in range(1,6):
                    fold=f'r{r+1}_f{f}'
                    idx=np.flatnonzero((bundle.fold[r]==f)&eligible)
                    if len(idx)==0:
                        continue
                    order=np.arange(len(idx))
                    perm=np.stack([order]+[np.random.default_rng(seed(PERM_SEED,'label_permutation',
                                   f'repeat={r+1}|fold={f}|perm_id={k}')).permutation(len(idx))
                                   for k in range(PERMUTATIONS)]).astype(np.int16)
                    archives[f'{scope}_{fold}_pair_indices']=idx
                    archives[f'{scope}_{fold}_permutations']=perm[1:]
                    for model in ANALYSIS_MODELS:
                        c=centers[fold][model.rsplit('_',1)[1]]
                        p=bundle.pred[model][r,idx]
                        cross=metrics(y[idx,None,:],p[None,:,:],mask,c)
                        for metric,matrix in cross.items():
                            sub[model][metric][:,r,idx]=matrix[order[None,:],perm]
            for model in ANALYSIS_MODELS:
                for metric,val in sub[model].items():
                    planned=val[:,reps][:,:,eligible]
                    good=np.isfinite(planned).all(axis=(0,1))
                    series=mean(planned[:,:,good],axis=(1,2))
                    valid=np.isfinite(series[1:])
                    tail=series[1:][valid]>=series[0] if metric.startswith('Pearson') else series[1:][valid]<=series[0]
                    qlo,qhi=np.percentile(series[1:][valid],[2.5,97.5]) if valid.any() else (np.nan,np.nan)
                    rec=dict(dataset=d,scope=scope,gene_set=gs,model=model,metric=metric,n_genes=int(mask.sum()),
                             observed_same_support=series[0],null_mean=float(mean(series[1:])),null_95_low=qlo,null_95_high=qhi,
                             permutation_seed=PERM_SEED,n_permutations=PERMUTATIONS,n_valid_permutations=int(valid.sum()),
                             n_planned_pairs=int(eligible.sum()),n_valid_pairs=int(good.sum()),
                             n_valid_records=int(good.sum())*len(reps),
                             monte_carlo_p=(1+tail.sum())/(1+valid.sum()) if valid.any() else np.nan)
                    rows.append(rec)
                    raw.extend(dict(dataset=d,scope=scope,gene_set=gs,model=model,metric=metric,
                                    permutation_id=k,score=v) for k,v in enumerate(series[1:]))
    table(f'{d}_r3_permutation_summary.tsv',rows)
    table(f'{d}_r3_permutation_scores.tsv.gz',raw)
    writepack(RUN/'cache'/f'{d}_r3_permutation_maps.npz',conditions=bundle.pairs,**archives)


def split_half(bundle,centers,sets,full_frame):
    d=bundle.dataset
    ref=bundle.ref
    halves=npz(RUN/'cache'/f'{d}_half_means.npz')
    selected=np.flatnonzero(ref['selected'])
    need(np.array_equal(halves['conditions'],bundle.pairs[selected]),'Split-half condition identities')
    names=metric_names(d)
    rows=[]
    split_scores={}
    for gs in sets:
        mask=geneset(bundle,gs)
        cube=np.full((len(SCORE_MODELS),4,len(selected),50,2,len(names)),np.nan)
        for k,i in enumerate(selected):
            # Direction 0 predicts H2 from H1; direction 1 predicts H1 from H2.
            y=halves['means'][k,:,::-1,:]
            p_ref=halves['means'][k]
            for r in range(4):
                point=bundle.row(r,i)
                fold=f'r{r+1}_f{point["fold"]}'
                for j,model in enumerate(SCORE_MODELS):
                    p=p_ref if model in (DUP,DUP0) else bundle.pred[model][r,i]
                    budget='b0' if model==DUP0 or model.endswith('_b0') else 'full'
                    result=metrics(y,p,mask,centers[fold][budget])
                    arr=np.stack([result[m] for m in names],axis=-1)
                    cube[j,r,k]=arr
                    avg=mean(mean(arr,axis=1),axis=0)
                    rows.append(dict(**point,model=model,gene_set=gs,n_genes=int(mask.sum()),truth_kind='half_cell',
                                     n_splits=50,n_directions=2,**dict(zip(names,avg)),
                                     **{f'{m}_n_valid_split_directions':int(np.isfinite(arr[...,ix]).sum())
                                        for ix,m in enumerate(names)}))
        split_scores[gs]=cube
    writepack(RUN/'cache'/f'{d}_r3_per_split_scores.npz',condition=bundle.pairs[selected],
              models=np.array(SCORE_MODELS),metrics=np.array(names),**split_scores)
    half=pd.DataFrame(rows)
    half_scopes={s:(r,m) for s,(r,m) in bundle.scopes.items() if np.all(ref['selected'][m])}
    table(f'{d}_r3_split_half_per_pair.tsv',half)
    table(f'{d}_r3_split_half_summary.tsv',base_summary(half,d,['gene_set','model','truth_kind'],half_scopes,ref,names))
    same_scope=full_frame[full_frame.gene_set.isin(sets)]
    table(f'{d}_r3_split_half_full_sample_summary.tsv',
          base_summary(same_scope,d,['gene_set','model','truth_kind'],half_scopes,ref,names))
    half_gaps(bundle,half,half_scopes,names)


def half_gaps(bundle,frame,scopes,names):
    d=bundle.dataset
    stats,details,cell_strata,refs=[],[],[],[]
    for scope,(reps,mask) in scopes.items():
        data=scope_frame(frame,reps,bundle.pairs[mask])
        for metric in names:
            comps=[(m,DUP0 if metric=='Pearson_centered_train_gm' and m.endswith('_b0') else DUP)
                   for m in ANALYSIS_MODELS]
            stats.extend(dict(dataset=d,scope=scope,truth_kind='half_cell',**v) for v in
                         comparison_rows(data,SCORE_MODELS,['gene_set'],reps,[metric],comps))
        for gs,group in data.groupby('gene_set',sort=False):
            for metric in names:
                for model in ['SPED_b0','SPED_full']:
                    technical=DUP0 if metric=='Pearson_centered_train_gm' and model.endswith('_b0') else DUP
                    ref=pair_scores(group[group.model==technical],metric,len(reps))
                    pred=pair_scores(group[group.model==model],metric,len(reps))
                    cells=bundle.ref['n_cells'][indexes(bundle.pairs,pred.index)]
                    direc=1 if metric.startswith('Pearson') else -1
                    gain=direc*(pred-ref)
                    rows=pd.DataFrame(dict(n_cells=cells,model_score=pred,split_half_score=ref,gain=gain))
                    by_count=rows.dropna().sort_values('n_cells',kind='stable')
                    nd=len(by_count)
                    effect=spearmanr(np.log(by_count.n_cells),by_count.gain) if nd>2 else None
                    lo,hi=ci(gain)
                    head=dict(dataset=d,scope=scope,gene_set=gs,model=model,metric=metric,truth_kind='half_cell')
                    refs.append(dict(**head,n_valid_pairs=nd,n_unique_pairs=len(rows),mean_gain=gain.mean(),
                                     ci95_low=lo,ci95_high=hi,**outcomes(gain),
                                     spearman_gap_vs_log_n_cells=float(effect.statistic) if effect else np.nan,
                                     spearman_p=float(effect.pvalue) if effect else np.nan,
                                     pearson_gap_vs_log_n_cells=float(pearson(np.log(by_count.n_cells),by_count.gain))
                                     if nd>2 else np.nan))
                    for index,rec in rows.iterrows():
                        details.append(dict(**head,condition=index,**rec.to_dict()))
                    for label, chunk in zip(('small','medium','large'),np.array_split(np.arange(nd),3)):
                        if not len(chunk):
                            continue
                        g=by_count.iloc[chunk]
                        cell_strata.append(dict(**head,cell_count_tertile=label,n_pairs=len(g),
                                                min_n_cells=int(g.n_cells.min()),max_n_cells=int(g.n_cells.max()),
                                                mean_gain=g.gain.mean(),**outcomes(g.gain)))
    table(f'{d}_r3_split_half_paired_comparisons.tsv',stats)
    table(f'{d}_r3_split_half_sped_vs_reference.tsv',refs)
    table(f'{d}_r3_split_half_sped_vs_reference_per_pair.tsv',details)
    table(f'{d}_r3_split_half_cell_count_strata.tsv',cell_strata)


def run(dataset):
    bundle=PredictionSet(dataset)
    d=bundle.dataset
    centers=center_maps(bundle)
    names=metric_names(d)
    all_sets=['G0','G1','G2'] if d=='norman' else ['G0','G2']
    diagnosis=['G2'] if d=='norman' else ['G0','G2']
    frame=full_cell(bundle,centers,all_sets)
    table(f'{d}_r3_per_pair.tsv',frame)
    table(f'{d}_r3_calibration_summary.tsv',base_summary(frame,d,['gene_set','model','truth_kind'],
                                                         bundle.scopes,bundle.ref,names))
    paired_tables(bundle,frame,names)
    permutations(bundle,centers,diagnosis)
    split_half(bundle,centers,diagnosis,frame)
    print('REVIEW 3',d,len(frame),flush=True)
