"""Single official scoring entry: saved final predictions first, outer truth second."""
import common as C
import numpy as np,pandas as pd

SETS={'new_only':[2,3,4],'with_pilot':[1,2,3,4]};SCOPES=['primary_ge30','all44','low_lt30']
def scope(q,s):return q if s=='all44' else q[q.n_cells.ge(30) if s=='primary_ge30' else q.n_cells.lt(30)]
def summary(frame,keys):
 out=[]
 for values,g in frame.groupby(keys,sort=False):
  if not isinstance(values,tuple):values=(values,)
  for s in SCOPES:
   q=scope(g,s);row=dict(zip(keys,values),scope=s,n_unique_pairs=q.canonical_id.nunique(),n_records=len(q))
   for m in C.METRICS:row[m]=q[m].mean();row[m+'_n_valid']=int(q[m].notna().sum())
   out.append(row)
 return pd.DataFrame(out)
def main():
 assert not (C.OUT/'scoring_complete.json').exists(),'Completed tables retained; never silently replace'
 tasks=C.read(C.OUT/'expected_tasks.tsv');scorer=C.module(C.OUT/'sources/metric_functions.py','frozen_v2_scorer');preds=[];missing=[]
 # Freeze every available final prediction before materialising any outer truth.
 for row in tasks.itertuples():
  task=C.ROOT / row.path;sp=C.fold(row.repeat,row.fold)
  complete = C.done(task) if row.method != 'LA' else ((task/'complete.json').exists() and C.js(task/'complete.json')['prediction_sha256']==C.sha(task/'predictions.npz'))
  if complete:preds.append((row,C.load(task/'predictions.npz')))
  else:
   status=C.js(task/'status.json') if (task/'status.json').exists() else dict(state='PENDING')
   missing +=[dict(method=row.method,repeat=row.repeat,fold=row.fold,canonical_id=x,reason=status.get('error',status['state'])) for x in sp['outer_test']]
 C.dump(C.OUT/'scoring_prediction_freeze.json',dict(at=C.now(),predictions={str(C.ROOT/row.path/'predictions.npz'):C.sha(C.ROOT/row.path/'predictions.npz') for row,_ in preds},missing_rows=len(missing),all_predictions_fixed_before_outer_scoring=True))
 truth=C.load(C.OUT/'data/evaluation_truth.npz');ref=C.load(C.OUT/'data/reference.npz');genes=ref['genes'];ti={n:i for i,n in enumerate(truth['conditions'])};rows=[];undefined=[]
 for task,z in preds:
  names=C.fold(task.repeat,task.fold)['outer_test'];pi=C.indexer(z['conditions'],names);gi=C.indexer(z['genes'],genes);C.check(np.array_equal(z['reference'][gi],ref['reference']),'Scoring reference changed')
  for k,name in enumerate(names):
   values=scorer.scores(truth['y_true'][ti[name]],z['y_pred'][pi[k],gi],ref['reference'],genes);values.pop('truth_top20');values.pop('predicted_top20')
   record=dict(method=task.method,repeat=task.repeat,fold=task.fold,canonical_id=name,n_cells=int(truth['n_cells'][ti[name]]),prediction_available=True,**values);rows.append(record)
   for m in C.METRICS:
    if pd.isna(values[m]):undefined.append(dict(method=task.method,repeat=task.repeat,canonical_id=name,metric=m,reason=values.get(m+'_na_reason','undefined')))
 frame=pd.DataFrame(rows);C.check(not frame.duplicated(['method','repeat','canonical_id']).any(),'Duplicate OOF records');C.tsv(C.OUT/'per_pair_metrics.tsv',frame)
 C.tsv(C.OUT/'missing_predictions.tsv',pd.DataFrame(missing,columns=['method','repeat','fold','canonical_id','reason']));C.tsv(C.OUT/'undefined_metrics.tsv',pd.DataFrame(undefined,columns=['method','repeat','canonical_id','metric','reason']))
 C.tsv(C.OUT/'fold_metrics_summary.tsv',summary(frame,['method','repeat','fold']));rs=summary(frame,['method','repeat']);C.tsv(C.OUT/'repeat_summary.tsv',rs)
 avg=[]
 for name,repeats in SETS.items():
  for method in [*C.METHODS,'LA']:
   for pair in truth['conditions']:
    q=frame[frame.method.eq(method)&frame.repeat.isin(repeats)&frame.canonical_id.eq(pair)];valid=len(q)==len(repeats);row=dict(aggregate_set=name,method=method,canonical_id=pair,n_cells=int(truth['n_cells'][ti[pair]]),n_required_repeats=len(repeats),n_available_repeats=len(q),prediction_available=valid)
    for m in C.METRICS:row[m]=q[m].mean() if valid and q[m].notna().all() else np.nan
    avg.append(row)
 avg=pd.DataFrame(avg);C.tsv(C.OUT/'pair_averaged_metrics.tsv',avg);aggregate=summary(avg,['aggregate_set','method'])
 for i,row in aggregate.iterrows():
  q=rs[rs.method.eq(row.method)&rs.repeat.isin(SETS[row.aggregate_set])&rs.scope.eq(row.scope)]
  for m in C.METRICS:aggregate.loc[i,m+'_repeat_SD']=q[m].std(ddof=1)
 aggregate['SD_interpretation']='split/initialization/sampling variation, not independent replication or full uncertainty';C.tsv(C.OUT/'aggregate_summary.tsv',aggregate)
 pairrows=[]
 for comp in ['Ridge','Empirical_Additive','SPED']:
  comparator=frame[frame.method.eq(comp)]
  for method in [*C.METHODS,'LA']:
   if method==comp:continue
   merged=frame[frame.method.eq(method)].merge(comparator[['repeat','canonical_id']+C.METRICS],on=['repeat','canonical_id'],suffixes=('','_comparator'),validate='one_to_one')
   for _,r in merged.iterrows():
    row=dict(method=method,comparator=comp,repeat=r['repeat'],fold=r['fold'],canonical_id=r.canonical_id,n_cells=r.n_cells)
    for m in C.METRICS:row[m+'_gain']=r[m]-r[m+'_comparator'] if m in C.HIGHER else r[m+'_comparator']-r[m]
    pairrows.append(row)
 pair=pd.DataFrame(pairrows);C.tsv(C.OUT/'paired_comparisons.tsv',pair)
 for output,keys in [('paired_repeat_summary.tsv',['method','comparator','repeat']),('paired_fold_summary.tsv',['method','comparator','repeat','fold'])]:
  records=[]
  for values,g in pair.groupby(keys,sort=False):
   for s in SCOPES:
    q=scope(g,s)
    for m in C.METRICS:
     v=q[m+'_gain'].dropna();records.append(dict(zip(keys,values),scope=s,metric=m,n_common=len(v),mean_gain=v.mean(),median_gain=v.median(),wins=int(v.gt(C.TIE).sum()),ties=int(v.abs().le(C.TIE).sum()),losses=int(v.lt(-C.TIE).sum())))
  C.tsv(C.OUT/output,records)
 pa=[]
 for name,repeats in SETS.items():
  q=pair[pair.repeat.isin(repeats)]
  for (method,comp,condition),g in q.groupby(['method','comparator','canonical_id'],sort=False):
   if len(g)!=len(repeats):continue
   row=dict(aggregate_set=name,method=method,comparator=comp,canonical_id=condition,n_cells=int(g.n_cells.iloc[0]))
   for m in C.METRICS:row[m+'_gain']=g[m+'_gain'].mean() if g[m+'_gain'].notna().all() else np.nan
   pa.append(row)
 pa=pd.DataFrame(pa);C.tsv(C.OUT/'paired_pair_averaged.tsv',pa);ps=[]
 for keys,g in pa.groupby(['aggregate_set','method','comparator'],sort=False):
  for s in SCOPES:
   q=scope(g,s)
   for m in C.METRICS:
    values=q[m+'_gain'].dropna();ps.append(dict(zip(['aggregate_set','method','comparator'],keys),scope=s,metric=m,n_common=len(values),mean_gain=values.mean(),median_gain=values.median(),wins=int(values.gt(C.TIE).sum()),ties=int(values.abs().le(C.TIE).sum()),losses=int(values.lt(-C.TIE).sum()),positive='method better than comparator'))
 C.tsv(C.OUT/'paired_summary.tsv',ps)
 # No refitting: each TF exclusion is a scoring subset of exactly the same predictions.
 mf=C.read(C.OUT/'fold_manifest.tsv');ann=mf[mf.repeat.eq(1)][['canonical_id','A_gene','B_gene']];loo=[]
 for name in SETS:
  q=pa[pa.aggregate_set.eq(name)&pa.method.eq('SPED')&pa.comparator.isin(['Ridge','Empirical_Additive'])].merge(ann,on='canonical_id',validate='many_to_one');q=scope(q,'primary_ge30')
  for comp in q.comparator.unique():
   original=q[q.comparator.eq(comp)].MAE_gain.mean()
   for tf in sorted(set(ann.A_gene)|set(ann.B_gene)):
    z=q[q.comparator.eq(comp)&~(q.A_gene.eq(tf)|q.B_gene.eq(tf))];values=z.MAE_gain
    loo.append(dict(aggregate_set=name,excluded_TF=tf,comparator=comp,n_unique_pairs=len(z),original_mean_gain=original,mean_gain=values.mean(),median_gain=values.median(),wins=int(values.gt(C.TIE).sum()),ties=int(values.abs().le(C.TIE).sum()),losses=int(values.lt(-C.TIE).sum()),direction_changed=bool(original*values.mean()<0),no_retraining=True))
 C.tsv(C.OUT/'leave_one_TF_out.tsv',loo)
 C.dump(C.OUT/'scoring_complete.json',dict(at=C.now(),n_oof_rows=len(frame),n_missing_predictions=len(missing),undefined_metric_values=len(undefined),test_truth_only_for_final_scoring=True,no_old_neural_predictions_used=True))
 print('SCORED',len(frame),'rows; missing',len(missing),'undefined',len(undefined),flush=True)

if __name__=='__main__':main()
