"""Fresh analytic fits to frozen full training means, before any scoring."""
import common as C
import numpy as np

def main():
 for r in range(1,5):
  for f in range(1,6):
   sp=C.fold(r,f);z=C.pack(r,f,'refit');pert=z['constructs'].tolist();D=C.design(z['conditions'],pert);T=C.design(sp['outer_test'],pert);y=z['means']-z['reference'];rank=int(np.linalg.matrix_rank(D));single=z['means'][:10];count=z['n_cells'];means={n:v for n,v in zip(pert,single)}
   for method in C.METHODS[5:]:
    task=C.OUT/'tasks'/method/f'r{r}_f{f}'
    if C.done(task):continue
    if method=='Empirical_Additive':pred=np.stack([means[n.split('+')[0]]+means[n.split('+')[1]]-z['reference'] for n in sp['outer_test']]);coeff=np.zeros((0,2000));resid=0.
    elif method=='Global_Mean':v=np.average(z['means'],axis=0,weights=count);pred=np.repeat(v[None],len(T),axis=0);coeff=v[None];resid=0.
    else:
     coeff=np.linalg.lstsq(D,y,rcond=None)[0] if method=='OLS' else np.linalg.solve(D.T@D+np.eye(10),D.T@y);pred=z['reference']+T@coeff;resid=float(np.linalg.norm(D@coeff-y))
    np.savez_compressed(task/'fit.npz',conditions=z['conditions'],genes=z['genes'],reference=z['reference'],weights=coeff,design=D,rank=rank,training_n_cells=count)
    np.savez_compressed(task/'predictions.npz',conditions=np.asarray(sp['outer_test']),genes=z['genes'],reference=z['reference'],y_pred=pred)
    audit=dict(method=method,repeat=r,fold=f,n_final_fit_double=0 if method=='Empirical_Additive' else len(sp['outer_train']),n_available_double_budget=len(sp['outer_train']),n_single_conditions=10,n_final_target_cells=int(count.sum()),unit='condition means' if method in ['OLS','Ridge'] else ('original cell count weighted condition means' if method=='Global_Mean' else 'observed single means;no parameter fitting'),rank=rank,residual_frobenius=resid,alpha=1 if method=='Ridge' else None,intercept=False,proxy_rows_used=0,no_test_expression=True,numerically_finite=bool(np.isfinite(pred).all()))
    C.dump(task/'audit.json',audit);C.complete(task,[task/'config.json',task/'fit.npz',task/'predictions.npz',task/'audit.json'],method=method,repeat=r,fold=f,source='fresh analytic v2 fit')
 print('BASELINES COMPLETE 80/80',flush=True)

if __name__=='__main__':main()
