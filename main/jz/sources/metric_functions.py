"""Prespecified scoring only: no fitting, selection or expression transformation."""
import numpy as np


def pearson(a,b):
    a=np.asarray(a,dtype=np.float64);b=np.asarray(b,dtype=np.float64)
    if not (np.isfinite(a).all() and np.isfinite(b).all()):return np.nan,'nonfinite_vector'
    if np.ptp(a)==0:return np.nan,'constant_truth_vector'
    if np.ptp(b)==0:return np.nan,'constant_prediction_vector'
    ac=a-a.mean();bc=b-b.mean();den=np.linalg.norm(ac)*np.linalg.norm(bc)
    if den==0:return np.nan,'numerically_zero_centered_norm'
    return float(np.clip(np.dot(ac,bc)/den,-1,1)),''


def top20(delta,genes):
    # Tie-break by gene ID, independent of the archived output-column order.
    assert len(delta)>=20 and len(set(genes))==len(genes)
    return np.lexsort((np.asarray(genes,dtype=str),-np.abs(delta)))[:20]


def scores(truth,pred,reference,genes):
    truth=np.asarray(truth,dtype=np.float64);pred=np.asarray(pred,dtype=np.float64);reference=np.asarray(reference,dtype=np.float64)
    error=pred-truth;dt=truth-reference;dp=pred-reference;weight=np.abs(dt);total=weight.sum()
    it=top20(dt,genes);ip=top20(dp,genes);rho,reason=pearson(dt,dp);toprho,topreason=pearson(dt[it],dp[it])
    return dict(MAE=float(np.abs(error).mean()),RMSE=float(np.sqrt(np.square(error).mean())),
                WMSE_proxyref=float(np.sum(np.square(error)*weight)/total) if total>0 else np.nan,
                reference_centered_Pearson=rho,top20_Pearson=toprho,top20_recall=len(set(it)&set(ip))/20,
                WMSE_proxyref_na_reason='' if total>0 else 'zero_sum_absolute_truth_change',
                reference_centered_Pearson_na_reason=reason,top20_Pearson_na_reason=topreason,
                wmse_weight_sum=float(total),truth_top20=it,predicted_top20=ip)
