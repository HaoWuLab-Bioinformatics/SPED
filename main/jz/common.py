"""Frozen JZ v2 workflow; every write is restricted to this new experiment tree."""
from __future__ import annotations
import os
os.environ.update(OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',NUMBA_NUM_THREADS='4',PYTHONDONTWRITEBYTECODE='1')
for _key,_name in [('MPLCONFIGDIR','matplotlib'),('NUMBA_CACHE_DIR','numba'),('XDG_CACHE_HOME','xdg'),('CUDA_CACHE_PATH','cuda'),('TORCH_HOME','torch'),('PYTORCH_KERNEL_CACHE_PATH','kernel'),('TRITON_CACHE_DIR','triton')]:os.environ[_key]=os.path.join(os.path.dirname(__file__),'runtime_cache',_name)
_tmp_directory=os.path.join(os.path.dirname(__file__),'runtime_cache','tmp')
os.makedirs(_tmp_directory,exist_ok=True)
os.environ['TMPDIR']=_tmp_directory
import tempfile
tempfile.tempdir=_tmp_directory
from pathlib import Path
import json,hashlib,random,math,importlib.util
from datetime import datetime,timezone
import numpy as np,pandas as pd,torch
OUT=Path(__file__).resolve().parent;ROOT=Path(__file__).resolve().parents[2];PY=Path(__import__("sys").executable)
METHODS=['SPED','SPED_I','Compositional','CPA_style','GEARS','Empirical_Additive','OLS','Ridge','Global_Mean']
NEURAL=METHODS[:5];METRICS=['MAE','RMSE','WMSE_proxyref','reference_centered_Pearson','top20_Pearson','top20_recall'];HIGHER=set(METRICS[3:]);TIE=1e-6
PASS_DIR=None
def now():return datetime.now(timezone.utc).isoformat()
def check(ok,msg):
 if not ok:raise AssertionError(msg)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
def ah(x):x=np.ascontiguousarray(x);return hashlib.sha256(x.dtype.str.encode()+str(x.shape).encode()+x.tobytes()).hexdigest()
def js(p):return json.loads(Path(p).read_text())
def dump(p,x,replace=False):
 p=Path(p);check(OUT in p.parents,'Write outside new output tree');p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w' if replace else 'x') as f:json.dump(x,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n')
def tsv(p,x,replace=False):
 p=Path(p);check(OUT in p.parents,'Write outside new tree');p.parent.mkdir(parents=True,exist_ok=True)
 pd.DataFrame(x).to_csv(p,sep='\t',index=False,na_rep='NA',mode='w' if replace else 'x')
def read(p):return pd.read_csv(p,sep='\t',float_precision='round_trip')
def load(p):
 with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def module(p,name):
 s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def set_deterministic(seed):
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 if torch.cuda.is_available():torch.cuda.manual_seed_all(seed);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
def parse_condition_ids(names,pert):
 lookup={x:i for i,x in enumerate(pert)};a=[];b=[];t=[]
 for x in names:
  parts=str(x).split('+');check(len(parts) in [1,2],'Unexpected triple/control');a.append(lookup[parts[0]]);b.append(lookup[parts[1]] if len(parts)==2 else len(pert));t.append(len(parts)-1)
 return np.asarray(a),np.asarray(b),np.asarray(t)
def design(names,pert):
 x=np.zeros((len(names),len(pert)))
 for i,n in enumerate(names):
  for g in str(n).split('+'):x[i,pert.index(g)]=1
 return x
def indexer(a,b,exact=True):
 a=list(map(str,a));b=list(map(str,b));check(len(a)==len(set(a)) and len(b)==len(set(b)),'Duplicate identifiers');check(set(b)<=set(a) and (not exact or set(a)==set(b)),'Identifier mismatch');d={x:i for i,x in enumerate(a)};return np.array([d[x] for x in b])
def eval_condition_matrix(y,p,r,genes):
 y=np.asarray(y,dtype=float);p=np.asarray(p,dtype=float);d=p-y;a=y-r;b=p-r;a=a-a.mean(1,keepdims=True);b=b-b.mean(1,keepdims=True);den=np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1);good=den>0
 rho=np.sum(a[good]*b[good],axis=1)/den[good]
 return dict(val_MAE=float(abs(d).mean(1).mean()),val_RMSE=float(np.sqrt(np.mean(d*d,axis=1)).mean()),val_reference_centered_Pearson=float(rho.mean()) if len(rho) else np.nan,val_Pearson_valid=int(good.sum()))
def compute_cap_warning(maes,best_epoch,last_epoch,max_epochs,near_cap_margin=10):
 why=[]
 if last_epoch>=max_epochs:why.append('hit_max_cap')
 if best_epoch>=max_epochs-near_cap_margin:why.append('best_near_cap')
 if len(maes)>=5 and maes[-5]-maes[-1]>max(1e-6,1e-4*maes[-5]) and np.polyfit(np.arange(5),maes[-5:],1)[0]<0:why.append('tail_still_improving')
 return bool(why),why
def fold(r,f):return js(ROOT/'main/jz/splits'/f'r{r}_f{f}'/'split.json')
def pack(r,f,stage):return load(OUT/'folds'/f'r{r}_f{f}'/f'{stage}_inputs.npz')
def done(task):
 p=Path(task)/'complete.json'
 if not p.exists():return False
 d=js(p);return d.get('passed',False) and d['configuration_sha256']==sha(Path(task)/'config.json') and all(Path(p).exists() and sha(p)==h for p,h in d['artifacts'].items())
def complete(task,files,**kw):dump(Path(task)/'complete.json',dict(passed=True,at=now(),configuration_sha256=sha(Path(task)/'config.json'),artifacts={str(p):sha(p) for p in files},**kw))
def snapshot(model,name,**extra):
 if PASS_DIR is not None:torch.save(dict(state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},**extra),PASS_DIR/name)
def best_snapshot(model,step,mae):
 if PASS_DIR is None:return
 path=PASS_DIR/'selection_best.pt'
 # Called strictly when a lower validation MAE is observed; ties remain earliest.
 torch.save(dict(state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},selected_step=int(step),validation_MAE=float(mae)),path)
