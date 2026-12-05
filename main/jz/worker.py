"""Fresh S2a/cell-method inner selection + full refit. No outer truth is loaded."""
import common as C
import torch,numpy as np,argparse,fcntl,time,traceback,hashlib,os

def atomic_dump_state(model,path,**kw):
 torch.save(dict(state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},**kw),path)
def tensors(sp,stage,method,device):
 pack=C.pack(sp['repeat'],sp['fold'],stage);labels=np.load(C.OUT/'data/cell_labels.npy');x=np.load(C.OUT/'data/expression.npy',mmap_mode='r');ix=pack['cell_indices'];allowed=labels[ix]
 C.check(set(allowed)==set(pack['conditions']) and not set(allowed)&set(sp['outer_test']),'Outer expression isolation failed')
 if stage=='inner':C.check(not set(allowed)&set(sp['inner_val']),'Inner validation entered fit')
 sxix=ix[np.char.find(allowed,'+')<0];dxix=ix[np.char.find(allowed,'+')>=0]
 sx=np.asarray(x[sxix]);sl=labels[sxix];dx=np.asarray(x[dxix]);dl=labels[dxix];singles=pack['constructs'].tolist();fit=sp['inner_train'] if stage=='inner' else sp['outer_train']
 if method in ['SPED','SPED_I']:
  from s2a import build_training_tensors
  data=build_training_tensors(fit,singles,singles,pack['means'][:10],sx,sl,dx,dl,device)
  C.check(np.max(abs(data['cond_weights'].cpu().numpy()-pack['sqrt_weights']))<1e-7,'Sqrt weight source differs')
 else:
  from cell_methods import build_cell_tensors
  data=build_cell_tensors(fit,singles,singles,sx,sl,dx,dl,device)
 return pack,data

def replay_checkpoint(task,device='cpu'):
 import models as M
 ck=torch.load(task/'checkpoint.pt',map_location='cpu',weights_only=False);cfg=C.js(task/'config.json');sp=C.fold(cfg['repeat'],cfg['fold']);method=cfg['method'];pert=ck['constructs'];ref=torch.tensor(ck['model_reference_fp32'],dtype=torch.float32,device=device)
 if method=='SPED':model=M.build_sped(10,cfg['init_seed'],device)
 elif method=='SPED_I':model,_=M.build_sped_i_matched(10,2000,cfg['init_seed'],device)
 elif method=='Compositional':model=M.build_compositional(10,2000,cfg['init_seed'],device)
 else:model=M.build_cpa_style(10,2000,cfg['init_seed'],device)
 if method=='CPA_style':
  model=model.double();model.load_state_dict(ck['state'],strict=True);model.eval();g1,g2,t=C.parse_condition_ids(sp['outer_test'],pert)
  with torch.inference_mode():p=model(torch.tensor(g1,device=device),torch.tensor(g2,device=device),torch.tensor(t,device=device),ref.double()[None].expand(len(g1),-1)).cpu().numpy()
  return p,np.zeros_like(p)
 model.load_state_dict(ck['state'],strict=True);model.eval()
 if method in ['SPED','SPED_I']:
  from s2a import predict_pairs
  return predict_pairs(model,method,sp['outer_test'],pert,ref,device)
 from cell_methods import eval_model_pairs
 p,_,_=eval_model_pairs(model,method,sp['outer_test'],pert,ref,device);return p,np.zeros_like(p)

def run(method,r,f,device):
 task=C.OUT/'tasks'/method/f'r{r}_f{f}';cfg=C.js(task/'config.json');sp=C.fold(r,f)
 with (task/'task.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  if C.done(task):print('VERIFIED_SKIP',method,r,f,flush=True);return
  C.check((C.OUT/'preflight.json').exists() and C.js(C.OUT/'preflight.json')['passed'],'CPU preflight required')
  C.dump(task/'status.json',dict(state='RUNNING',pid=os.getpid(),at=C.now()),replace=True)
  start=time.monotonic();pack,data=tensors(sp,'inner',method,device);genes=pack['genes'];pert=pack['constructs'].tolist();ref=torch.tensor(pack['reference'].astype('float32'),device=device)
  # An incomplete pass is not silently used as a selected checkpoint.
  for stage in ['inner','refit']:(task/stage).mkdir(exist_ok=True)
  C.PASS_DIR=task/'inner'
  if method in ['SPED','SPED_I']:
   from s2a import fit_s2a_pass
   inner=fit_s2a_pass(method,cfg['init_seed'],cfg['batch_seed'],data,ref,genes,pert,50,50,None,sp['inner_val'],pack['val_truth'],device)
   chosen=int(np.argmin(inner['stage2_val_maes']));best=float(inner['stage2_val_maes'][chosen]);timeline=dict(stage1_lrs=inner['stage1_lrs'],stage2_lrs_full=inner['stage2_lrs'],stage2_lrs_replayed=inner['stage2_lrs'][:chosen],selected_stage1_epochs=50,selected_stage2_steps=chosen,events=[dict(after_stage1_epoch=50,freeze='none',unfreeze='none',optimizer='reset AdamW lr1e-4',branch='jointlytrainable both stages')])
   warning,reasons=C.compute_cap_warning(inner['stage2_val_maes'][1:],chosen,50,50,near_cap_margin=5);last=100;bestepoch=50+chosen
   inner_audit={k:inner[k] for k in ['initial_common_sha256','minibatch_order_sha256','cum_optimizer_steps']}
  else:
   from cell_methods import run_training_pass
   inner=run_training_pass(method,cfg['init_seed'],cfg['batch_seed'],data,ref,genes,pert,500,None,sp['inner_val'],pack['val_truth'],device)
   chosen=int(inner['best_epoch']);best=float(inner['best_raw_mae']);timeline=dict(lr_full=inner['lr_timeline'],lr_replayed=inner['lr_timeline'][:chosen],selected_epochs=chosen,events='plateau LR timeline selected using allowed inner condition means only')
   warning,reasons=C.compute_cap_warning(inner['val_maes'],chosen,inner['last_epoch'],500);last=inner['last_epoch'];bestepoch=chosen
   inner_audit={k:inner[k] for k in ['init_sha256','minibatch_order_sha256','cum_optimizer_steps','stop_reason','grad_clip_steps','max_preclip_grad_norm']}
  C.tsv(task/'inner/history.tsv',inner['history']);C.dump(task/'lr_timeline.json',timeline)
  C.dump(task/'selection.json',dict(best_epoch=bestepoch,last_epoch=last,best_validation_MAE=best,selected_stage2_steps=chosen if method in ['SPED','SPED_I'] else None,cap_warning=warning,cap_warning_reasons=reasons,minimum_epoch_applies_to='inner search; final refit replays selected raw-minimum length',no_outer_truth=True,selected_stage2_zero_warning=bool(method in ['SPED','SPED_I'] and chosen==0)))
  n_inner=data['n_cells'];del inner,data
  if device.startswith('cuda'):torch.cuda.empty_cache()
  finalpack,data=tensors(sp,'refit',method,device);C.PASS_DIR=task/'refit'
  if method in ['SPED','SPED_I']:
   final=fit_s2a_pass(method,cfg['init_seed'],cfg['batch_seed'],data,ref,genes,pert,50,chosen,timeline['stage2_lrs_replayed'],None,None,device)
   C.check(inner_audit['initial_common_sha256']==final['initial_common_sha256'],'Inner/refit initialization differs')
   state={k:v.detach().cpu().clone() for k,v in final['model'].state_dict().items()}
  else:
   final=run_training_pass(method,cfg['init_seed'],cfg['batch_seed'],data,ref,genes,pert,chosen,timeline['lr_replayed'],None,None,device)
   C.check(inner_audit['init_sha256']==final['init_sha256'],'Inner/refit initialization differs')
   state={k:v.detach().cpu().clone() for k,v in final['model'].state_dict().items()}
  C.tsv(task/'refit/history.tsv',final['history'])
  if method=='CPA_style':
   import models as M
   a,b,t=C.parse_condition_ids(sp['outer_test'],pert)
   # Calibration consumes the training reference only, before outer predictions.
   from copy import deepcopy
   cal=deepcopy(final['model']).double();audit=M.calibrate_cpa_bn(cal,256,ref.double());state={k:v.detach().cpu().clone() for k,v in cal.state_dict().items()};C.dump(task/'BN_calibration.json',audit)
  torch.save(dict(state=state,method=method,config=cfg,constructs=pert,genes=genes.tolist(),model_reference_fp32=pack['reference'].astype('float32'),selected_epoch=bestepoch,training_stage='final refit from scratch',new_v2_training=True),task/'checkpoint.pt')
  # Only now read test IDENTIFIERS (no truth) and infer.
  if method in ['SPED','SPED_I']:
   from s2a import predict_pairs
   p,branch=predict_pairs(final['model'],method,sp['outer_test'],pert,ref,device)
  elif method=='CPA_style':
   cal.eval()
   with torch.inference_mode():p=cal(torch.tensor(a,device=device),torch.tensor(b,device=device),torch.tensor(t,device=device),ref.double()[None].expand(len(a),-1)).cpu().numpy()
   branch=np.zeros_like(p)
  else:
   from cell_methods import eval_model_pairs
   p,_,_=eval_model_pairs(final['model'],method,sp['outer_test'],pert,ref,device);branch=np.zeros_like(p)
  C.check(p.shape==(len(sp['outer_test']),2000) and np.isfinite(p).all(),'Invalid predictions')
  np.savez_compressed(task/'predictions.npz',conditions=np.asarray(sp['outer_test']),genes=genes,reference=pack['reference'],y_pred=p,backbone=p-branch,explicit_branch=branch)
  audit=dict(method=method,repeat=r,fold=f,unit='stage1 all actual cells;stage2 sqrt-cellcount weighted condition means' if method in ['SPED','SPED_I'] else 'all actual cells;perbatch single/double familymeans',n_inner_target_cells=n_inner,n_final_target_cells=data['n_cells'],n_inner_train_double=len(sp['inner_train']),n_inner_val_double=len(sp['inner_val']),n_final_fit_double=len(sp['outer_train']),n_single_conditions=10,n_test=len(sp['outer_test']),single_family_weight=1,double_family_weight=1,inner=inner_audit,final={k:final[k] for k in ['cum_optimizer_steps','minibatch_order_sha256']},parameter_freeze='none',branch_trainability='joint both stages' if method=='SPED_I' else 'not applicable',best_epoch=bestepoch,last_epoch=last,CAP_WARNING=warning,CAP_WARNING_reasons=reasons,no_outer_expression=True,elapsed_seconds=time.monotonic()-start)
  if method in ['SPED','SPED_I']:audit['initial_common_sha256']=final['initial_common_sha256']
  C.dump(task/'audit.json',audit)
  files=[task/n for n in ['config.json','checkpoint.pt','predictions.npz','selection.json','lr_timeline.json','audit.json','inner/history.tsv','refit/history.tsv']]
  files +=list(task.glob('inner/*.pt'))+list(task.glob('refit/*.pt'))
  if method=='CPA_style':files.append(task/'BN_calibration.json')
  C.complete(task,files,method=method,repeat=r,fold=f,source='new-v2-neural-training')
  C.dump(task/'status.json',dict(state='COMPLETE',at=C.now()),replace=True);print('COMPLETE',method,r,f,'selected',bestepoch,'seconds',audit['elapsed_seconds'],flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--method',required=True);p.add_argument('--repeat',type=int,required=True);p.add_argument('--fold',type=int,required=True);p.add_argument('--device',default='cuda:0');a=p.parse_args();torch.set_num_threads(4);torch.set_num_interop_threads(1)
 try:run(a.method,a.repeat,a.fold,a.device)
 except Exception:
  task=C.OUT/'tasks'/a.method/f'r{a.repeat}_f{a.fold}';C.dump(task/f'failure_{time.time_ns()}.json',dict(at=C.now(),error=traceback.format_exc()));C.dump(task/'status.json',dict(state='FAILED',at=C.now(),error=traceback.format_exc()),replace=True);raise
