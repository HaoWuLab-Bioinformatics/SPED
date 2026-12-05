"""Official GEARS0.1.2 architecture/loss; v2 selection/schedule/proxy adapter."""
import common as C
import numpy as np,torch,types,time,argparse,fcntl,traceback,os,hashlib

def graph(r,f,stage):
 root=C.OUT/'folds'/f'r{r}_f{f}';dest=root/f'{stage}_GEARS_graph';dest.mkdir(exist_ok=True);p=dest/'graphs.pt';z=C.load(root/f'{stage}_gears_pool.npz')
 if p.exists():
  meta=C.js(dest/'manifest.json');C.check(meta['input_sha256']==C.sha(root/f'{stage}_gears_pool.npz'),'Graph input changed');return torch.load(p,map_location='cpu',weights_only=False)
 from sources_helper import edges
 with np.errstate(invalid='ignore',divide='ignore'):sim=np.nan_to_num(abs(np.corrcoef(z['X'].astype(float),rowvar=False)))
 np.fill_diagonal(sim,1);co,cow=edges(sim);mapping=C.read(C.OUT/'data/target_graph_mapping.tsv').sort_values('perturbation_index');ann=C.js(C.OUT/'data/GO_annotations.json')['terms'];go=np.eye(10)
 for i,x in enumerate(mapping.gene):
  for j,y in enumerate(mapping.gene):
   a=set(ann[x]);b=set(ann[y]);go[i,j]=len(a&b)/len(a|b)
 ge,gw=edges(go,k=9,threshold=.10000000000001);C.check(set(ge.flatten().tolist())==set(range(10)),'Not all ORFs mapped')
 filters={n:np.flatnonzero(np.any(z['X'][z['conditions']==n]!=0,axis=0)) for n in sorted(set(z['conditions']))}
 sp=C.fold(r,f);expected=set(C.pack(r,f,stage)['conditions']);C.check(set(filters)==expected and not expected&set(sp['outer_test']),'Graph leakage')
 if stage=='inner':C.check(not expected&set(sp['inner_val']),'Inner graph leakage')
 g=dict(co=co,co_w=cow,go=ge,go_w=gw,filters=filters,constructs=mapping.construct.to_numpy(dtype=str),genes=z['genes']);torch.save(g,p)
 C.dump(dest/'manifest.json',dict(input_sha256=C.sha(root/f'{stage}_gears_pool.npz'),graph_sha256=C.sha(p),conditions=sorted(filters),n_target_cells=len(z['X']),coexpression='absPearson on allowed sampled targets only;k20+.self threshold.4',masks='any_nonzero within each fit condition',GO_source_sha256=C.sha(C.OUT/'data/GO_annotations.json'),n_expression_nodes=2000,n_ORF_nodes=10,extra_expression_nodes=0,no_outer_expression=True,no_inner_validation_expression=(stage=='inner'),no_proxy_ctrl_training_targets=True))
 return g
def config(g,device):return dict(hidden_size=64,num_go_gnn_layers=1,num_gene_gnn_layers=1,decoder_hidden_size=16,num_genes=2000,num_perts=10,uncertainty=False,no_perturb=False,device=device,G_coexpress=g['co'],G_coexpress_weight=g['co_w'],G_go=g['go'],G_go_weight=g['go_w'])
def fastbatch(x,indices):return types.SimpleNamespace(x=x.reshape(-1,1),pert_idx=indices,batch=torch.arange(len(x),device=x.device).repeat_interleave(2000))
@torch.inference_mode()
def infer_slow(net,labels,proxy,constructs,batchsize=64):
 net.eval();lookup={n:i for i,n in enumerate(constructs)};result=[]
 for condition in labels:
  ids=[lookup[t] for t in condition.split('+')];pieces=[]
  for i in range(0,640,batchsize):pieces.append(net(fastbatch(proxy[i:i+batchsize],[ids]*len(proxy[i:i+batchsize]))).cpu().numpy())
  result.append(np.concatenate(pieces).mean(0,dtype=float))
 return np.asarray(result)
@torch.inference_mode()
def infer(net,labels,proxy,constructs,batchsize=64):
 # Exact CPU arithmetic reuse, admitted on training-side predictions only.
 # The official model uses basal x only in its last residual addition.
 # Keep the frozen64-slot graph behavior and every actual proxy row.
 if proxy.device.type!='cpu' or batchsize!=64 or len(proxy)!=640:
  return infer_slow(net,labels,proxy,constructs,batchsize)
 C.check(C.js(C.OUT/'GEARS_fast_inference_admission.json')['passed'],'Training-side arithmetic admission required')
 net.eval();lookup={n:i for i,n in enumerate(constructs)};result=[]
 for condition in labels:
  ids=[lookup[t] for t in condition.split('+')]
  delta=net(fastbatch(torch.zeros((64,2000),dtype=proxy.dtype,device=proxy.device),[ids]*64))
  values=(proxy+delta.repeat(10,1)).numpy()
  result.append(values.mean(0,dtype=np.float64))
 return np.asarray(result)

def fit(r,f,stage,device,epochs,replay=None):
 from gears.model import GEARS_Model
 from gears.utils import loss_fct
 task=C.OUT/'tasks/GEARS'/f'r{r}_f{f}';dest=task/stage;dest.mkdir(exist_ok=True);sp=C.fold(r,f);C.set_deterministic(sp['init_seed']);g=graph(r,f,stage);net=GEARS_Model(config(g,device)).to(device);initial=C.ah(np.concatenate([p.detach().cpu().numpy().ravel() for p in net.parameters()]))
 z=C.load(C.OUT/'folds'/f'r{r}_f{f}'/f'{stage}_gears_pool.npz');allowed=set(z['conditions']);C.check(allowed==set(C.pack(r,f,stage)['conditions']),'Fit pool conditions disagree')
 x=torch.tensor(z['X'],device=device);proxy=torch.tensor(z['proxy_X'],device=device);labels=z['conditions'];lookup={n:i for i,n in enumerate(g['constructs'])};pertids=[[lookup[t] for t in n.split('+')] for n in labels]
 native_ref=torch.tensor(z['proxy_X'].mean(0,dtype=float),dtype=torch.float32,device=device);optimizer=torch.optim.Adam(net.parameters(),lr=.001,weight_decay=.0005)
 gen=torch.Generator().manual_seed(sp['batch_seed']);history=[];lrs=[];best=1;raw=float('inf');effective=float('inf');no_lr=no_es=steps=0;order=hashlib.sha256();valmaes=[];clipsteps=0;maxgrad=0.;stop='max_epochs' if replay is None else 'selected_refit_length';val=C.pack(r,f,'inner') if stage=='inner' else None
 for ep in range(1,epochs+1):
  if replay is not None:
   for pg in optimizer.param_groups:pg['lr']=float(replay[ep-1])
  lr=optimizer.param_groups[0]['lr'];lrs.append(lr);net.train();permutation=torch.randperm(len(x),generator=gen).numpy();order.update(permutation.tobytes());ranges=[(i,min(i+32,len(x))) for i in range(0,len(x),32)]
  if len(x)%32==1 and len(ranges)>1:ranges[-2:]=[(ranges[-2][0],len(x))]
  losses=[];seen=0;ls=[];ld=[];native_ls=[];native_ld=[]
  for a,b in ranges:
   ix=permutation[a:b];basal=np.random.randint(640,size=len(ix));inp=proxy[torch.tensor(basal,device=device)];target=x[torch.tensor(ix,device=device)];batch=fastbatch(inp,[pertids[i] for i in ix]);optimizer.zero_grad(set_to_none=True);pred=net(batch)
   loss=loss_fct(pred,target,labels[ix],ctrl=native_ref,dict_filter=g['filters'],direction_lambda=.1);C.check(torch.isfinite(loss).item(),'GEARS nonfinite loss');loss.backward()
   high=max(float(p.grad.detach().abs().max()) for p in net.parameters() if p.grad is not None);maxgrad=max(maxgrad,high);clipsteps+=int(high>1);torch.nn.utils.clip_grad_value_(net.parameters(),1.);optimizer.step();steps+=1;seen+=len(ix);losses.append(float(loss.detach()))
   with torch.no_grad():
    mse=(pred-target).square().mean(1);single=np.array(['+' not in n for n in labels[ix]])
    if single.any():
     sm=torch.tensor(single,device=device);ls.append(float(mse[sm].mean()));native_ls.append(float(loss_fct(pred.detach()[sm],target[sm],labels[ix][single],ctrl=native_ref,dict_filter=g['filters'],direction_lambda=.1)))
    if (~single).any():
     dm=torch.tensor(~single,device=device);ld.append(float(mse[dm].mean()));native_ld.append(float(loss_fct(pred.detach()[dm],target[dm],labels[ix][~single],ctrl=native_ref,dict_filter=g['filters'],direction_lambda=.1)))
  C.check(seen==len(x),'A target was dropped/duplicated')
  row=dict(epoch=ep,lr=lr,batches_in_epoch=len(ranges),cum_optimizer_steps=steps,train_loss=float(np.mean(losses)),train_single_MSE_diagnostic=float(np.mean(ls)) if ls else np.nan,train_double_MSE_diagnostic=float(np.mean(ld)) if ld else np.nan,train_single_loss=float(np.mean(native_ls)) if native_ls else np.nan,train_double_loss=float(np.mean(native_ld)) if native_ld else np.nan,n_targets_seen=seen,last_batch=ranges[-1][1]-ranges[-1][0])
  if val is not None:
   vp=infer(net,sp['inner_val'],proxy,g['constructs']);vm=C.eval_condition_matrix(val['val_truth'],vp,val['reference'],val['genes']);row.update(vm);m=vm['val_MAE'];valmaes.append(m)
   if m<raw:raw=m;best=ep;torch.save(dict(state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()},epoch=ep),dest/'selection_best.pt')
   if ep==1 or m<effective-max(1e-6,1e-4*effective):effective=m;no_lr=no_es=0
   else:no_lr+=1;no_es+=1
   row.update(no_improve_lr=no_lr,no_improve_es=no_es,best_epoch_so_far=best)
   if no_lr>=10:
    for pg in optimizer.param_groups:pg['lr']=max(1e-6,lr*.5)
    no_lr=0
  history.append(row)
  if ep%5==0:print('GEARS',r,f,stage,ep,'loss',row['train_loss'],'val',row.get('val_MAE'),flush=True)
  if val is not None and ep>=50 and no_es>=30:stop='early_stop_patience30';break
 C.tsv(dest/'history.tsv',history);torch.save(dict(state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()},last_epoch=len(history)),dest/'last_checkpoint.pt')
 return dict(model=net,graph=g,proxy=proxy,initial_sha=initial,order_sha=order.hexdigest(),history=history,lr_timeline=lrs,best_epoch=best,best_MAE=raw,last_epoch=len(history),val_maes=valmaes,n_target_cells=len(x),steps=steps,stop_reason=stop,grad_clip_steps=clipsteps,max_preclip_gradient=maxgrad)
def run(r,f,device):
 task=C.OUT/'tasks/GEARS'/f'r{r}_f{f}';cfg=C.js(task/'config.json');sp=C.fold(r,f);begin=time.monotonic()
 with (task/'task.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  if C.done(task):return
  C.dump(task/'status.json',dict(state='RUNNING',at=C.now(),pid=os.getpid()),replace=True)
  inside=fit(r,f,'inner',device,500);k=inside['best_epoch'];warning,reasons=C.compute_cap_warning(inside['val_maes'],k,inside['last_epoch'],500)
  timeline=dict(lr_full=inside['lr_timeline'],lr_replayed=inside['lr_timeline'][:k],selected_epochs=k);C.dump(task/'lr_timeline.json',timeline)
  audit_inner={x:inside[x] for x in ['initial_sha','order_sha','n_target_cells','steps','stop_reason','grad_clip_steps','max_preclip_gradient','last_epoch','best_MAE']};del inside
  if device.startswith('cuda'):torch.cuda.empty_cache()
  final=fit(r,f,'refit',device,k,timeline['lr_replayed']);C.check(final['initial_sha']==audit_inner['initial_sha'],'GEARS initial state differs across refit');pack=C.pack(r,f,'refit')
  torch.save(dict(state={k:v.detach().cpu().clone() for k,v in final['model'].state_dict().items()},config=cfg,model_config_version='GEARS0.1.2 original core',genes=pack['genes'],constructs=final['graph']['constructs'],selected_epoch=k,graph_path=str(C.OUT/'folds'/f'r{r}_f{f}'/'refit_GEARS_graph/graphs.pt'),new_v2_training=True),task/'checkpoint.pt')
  pred=infer(final['model'],sp['outer_test'],final['proxy'],final['graph']['constructs']);C.check(np.isfinite(pred).all(),'GEARS invalid prediction')
  np.savez_compressed(task/'predictions.npz',conditions=np.asarray(sp['outer_test']),genes=pack['genes'],reference=pack['reference'],y_pred=pred)
  C.dump(task/'selection.json',dict(best_epoch=k,last_epoch=audit_inner['last_epoch'],best_validation_MAE=audit_inner['best_MAE'],CAP_WARNING=warning,reasons=reasons))
  C.dump(task/'audit.json',dict(method='GEARS',repeat=r,fold=f,unit='old deterministic capped64 real targets per condition;officialnative fourthpower+direction loss',n_inner_target_cells=audit_inner['n_target_cells'],n_final_target_cells=final['n_target_cells'],n_final_fit_double=len(sp['outer_train']),n_inner_train_double=len(sp['inner_train']),n_inner_val_double=len(sp['inner_val']),n_single_conditions=10,n_test=len(sp['outer_test']),proxy_cells=640,proxy_overlap_single_targets=640,proxy_ctrl_training_target_rows=0,proxy_type='synthetic/proxy basal input from actual TF+GFP cells; not true control',inner=audit_inner,final=dict(cum_optimizer_steps=final['steps'],minibatch_order_sha256=final['order_sha']),initial_sha=final['initial_sha'],best_epoch=k,last_epoch=audit_inner['last_epoch'],CAP_WARNING=warning,CAP_WARNING_reasons=reasons,no_outer_expression=True,elapsed_seconds=time.monotonic()-begin))
  files=[task/x for x in ['config.json','checkpoint.pt','predictions.npz','selection.json','lr_timeline.json','audit.json','inner/history.tsv','refit/history.tsv','inner/selection_best.pt','inner/last_checkpoint.pt','refit/last_checkpoint.pt']];C.complete(task,files,method='GEARS',repeat=r,fold=f,source='fresh v2 officialcore adaptedprotocol');C.dump(task/'status.json',dict(state='COMPLETE',at=C.now()),replace=True);print('COMPLETE GEARS',r,f,'best',k,flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--repeat',type=int,required=True);p.add_argument('--fold',type=int,required=True);p.add_argument('--device',default='cuda:0');p.add_argument('--graphs-only',action='store_true');a=p.parse_args();torch.set_num_threads(4);torch.set_num_interop_threads(1)
 try:
  if a.graphs_only:graph(a.repeat,a.fold,'inner');graph(a.repeat,a.fold,'refit')
  else:run(a.repeat,a.fold,a.device)
 except Exception:
  task=C.OUT/'tasks/GEARS'/f'r{a.repeat}_f{a.fold}';C.dump(task/f'failure_{time.time_ns()}.json',dict(error=traceback.format_exc(),at=C.now()));C.dump(task/'status.json',dict(state='FAILED',error=traceback.format_exc(),at=C.now()),replace=True);raise
