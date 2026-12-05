"""Post-fit BatchNorm buffer calibration on TRAIN reference inputs, no targets."""
import torch,hashlib
def parameter_hash(model):return hashlib.sha256(b''.join(p.detach().cpu().numpy().tobytes() for p in model.parameters())).hexdigest()
@torch.no_grad()
def calibrate(model,inputs):
 before=parameter_hash(model);model.eval();rows=[]
 assert all(not isinstance(m,torch.nn.Dropout) or m.p==0 for m in model.modules())
 for name,bn in model.named_modules():
  if not isinstance(bn,torch.nn.BatchNorm1d):continue
  values=[]
  hook=bn.register_forward_pre_hook(lambda module,args:values.append(args[0].detach().clone()))
  model(*inputs);hook.remove();x=values[0];mean=x.double().mean(0).to(x.dtype);var=x.double().var(0,unbiased=True).to(x.dtype)
  rows.append(dict(module=name,n=len(x),old_mean_max_gap=float((bn.running_mean-mean).abs().max()),old_var_mean=float(bn.running_var.mean()),
   empirical_var_max=float(var.max()),input_max_range=float((x.max(0).values-x.min(0).values).max())))
  bn.running_mean.copy_(mean);bn.running_var.copy_(var);bn.num_batches_tracked.fill_(1)
 assert parameter_hash(model)==before
 return dict(parameter_sha256_before=before,parameter_sha256_after=parameter_hash(model),parameters_unchanged=True,
  estimator='sequential exact empirical mean/unbiased variance of actual train reference pre-BN activations; preceding BN layers calibrated first',
  no_targets_used=True,no_optimizer_updates=True,no_architecture_change=True,modules=rows)
