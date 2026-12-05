"""Single-family specialization of formal S2a Stage 1.

The forward path, zero loss term, shuffle, denominator, optimizer and updates
match the formal worker. A single device transfer per epoch records all batch
losses, replacing per-batch transfers needed for mixed-family bookkeeping.
"""
import numpy as np
import torch


def fit(model, method, opt, data, reference, device, generator, order_hash, epochs):
    all_losses = []
    n = data['n_cells']
    n_batches = (n+255)//256
    logs = []
    common_decoder = model.decoder if method=='SPED' else model.effect_decoder
    embedding = model.embedding if method=='SPED' else model.gene_emb
    for epoch in range(1,epochs+1):
        model.train()
        order = torch.randperm(n,generator=generator)
        order_hash.update(order.numpy().tobytes())
        perm=order.to(device)
        xs=data['cell_x'][perm]
        g1s=data['cell_g1'][perm]
        g2s=data['cell_g2'][perm]
        tids=data['cell_tid'][perm]
        all_losses.clear()
        for start in range(0,n,256):
            window=slice(start,start+256)
            y=xs[window]
            a,b=g1s[window],g2s[window]
            doubles=(tids[window]==1).float().unsqueeze(1)
            eff=common_decoder(embedding.weight)
            out=reference+eff[a]+eff[b]*doubles
            mse=((out-y)**2).mean(dim=1)
            loss=mse.sum()*0.0+mse.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            all_losses.append(loss.detach())
        values=torch.stack(all_losses).cpu().tolist()
        if not np.isfinite(values).all():
            raise FloatingPointError(f'Nonfinite loss {method} epoch {epoch}')
        avg=sum(values)/len(values)
        logs.append(dict(stage='stage1_cell',stage_step=epoch,global_step=epoch,lr=1e-3,
                         batches_in_epoch=n_batches,cum_optimizer_steps=epoch*n_batches,
                         train_loss=avg,train_single_loss=avg,train_double_loss=0.))
        if epoch%5==0:
            print('S2a_STAGE1_SINGLE_ONLY',method,epoch,'loss',avg,flush=True)
    return logs,[1e-3]*epochs,n_batches*epochs
