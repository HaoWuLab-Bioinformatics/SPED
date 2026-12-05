"""Check the budget adapter against the unmodified formal routines on synthetic responses."""
import argparse

import numpy as np
import torch

from fit import tensors_for
from shared import RUN, inner_split, official, put, require


def exercise(dataset, device):
    common, models, trainer = official(dataset)
    pert = ['A', 'B', 'C', 'D']
    singles = [p + '+ctrl' for p in pert] if dataset == 'Norman' else pert
    gene = np.array([f'g{i:04d}' for i in range(2000)])
    rng = np.random.default_rng(491)
    r = rng.uniform(0.1, 0.4, 2000).astype(np.float32)
    ref_t = torch.as_tensor(r, device=device)
    sl = np.repeat(singles, [33, 37, 41, 39])
    sx = rng.uniform(0.1, 0.5, (len(sl), 2000)).astype(np.float32)
    dm = np.array(['A+B', 'A+C', 'A+D', 'B+C', 'B+D'])
    dl = np.repeat(dm, [17, 36, 28, 26, 30])
    dx = rng.uniform(0.1, 0.5, (len(dl), 2000)).astype(np.float32)
    sm = np.stack([sx[sl == c].mean(0, dtype=np.float64) for c in singles])
    ref = dict(singles=singles, perturbations=pert, single_means=sm)
    initial = models.build_sped(len(pert), 123, device)
    start_sha = models.common_param_sha(initial, 'SPED')
    results = []

    for budget in ([0, 5] if dataset == 'Norman' else [0, 2, 5]):
        fit, val = inner_split(dataset, dm[:budget].tolist(), 991)
        ix = np.isin(dl, fit)
        d = tensors_for(common, trainer, fit, ref, sx, sl, dx[ix] if fit else None, dl[ix] if fit else None, device)
        if budget == 0:
            double_weight = d['cond_weights'][~d['cond_is_single']]
            effect = initial.decoder(initial.embedding.weight)
            out = ref_t + effect[d['cond_g1']] + effect[d['cond_g2']] * (d['cond_tid'] == 1).float()[:, None]
            empty = (double_weight * ((out-d['cond_means'])**2).mean(1)[~d['cond_is_single']]).sum()
            grads = torch.autograd.grad(empty, tuple(initial.parameters()))
            require(empty.item() == 0.0 and all(torch.count_nonzero(x).item() == 0 for x in grads),
                    'Empty double family leaks gradients')
            require(abs(float(d['cond_weights'].sum()) - 1.0) < 1e-7, 'Zero single weights')
            a = trainer.fit_s2a_pass('SPED', 123, 321, d, ref_t, gene, pert, 2, 2, None, None, None, device)
            require(all(h['train_double_loss'] == 0 for h in a['history']) and
                    models.common_param_sha(a['model'], 'SPED') != start_sha, 'Zero parameter/loss probe')
            results.append(dict(budget=0, zero_double_gradient=True, single_weights_sum=float(d['cond_weights'].sum()),
                                state_updated=True, optimizer_steps=a['cum_optimizer_steps']))
            continue
        if budget == 2:
            require(len(fit) == len(val) == 1, 'B=2 split')
        baseline = trainer.build_training_tensors(fit, singles, pert, sm, sx, sl, dx, dl, device)
        require(all(torch.equal(d[k], baseline[k]) if torch.is_tensor(d[k]) else d[k] == baseline[k] for k in d),
                'Positive input tensor mismatch')
        val_y = np.stack([dx[dl == c].mean(axis=0, dtype=np.float64) for c in val])
        one = trainer.fit_s2a_pass('SPED', 123, 321, baseline, ref_t, gene, pert, 2, 2, None, val, val_y, device)
        two = trainer.fit_s2a_pass('SPED', 123, 321, d, ref_t, gene, pert, 2, 2, None, val, val_y, device)
        p1, _ = trainer.predict_pairs(one['model'], 'SPED', dm.tolist(), pert, ref_t, device)
        p2, _ = trainer.predict_pairs(two['model'], 'SPED', dm.tolist(), pert, ref_t, device)
        require(np.array_equal(p1, p2) and one['history'] == two['history'] and
                models.common_param_sha(one['model'], 'SPED') == models.common_param_sha(two['model'], 'SPED'),
                'Forward, loss or update differs for nonempty doubles')
        all_fit = sorted(dm[:budget].tolist())
        all_ix = np.isin(dl, all_fit)
        final = tensors_for(common, trainer, all_fit, ref, sx, sl, dx[all_ix], dl[all_ix], device)
        chosen = int(np.argmin(two['stage2_val_maes']))
        replay = two['stage2_lrs'][:chosen]
        fitted = trainer.fit_s2a_pass('SPED', 123, 321, final, ref_t, gene, pert, 2, chosen, replay, None, None, device)
        require(fitted['stage2_lrs'] == replay and final['n_doubles'] == budget and
                fitted['initial_common_sha256'] == two['initial_common_sha256'], 'Refit did not recover validation pair and replay')
        results.append(dict(budget=budget, inner_fit=len(fit), inner_val=len(val), final_fit=final['n_doubles'],
                            identical_forward_loss_parameters=True, selected_step=chosen))
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    torch.set_num_threads(1 if args.device == "cpu" else 2)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    results = {dataset: exercise(dataset, args.device) for dataset in ('Norman', 'Jz')}
    put(RUN/f"synthetic_validation_{args.device.replace(':', '')}.json",
        dict(passed=True, device=args.device, cases=results, isolated_from_real_expression=True))
    print('SYNTHETIC_OK', args.device, flush=True)
