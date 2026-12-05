"""Replay the formal single-only loss with the original fold seeds on A800."""
import argparse
import importlib
import json
import os
import sys
import time

import numpy as np
import torch

from settings import BUDGET, DATA, FOLDS, ROOT, RUN, STRATEGY, fold_info, need, refs, write_json, writepack, table


def api(dataset):
    sys.path.insert(0, str(ROOT / 'main' / dataset))
    common = importlib.import_module('common')
    if dataset == 'norman':
        common.ROOT = ROOT
        common.ORIG_CV = ROOT / 'inputs/norman'
        common.PILOT_DIR = ROOT / 'src/norman'
    models = importlib.import_module('models')
    module = 'worker_sped' if dataset == 'norman' else 's2a'
    path = RUN / 'formal' / dataset / f'{module}.py'
    spec = importlib.util.spec_from_file_location(f'diagnostics_{dataset}', path)
    trainer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer)
    return common, models, trainer


def inputs(dataset, common, ref, device):
    source = DATA[dataset]
    if dataset == 'norman':
        labels = np.load(source / 'single_labels.npy')
        values = np.array(np.load(source / 'single_expression.npy', mmap_mode='r'))
    else:
        all_labels = np.load(source / 'cell_labels.npy')
        keep = np.isin(all_labels, ref['single_names'])
        labels = all_labels[keep]
        values = np.load(source / 'expression.npy', mmap_mode='r')[keep]
    singles = ref['single_names'].tolist()
    targets = ref['targets'].tolist()
    need(set(labels) == set(singles), 'Single-only rows')
    counts = np.array([np.count_nonzero(labels == name) for name in singles])
    weights = np.sqrt(counts)
    weights /= weights.sum()
    data = dict(n_cells=len(values), n_single_cells=len(values), n_double_cells=0,
                n_singles=len(singles), n_doubles=0,
                cell_x=torch.as_tensor(values, dtype=torch.float32, device=device),
                cond_means=torch.as_tensor(ref['single_means'], dtype=torch.float32, device=device),
                cond_is_single=torch.ones(len(singles), dtype=torch.bool, device=device),
                cond_weights=torch.as_tensor(weights, dtype=torch.float32, device=device),
                double_pair_ids=torch.empty((0, 2), dtype=torch.long, device=device))
    for prefix, names in [('cell', labels.tolist()), ('cond', singles)]:
        a, b, kind = common.parse_condition_ids(names, targets)
        need(np.all(kind == 0), 'Double condition in zero-budget tensors')
        data.update({f'{prefix}_g1': torch.as_tensor(a, dtype=torch.long, device=device),
                     f'{prefix}_g2': torch.as_tensor(np.minimum(b, len(targets)-1), dtype=torch.long, device=device),
                     f'{prefix}_tid': torch.as_tensor(kind, dtype=torch.long, device=device),
                     f'{prefix}_branch_idx': torch.zeros(len(names), dtype=torch.long, device=device)})
    return data


@torch.no_grad()
def exported(model, method, test, ref, ref_t, trainer, device, zero=False):
    model.eval()
    targets = ref['targets'].tolist()
    if method == 'SPED':
        effects = model.decoder(model.embedding.weight)
    else:
        effects = model.effect_decoder(model.gene_emb.weight)
    if method == 'SPED_I' and zero:
        # With the official zero initialization, these parameters receive no updates.
        out = model.interaction_module[-1]
        need(not torch.count_nonzero(out.weight).item() and not torch.count_nonzero(out.bias).item(),
             'Zero-budget branch parameters changed')
    pred, branch = trainer.predict_pairs(model, method, test, targets, ref_t, device)
    if zero:
        need(not branch.any(), 'Zero-budget branch output')
    return dict(conditions=np.array(test), genes=ref['genes'], targets=ref['targets'],
                reference=ref['reference'], y_pred=pred, explicit_branch=branch.astype(np.float32),
                single_delta=effects.cpu().numpy())


def run(dataset, methods, folds, device):
    os.environ["S2A_FAST_ZERO"] = "1"
    common, models, trainer = api(dataset)
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    need(device.startswith('cuda') and torch.cuda.is_available(), 'GPU required')
    (RUN / 'cache').mkdir(exist_ok=True)
    (RUN / 'logs').mkdir(exist_ok=True)
    ref = refs(dataset)
    ref_t = torch.as_tensor(ref['reference'], dtype=torch.float32, device=device)
    data = inputs(dataset, common, ref, device)
    for fold in folds:
        spec = fold_info(dataset, fold)
        if dataset == 'jz':
            plan = json.loads((BUDGET / 'splits/tasks.json').read_text())
            frozen = next(task for task in plan if task['id'] == f'Jz_{fold}_b0')
            need(frozen['test'] == spec['test'] and
                 all(frozen[k] == spec[k] for k in ['init_seed', 'batch_seed']), f'Seed and split {fold}')
        for method in methods:
            name = f'{dataset}_{fold}_{method}_b0'
            directory = RUN / 'cache' / 'zero'
            directory.mkdir(exist_ok=True)
            receipt = directory / f'{name}.json'
            if receipt.is_file():
                continue
            start = time.monotonic()
            print('START', name, 'GPU', torch.cuda.get_device_name(device), flush=True)
            result = trainer.fit_s2a_pass(method, spec['init_seed'], spec['batch_seed'], data, ref_t, ref['genes'],
                                          ref['targets'].tolist(), 50, 50, None, None, None, device)
            history = result['history']
            need(len(history) == 100 and all(x['train_double_loss'] == 0 for x in history) and
                 result['stage1_lrs'] == [1e-3]*50 and len(result['stage2_lrs']) == 50 and
                 result['cum_optimizer_steps'] == 50*((data['n_cells']+255)//256)+50 and
                 not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32,
                 f'Zero-budget training integrity {name}')
            torch.save(dict(state={k: v.cpu() for k, v in result['model'].state_dict().items()},
                            fold=fold, method=method, strategy=STRATEGY, init_seed=spec['init_seed'],
                            batch_seed=spec['batch_seed'], stage1_epochs=50, stage2_steps=50),
                       directory / f'{name}.pt')
            writepack(directory / f'{name}.npz',
                      **exported(result['model'], method, spec['test'], ref, ref_t, trainer, device, zero=True))
            table(f'logs/{name}_history.tsv', history)
            write_json(receipt, dict(strategy=STRATEGY, method=method, fold=fold, dataset=dataset,
                       epochs=50, steps=50, fit_double_cells=0, fit_double_conditions=0,
                       single_cells=data['n_cells'], init_seed=spec['init_seed'], batch_seed=spec['batch_seed'],
                       initial_common_sha256=result['initial_common_sha256'],
                       minibatch_order_sha256=result['minibatch_order_sha256'], stage2_lrs=result['stage2_lrs'],
                       fp32=True, tf32=False, gpu=torch.cuda.get_device_name(device),
                       stage1_implementation='single_family_batched_logging' if os.environ.get('S2A_FAST_ZERO')=='1'
                       else 'formal_direct',
                       visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                       seconds=round(time.monotonic()-start, 3)))
            print('DONE', name, round(time.monotonic()-start, 3), flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('dataset', choices=['norman', 'jz'])
    cli.add_argument('--device', default='cuda:0')
    cli.add_argument('--shard', type=int, default=0)
    cli.add_argument('--shards', type=int, default=1)
    args = cli.parse_args()
    run(args.dataset, ['SPED', 'SPED_I'] if args.dataset == 'norman' else ['SPED_I'],
        FOLDS[args.shard::args.shards], args.device)
