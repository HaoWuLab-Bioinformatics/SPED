"""Verify source hashes and export checkpoint decoders with archived double predictions."""
import argparse
from functools import lru_cache

import numpy as np
import torch

from settings import (ANALYSIS_MODELS, BASELINES, BUDGET, FOLDS, FORMAL, LA, NEURAL, RUN, STRATEGY,
                      digest, fold_info, indexes, js, need, npz, read, refs, table, verified_task, writepack)
from train_b0 import api, exported

REPLAY_BOUND = 1e-5


def align(source, test, ref, exact_pairs=True):
    cond = source['conditions'].astype(str)
    genes = source['genes'].astype(str)
    need(np.array_equal(genes, ref['genes']), 'Prediction gene order')
    need(np.array_equal(source['reference'].astype(np.float64), ref['reference'].astype(np.float64)), 'Prediction reference')
    need(not exact_pairs or len(cond) == len(test), 'Prediction set size')
    ix = indexes(cond, test)
    output = source['y_pred'][ix].astype(np.float64)
    need(output.shape == (len(test), 2000) and np.isfinite(output).all(), 'Prediction matrix')
    return output, ix


def checkpoint_export(dataset, method, fold, spec, ref, models, trainer, ckfile, source, budget):
    ck = torch.load(ckfile, map_location='cpu', weights_only=False)
    need(np.array_equal(ck['genes'], ref['genes']) and ck['method'] == method, f'Checkpoint ID {ckfile}')
    if dataset == 'norman':
        c = ck['reference']
        targets = ck['pert']
        step = ck['selected_stage2_steps']
        timeline = js(ckfile.parent / 'lr_timeline.json')
        need(ck['strategy'] == STRATEGY and ck['selected_stage1_epochs'] == 50 and
             (ck['repeat'], ck['fold']) == (spec['repeat'],spec['fold']) and
             timeline['selected_stage2_steps'] == step and len(timeline['stage2_lrs_replayed']) == step,
             f'Norman formal checkpoint S2a {fold}')
        seeds = ck
    elif budget == 'b0':
        c = ck['reference']
        targets = ck['perturbations']
        frozen = js(ckfile.parent / 'config.json')
        audit = js(ckfile.parent / 'audit.json')
        selection = js(ckfile.parent / 'selection.json')
        step = selection['selected_stage2_steps']
        evidence = verified_task(ckfile.parent)
        history_path = ckfile.parent/'refit_history.tsv'
        need(digest(history_path) == evidence['artifacts']['refit_history.tsv'], f'Budget history hash {fold}')
        hist = read(history_path)
        need((hist.train_double_loss == 0).all() and len(hist) == 100 and
             list(hist.groupby('stage',sort=False).size()) == [50,50] and
             ck['strategy'] == STRATEGY and step == 50 and selection['fixed_by_zero_clause'] and
             spec['test'] == frozen['test'] and frozen['fit'] == [] and frozen['inner_val'] == [] and
             audit['observed_passes']['refit']['double_cells'] == 0 and audit['precision'] == 'float32' and
             audit['tf32'] is False, f'JZ SPED b0 regime {fold}')
        seeds = frozen
    else:
        c = ck['model_reference_fp32']
        targets = ck['constructs']
        seeds = ck['config']
        step = js(ckfile.parent / 'selection.json')['selected_stage2_steps']
        timeline = js(ckfile.parent / 'lr_timeline.json')
        need(ck['selected_epoch'] == 50+step and timeline['selected_stage2_steps'] == step and
             len(timeline['stage2_lrs_replayed']) == step and
             (seeds['repeat'],seeds['fold']) == (spec['repeat'],spec['fold']) and
             seeds['split_sha256'] == digest(FORMAL[dataset]/'splits'/fold/'split.json'),
             f'JZ checkpoint selection {fold}')
    need(all(seeds[k] == spec[k] for k in ('init_seed','batch_seed')) and 0 <= step <= 50 and
         list(targets) == ref['targets'].tolist() and np.array_equal(np.asarray(c,dtype=np.float32), ref['reference'].astype(np.float32)),
         f'Checkpoint configuration {ckfile}')
    need(all(t.dtype == torch.float32 for t in ck['state'].values()), f'Non-FP32 state {ckfile}')
    model = models.build_sped(len(targets), spec['init_seed'], 'cpu') if method == 'SPED' else (
        models.build_sped_i_matched(len(targets), len(ref['genes']), spec['init_seed'], 'cpu')[0])
    model.load_state_dict(ck['state'], strict=True)
    out = exported(model, method, spec['test'], ref, torch.as_tensor(c,dtype=torch.float32),
                   trainer, 'cpu', zero=budget == 'b0')
    archived, ix = align(source, spec['test'], ref)
    branch = source.get('explicit_branch', np.zeros_like(archived))[ix]
    pred_gap = float(np.max(abs(archived - out['y_pred'])))
    branch_gap = float(np.max(abs(branch - out['explicit_branch'])))
    need(max(pred_gap, branch_gap) < REPLAY_BOUND, f'Checkpoint replay {ckfile}: {pred_gap}, {branch_gap}')
    return out['single_delta'], branch.astype(np.float32), step, pred_gap, branch_gap


def official_sources(dataset):
    path = FORMAL[dataset]
    (RUN / 'cache').mkdir(exist_ok=True)
    la_plan = js(LA[dataset]/'splits/tasks.json')
    double = 0
    ref = refs(dataset)
    _, models, trainer = api(dataset)
    torch.set_num_threads(1)
    output = []
    for fold in FOLDS:
        spec = fold_info(dataset, fold)
        test = spec['test']
        double += len(test)
        matrix, single, branch, model_c = {}, {}, {}, {}
        for method in NEURAL + BASELINES:
            task = path/'tasks'/method/fold
            verified_task(task)
            src = task/'predictions.npz'
            source = npz(src, trusted_objects=dataset=='norman')
            matrix[method+'_full'], _ = align(source, test, ref)
            row = dict(dataset=dataset, fold=fold, model=method+'_full', source='formal v2',
                       predictions=str(src), prediction_sha256=digest(src), n_test=len(test))
            if method in NEURAL:
                ck = task/'checkpoint.pt'
                d, br, steps, pg, bg = checkpoint_export(dataset,method,fold,spec,ref,models,trainer,
                                                          ck,source,'full')
                single[method+'_full'], branch[method+'_full'] = d, br
                model_c[method+'_full']=ref['reference'].astype(np.float32)
                row.update(checkpoint=str(ck),checkpoint_sha256=digest(ck),stage2_steps=steps,
                           checkpoint_prediction_max_abs=pg, checkpoint_branch_max_abs=bg)
            output.append(row)
        matrix['Empirical_Additive_b0'] = matrix['Empirical_Additive_full']
        output.append(dict(output[-4],model='Empirical_Additive_b0',source='formal v2 (identical singles-only baseline)'))
        for budget in ('0','full'):
            name = 'LA_b0' if budget == '0' else 'LA_full'
            task_id = f'zero_r{spec["repeat"]}' if budget == '0' else f'full_{fold}'
            plan = next(row for row in la_plan if row['task_id'] == task_id)
            need(set(test) <= set(plan['predict_pairs']), f'LA fold membership {fold}')
            task = LA[dataset]/'tasks'/task_id
            p = task/'predictions.npz'
            need(js(task/'complete.json')['prediction_sha256'] == digest(p), f'LA prediction freeze {p}')
            source = npz(p)
            matrix[name], ix = align(source, test, ref, exact_pairs=budget=='full')
            output.append(dict(dataset=dataset,fold=fold,model=name,source='PerturBench LA / separate protocol',
                               predictions=str(p),prediction_sha256=digest(p),n_test=len(test)))
        if dataset=='jz':
            task = BUDGET/'tasks'/f'Jz_{fold}_b0'
            verified_task(task)
            src, ck = task/'predictions.npz',task/'checkpoint.pt'
            source = npz(src)
            name = 'SPED_b0'
            matrix[name], _ = align(source,test,ref)
            d, br, steps, pg, bg = checkpoint_export(dataset,'SPED',fold,spec,ref,models,trainer,ck,source,'b0')
            single[name],branch[name],model_c[name]=d,br,ref['reference'].astype(np.float32)
            cmp = BUDGET/'tasks'/f'Jz_{fold}_bfull'
            verified_task(cmp)
            jz_full, _ = align(npz(cmp/'predictions.npz'),test,ref)
            need(np.array_equal(jz_full,matrix['SPED_full']), f'JZ budget full differs from formal {fold}')
            output.append(dict(dataset=dataset,fold=fold,model=name,source='S2a budget curve / matching zero budget',
                               predictions=str(src),prediction_sha256=digest(src),n_test=len(test),checkpoint=str(ck),
                               checkpoint_sha256=digest(ck),stage2_steps=steps,checkpoint_prediction_max_abs=pg,
                               checkpoint_branch_max_abs=bg))
        dest = RUN/'cache'/'reused'
        dest.mkdir(exist_ok=True)
        writepack(dest/f'{dataset}_{fold}.npz', conditions=np.asarray(test), genes=ref['genes'],
                  targets=ref['targets'], reference=ref['reference'], **{f'p_{k}':v for k,v in matrix.items()},
                  **{f'd_{k}':v for k,v in single.items()}, **{f'i_{k}':v for k,v in branch.items()},
                  **{f'c_{k}':v for k,v in model_c.items()})
        print('EXPORT',dataset,fold,len(test),flush=True)
    need(double == (512 if dataset=='norman' else 176), 'Repeated CV test coverage')
    table(f'{dataset}_reused_prediction_sources.tsv',output)


def finalize(dataset):
    ref=refs(dataset)
    dest=RUN/'cache'/'predictions'
    dest.mkdir(exist_ok=True)
    rows=[]
    for fold in FOLDS:
        source=npz(RUN/'cache'/'reused'/f'{dataset}_{fold}.npz')
        for method in (NEURAL if dataset=='norman' else ['SPED_I']):
            name=f'{method}_b0'
            directory=RUN/'cache'/'zero'
            stem=f'{dataset}_{fold}_{name}'
            receipt=js(directory/f'{stem}.json')
            need(receipt['steps']==receipt['epochs']==50 and receipt['fit_double_cells']==0, f'Completed fit {stem}')
            fresh=npz(directory/f'{stem}.npz')
            aligned,i=align(fresh,source['conditions'],ref)
            need(np.array_equal(fresh['targets'],source['targets']), 'Decoder target order')
            source.update({f'p_{name}':aligned, f'd_{name}':fresh['single_delta'],
                           f'i_{name}':fresh['explicit_branch'][i], f'c_{name}':ref['reference'].astype(np.float32)})
            rows.append(dict(**{k:v for k,v in receipt.items() if k!='stage2_lrs'},model=name,
                             prediction_sha256=digest(directory/f'{stem}.npz'),
                             checkpoint_sha256=digest(directory/f'{stem}.pt')))
        need({k[2:] for k in source if k.startswith('p_')}==set(ANALYSIS_MODELS), f'Model coverage {dataset} {fold}')
        writepack(dest/f'{dataset}_{fold}.npz', **source)
    table(f'{dataset}_new_zero_training.tsv',rows)
    print('FROZEN',dataset,20,len(ANALYSIS_MODELS),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('dataset',choices=['norman','jz'])
    cli.add_argument('--finalize',action='store_true')
    args=cli.parse_args()
    (finalize if args.finalize else official_sources)(args.dataset)
