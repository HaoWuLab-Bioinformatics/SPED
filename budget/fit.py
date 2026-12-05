"""S2a training and per-task artifact validation, with response access limited to each pass."""
import argparse
import fcntl
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from freeze import check_prediction
from shared import (
    RUN, admitted_counts, array_sha, check_members, js, npz, official,
    paths_for, put, read_tsv, receipt, reference, require, sha, spec_hash, task_plan, tsv,
)


def zero_tensors(common, singles, pert, means, cell_x, cell_labels, device):
    """Specialize formal build_training_tensors for the empty double family."""
    n_cells = np.array([np.count_nonzero(cell_labels == condition) for condition in singles])
    require(np.all(n_cells > 0) and set(cell_labels) == set(singles), 'Invalid singles-only cells')
    raw = np.sqrt(n_cells.astype(np.float64))
    weights = raw / raw.sum()
    require(abs(weights.sum() - 1) < 1e-12, 'Bad single-family sqrt weights')
    tensors = dict(
        n_cells=len(cell_x), n_single_cells=len(cell_x), n_double_cells=0, n_singles=len(singles), n_doubles=0,
        cell_x=torch.as_tensor(cell_x, dtype=torch.float32, device=device),
        cond_means=torch.as_tensor(means, dtype=torch.float32, device=device),
        cond_is_single=torch.ones(len(singles), dtype=torch.bool, device=device),
        cond_weights=torch.as_tensor(weights, dtype=torch.float32, device=device),
        double_pair_ids=torch.empty((0, 2), dtype=torch.long, device=device),
    )
    for prefix, names in [('cell', cell_labels.tolist()), ('cond', singles)]:
        a, b, kind = common.parse_condition_ids(names, pert)
        tensors.update({
            f'{prefix}_g1': torch.as_tensor(a, dtype=torch.long, device=device),
            f'{prefix}_g2': torch.as_tensor(np.minimum(b, len(pert) - 1), dtype=torch.long, device=device),
            f'{prefix}_tid': torch.as_tensor(kind, dtype=torch.long, device=device),
            f'{prefix}_branch_idx': torch.zeros(len(names), dtype=torch.long, device=device),
        })
    return tensors


def tensors_for(common, trainer, doubles, ref, sx, sl, dx, dl, device):
    if not doubles:
        require(dx is None and dl is None, 'Zero path was given any double responses')
        return zero_tensors(common, ref['singles'], ref['perturbations'], ref['single_means'], sx, sl, device)
    return trainer.build_training_tensors(
        doubles, ref['singles'], ref['perturbations'], ref['single_means'], sx, sl, dx, dl, device)


class Responses:
    """Index labels, then materialize only response rows explicitly admitted by the task and pass."""

    def __init__(self, task, ref):
        self.task = task
        self.paths = paths_for(task['dataset'])
        self.ref = ref
        self.raw_singles = np.load(self.paths['single_labels'], allow_pickle=False)
        self.jz = task['dataset'] == 'Jz'
        self.single_rows = np.flatnonzero(np.isin(self.raw_singles, task['singles']))
        if self.jz:
            self.raw_doubles = self.raw_singles
        elif task['fit']:
            self.raw_doubles = np.load(self.paths['double_labels'], allow_pickle=False)
        self.sl = self.raw_singles[self.single_rows]
        require(len(self.sl) == sum(task['counts'][p] for p in task['singles']) and set(self.sl) == set(task['singles']),
                'Single response boundary')
        if self.jz:
            self.sx = self.read_rows(self.paths['single_x'], self.single_rows)
        else:
            require(len(self.sl) == len(self.raw_singles), 'Norman single file has inadmissible rows')
            self.sx = np.load(self.paths['single_x'], mmap_mode='r')

    @staticmethod
    def read_rows(path, rows):
        return np.asarray(np.load(path, mmap_mode='r', allow_pickle=False)[rows])

    def selection(self, conditions, legal):
        require(set(conditions) <= set(legal) and not set(conditions) & set(self.task['test']), 'Response isolation')
        if not conditions:
            return np.empty(0, dtype=np.int64), None, None
        indices = np.flatnonzero(np.isin(self.raw_doubles, conditions))
        labels = self.raw_doubles[indices]
        require(set(labels) == set(conditions) and all(np.count_nonzero(labels == p) == self.task['counts'][p]
                for p in conditions), 'Double response count or ID mismatch')
        return indices, self.read_rows(self.paths['double_x'], indices), labels

    def training(self, common, trainer, phase, device):
        chosen = self.task['inner_fit'] if phase == 'inner' else self.task['fit']
        rows, dx, dl = self.selection(chosen, chosen)
        data = tensors_for(common, trainer, chosen, self.ref, self.sx, self.sl, dx, dl, device)
        expected = sum(self.task['counts'][p] for p in chosen)
        require(data['n_doubles'] == len(chosen) and data['n_double_cells'] == expected and
                data['n_single_cells'] == len(self.sl) and data['n_cells'] == len(self.sl) + expected, 'Fit tensor counts')
        sd = data['cond_is_single']
        weights = data['cond_weights']
        require(abs(float(weights[sd].sum()) - 1.0) < 1e-6 and
                abs(float(weights[~sd].sum()) - bool(chosen)) < 1e-6, 'Fit tensor family weights')
        return data, dict(single_cells=len(self.sl), double_cells=expected, total_cells=data['n_cells'],
                          single_row_sha256=array_sha(self.single_rows), double_row_sha256=array_sha(rows),
                          double_conditions=len(chosen), single_conditions=len(self.ref['singles']))

    def validation(self):
        vals = self.task['inner_val']
        rows, x, labels = self.selection(vals, vals)
        require(len(vals) != 0 and not set(vals) & set(self.task['inner_fit']), 'Illegal inner validation')
        means = np.stack([x[labels == p].mean(axis=0, dtype=np.float64) for p in vals])
        return means, dict(double_cells=len(rows), double_row_sha256=array_sha(rows), double_conditions=len(vals))


def save_history(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    tsv(path, [{k: ('NA' if isinstance(v, float) and math.isnan(v) else v) for k, v in row.items()}
               for row in rows], fields)


def history_audit(fit, expected_cells, stage2_lrs):
    m = (expected_cells + 255) // 256
    require(len(fit['history']) == 50 + len(stage2_lrs), 'History length')
    require(fit['stage1_lrs'] == [1e-3] * 50 and fit['stage2_lrs'] == stage2_lrs, 'LR timeline')
    require(fit['cum_optimizer_steps'] == m * 50 + len(stage2_lrs), 'Optimizer update count')
    require(all(row['batches_in_epoch'] == m for row in fit['history'][:50]), 'Per-epoch fit cell count')
    require(all(np.isfinite(row['train_loss']) for row in fit['history']), 'Nonfinite history')


def replay(task, ref, model_api, prediction, checkpoint):
    common, models, trainer = model_api
    ck = torch.load(checkpoint, map_location='cpu', weights_only=False)
    require(ck['task_spec_sha256'] == spec_hash(task) and ck['method'] == 'SPED' and
            ck['strategy'] == 'S2a_TwoStage_SqrtW_MSE' and ck['genes'] == ref['genes'].tolist() and
            ck['perturbations'] == ref['perturbations'] and np.array_equal(ck['reference'], ref['reference']), 'Checkpoint metadata')
    model = models.build_sped(len(ref['perturbations']), task['init_seed'], 'cpu')
    model.load_state_dict(ck['state'], strict=True)
    reread, branch = trainer.predict_pairs(model, 'SPED', task['test'], ref['perturbations'],
                                           torch.tensor(ref['reference'], dtype=torch.float32), 'cpu')
    error = float(np.max(abs(reread - prediction['y_pred'])))
    require(not np.any(branch), 'Unexpected explicit contribution')
    require(error < 1e-4 if task['dataset'] == 'Norman' else
            np.allclose(reread, prediction['y_pred'], atol=1e-4, rtol=1e-5), f'Checkpoint replay error {error}')
    return error


def finish(directory, task, local, upstream=None):
    put(directory/'complete.json',
        dict(passed=True, task_id=task['id'], task_spec_sha256=spec_hash(task), completed_unix=time.time(),
             artifacts={name: sha(directory/name) for name in local}, upstream_artifacts=upstream or {}))
    require(receipt(task) is not None, 'Invalid completion marker')


def reuse_full(task, directory, ref):
    archived = task['reuse']
    src = RUN.parent / archived['directory']
    upstream = {str(src/'predictions.npz'): sha(src/'predictions.npz'),
                str(src/'selection.json'): sha(src/'selection.json'),
                str(src/'lr_timeline.json'): sha(src/'lr_timeline.json'),
                str(src/'inner/history.tsv'): sha(src/'inner/history.tsv')}
    marker = js(src/'complete.json')
    require(marker['passed'] and all(marker['artifacts'].get(p) == h or
            marker['artifacts'].get(str(Path(p).relative_to(RUN.parent))) == h
            for p, h in upstream.items()), 'Full reuse task receipt mismatch')
    prediction = npz(src/'predictions.npz', ['conditions', 'genes', 'reference', 'y_pred'])
    check_prediction('Jz', prediction, task['test'], ref)
    np.savez_compressed(directory/'predictions.npz', **prediction)
    values = [float(row['val_MAE']) for row in read_tsv(src/'inner/history.tsv')[49:]]
    selection = js(src/'selection.json')
    chosen = selection['selected_stage2_steps']
    put(directory/'selection.json', dict(selected_stage2_steps=chosen, selected_by_validation=True, val_mae=values,
        best_validation_MAE=values[chosen], cap_warning_reasons=selection['cap_warning_reasons'],
        single_pair_validation=False, fixed_by_zero_clause=False))
    put(directory/'lr_timeline.json', js(src/'lr_timeline.json'))
    put(directory/'audit.json', dict(source='reused_formal_v2_full', device='formal_v2_archive', final_fit=0, inner_fit=0,
        archived_checkpoint_replay_max_abs=archived['replay_max_abs'], original_prediction=str(src/'predictions.npz'),
        original_checkpoint=str(src/'checkpoint.pt'), original_receipt=str(src/'complete.json'),
        original_task_audit=js(src/'audit.json')))
    finish(directory, task, ['config.json', 'predictions.npz', 'selection.json', 'lr_timeline.json', 'audit.json'], upstream)


def fit_task(task, directory, ref, model_api, device):
    api, models, trainer = model_api
    inputs = Responses(task, ref)
    ref_t = torch.as_tensor(ref['reference'], dtype=torch.float32, device=device)
    seeds = (task['init_seed'], task['batch_seed'])
    t0 = time.monotonic()
    final_lrs = None
    selected = 50
    selected_mae = None
    trajectory = []
    reasons = []
    local = ['config.json', 'selection.json', 'lr_timeline.json', 'refit_history.tsv',
             'checkpoint.pt', 'predictions.npz', 'audit.json']
    passes = {}
    if task['actual_budget']:
        inner, passes['inner'] = inputs.training(api, trainer, 'inner', device)
        val_y, passes['inner_validation'] = inputs.validation()
        result = trainer.fit_s2a_pass('SPED', *seeds, inner, ref_t, ref['genes'], ref['perturbations'],
                                      50, 50, None, task['inner_val'], val_y, device)
        history_audit(result, passes['inner']['total_cells'], result['stage2_lrs'])
        trajectory = result['stage2_val_maes']
        require(len(trajectory) == 51 and np.isfinite(trajectory).all(), 'Selection trajectory invalid')
        selected = int(np.argmin(trajectory))
        selected_mae = trajectory[selected]
        _, reasons = api.compute_cap_warning(trajectory[1:], selected, 50, 50, near_cap_margin=5)
        final_lrs = result['stage2_lrs'][:selected]
        inner_lrs = result['stage2_lrs']
        passes['inner'].update({k: result[k] for k in ('initial_common_sha256', 'minibatch_order_sha256', 'cum_optimizer_steps')})
        save_history(directory/'inner_history.tsv', result['history'])
        local.append('inner_history.tsv')
        del result, inner, val_y
        print('INNER_DONE', task['id'], 'step', selected, 'seconds', round(time.monotonic()-t0, 2), flush=True)
    final_tensors, passes['refit'] = inputs.training(api, trainer, 'refit', device)
    result = trainer.fit_s2a_pass('SPED', *seeds, final_tensors, ref_t, ref['genes'], ref['perturbations'],
                                  50, selected, final_lrs, None, None, device)
    if final_lrs is None:
        final_lrs = result['stage2_lrs']
        inner_lrs = []
        require(all(row['train_double_loss'] == 0.0 for row in result['history']), 'Zero task contributed double loss')
    else:
        require(passes['inner']['initial_common_sha256'] == result['initial_common_sha256'], 'Initialization changed at refit')
    history_audit(result, passes['refit']['total_cells'], final_lrs)
    passes['refit'].update({k: result[k] for k in ('initial_common_sha256', 'minibatch_order_sha256', 'cum_optimizer_steps')})
    save_history(directory/'refit_history.tsv', result['history'])
    put(directory/'selection.json', dict(selected_stage2_steps=selected, selected_by_validation=bool(trajectory),
        val_mae=trajectory, cap_warning_reasons=reasons, best_validation_MAE=selected_mae,
        single_pair_validation=len(task['inner_val']) == 1, fixed_by_zero_clause=not trajectory))
    put(directory/'lr_timeline.json', dict(stage1_lrs=result['stage1_lrs'], stage2_lrs_full=inner_lrs,
        stage2_lrs_replayed=final_lrs, selected_stage1_epochs=50, selected_stage2_steps=selected))
    state = {key: val.detach().cpu() for key, val in result['model'].state_dict().items()}
    require(models.common_param_sha(result['model'], 'SPED') != result['initial_common_sha256'], 'Parameters did not update')
    torch.save(dict(state=state, method='SPED', strategy='S2a_TwoStage_SqrtW_MSE', dataset=task['dataset'],
                    task_spec_sha256=spec_hash(task), selected_stage2_steps=selected, init_seed=seeds[0], batch_seed=seeds[1],
                    genes=ref['genes'].tolist(), perturbations=ref['perturbations'], reference=ref['reference']),
               directory/'checkpoint.pt')
    pred, branch = trainer.predict_pairs(result['model'], 'SPED', task['test'], ref['perturbations'], ref_t, device)
    require(not np.any(branch), 'Unexpected explicit branch')
    np.savez_compressed(directory/'predictions.npz', conditions=np.asarray(task['test']), genes=ref['genes'],
                        reference=ref['reference'], y_pred=pred)
    predicted = npz(directory/'predictions.npz')
    require(set(predicted) == {'conditions', 'genes', 'reference', 'y_pred'}, 'Unexpected prediction contents')
    check_prediction(task['dataset'], predicted, task['test'], ref)
    norm = replay(task, ref, model_api, predicted, directory/'checkpoint.pt')
    details = torch.cuda.get_device_name(device) if device.startswith('cuda') else 'CPU'
    put(directory/'audit.json', dict(source='new_fit', device=device, device_name=details,
        physical_cuda_device=os.environ.get('CUDA_VISIBLE_DEVICES'), threads=torch.get_num_threads(),
        elapsed_seconds=time.monotonic()-t0, checkpoint_replay_max_abs=norm, final_fit=1, inner_fit=int(bool(trajectory)),
        observed_passes=passes, zero_double_response_file_read=False if not trajectory else None,
        outer_truth_opened=False, stage1_batch_size=256, precision='float32', tf32=False,
        fallback_reason=task.get('full_refit_reason')))
    finish(directory, task, local)


def run(task, device, threads):
    directory = RUN/'tasks'/task['id']
    directory.mkdir(parents=True, exist_ok=True)
    with (directory/'task.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if receipt(task):
            print('VERIFIED_SKIP', task['id'], flush=True)
            return
        print('START', task['id'], 'pid', os.getpid(), 'device', device, flush=True)
        ref = reference(task['dataset'])
        check_members(task, admitted_counts(task['dataset']))
        require(array_sha(ref['reference']) == task['reference_sha256'] and
                array_sha(ref['genes']) == task['genes_sha256'], 'Frozen reference or gene order changed')
        put(directory/'config.json', task)
        if task['reuse']:
            reuse_full(task, directory, ref)
        else:
            torch.set_num_threads(threads)
            torch.set_num_interop_threads(1)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            fit_task(task, directory, ref, official(task['dataset']), device)
        print('COMPLETE', task['id'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('task_id')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args()
    spec = {task['id']: task for task in task_plan()}[args.task_id]
    run(spec, args.device, args.threads)
