"""Freeze the saved predictions, score against the formal truth, and summarize paired gains."""
import argparse
import importlib.util
from collections import Counter

import numpy as np
import pandas as pd

from freeze import check_prediction
from shared import BUDGETS, JZ, LOWER, RUN, STATS, js, npz, official, paths_for, put, receipt, reference, require, sha, task_plan, tsv


TIE = 1e-6
KEY = ['dataset', 'unit', 'canonical_id']


def formal_scorers():
    n, _, _ = official('Norman')
    spec = importlib.util.spec_from_file_location('jz_frozen_metrics', JZ/'sources/metric_functions.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return dict(Norman=n.score_condition, Jz=module.scores)


def cohorts(task_rows):
    """Define display groups and the independent bootstrap unit for each group."""
    is_n = task_rows.dataset == 'Norman'
    outs = []
    for seed in range(5):
        unit = f's{seed}'
        outs.append(('Norman', 'by_configuration', unit, 'all', is_n & task_rows.unit.eq(unit), True))
    outs.extend([
        ('Norman', 'five_configuration_summary', 'five_configs', 'all', is_n, False),
        ('Norman', 'unique_pair_summary', 'five_configs', 'all', is_n, True),
    ])
    jz_masks = {'with_pilot4': ~is_n, 'new3': ~is_n & task_rows.repeat.isin([2, 3, 4])}
    jz_masks.update({f'r{r}': ~is_n & task_rows.repeat.eq(r) for r in range(1, 5)})
    for cohort, mask in jz_masks.items():
        for scope, threshold in [('primary_ge30', task_rows.n_cells.ge(30)), ('all44', True), ('low_lt30', task_rows.n_cells.lt(30))]:
            outs.append(('Jz', 'unique_pair_summary', cohort, scope, mask & threshold, True))
    return outs


def summary_stat(values, inference):
    valid = values[np.isfinite(values)]
    result = dict(mean=float(valid.mean()) if len(valid) else np.nan, n_valid=len(valid), ci_low=np.nan, ci_high=np.nan)
    if inference and len(valid) > 1:
        rng = np.random.default_rng(6101)
        means = valid[rng.integers(len(valid), size=(10000, len(valid)))].mean(axis=1)
        result['ci_low'], result['ci_high'] = np.quantile(means, [0.025, 0.975])
    return result


def paired_table(pair_scores):
    flat = pair_scores.melt(
        id_vars=['dataset', 'task_id', 'unit', 'repeat', 'fold', 'budget', 'actual_budget', 'canonical_id', 'n_cells', 'method'],
        value_vars=list(dict.fromkeys(m for ss in STATS.values() for m in ss)), var_name='metric', value_name='score')
    eligible = {dataset: set(metrics) for dataset, metrics in STATS.items()}
    flat = flat[[m in eligible[d] for d, m in zip(flat.dataset, flat.metric)]]
    set_keys = ['dataset', 'unit', 'canonical_id', 'metric']
    a = flat[flat.method.eq('Empirical_Additive')]
    s = flat[flat.method.eq('SPED')].drop(columns='method').rename(columns={'score': 'sped_score'})
    zero = s[s.budget.eq('0')]
    pairs = []
    for other, baseline in [('Empirical_Additive', a), ('SPED_0', zero)]:
        on = set_keys + (['budget'] if other == 'Empirical_Additive' else [])
        valcol = 'score' if other == 'Empirical_Additive' else 'sped_score'
        merged = s.merge(baseline[on+[valcol]].rename(columns={valcol: 'comparator_score'}), on=on, how='left', validate='many_to_one')
        merged['comparator'] = other
        orientation = np.where(merged.metric.isin(LOWER), -1, 1)
        merged['improvement'] = orientation * (merged.sped_score - merged.comparator_score)
        x = merged.improvement
        merged['result'] = np.select([x.gt(TIE), x.lt(-TIE), x.notna()], ['win', 'loss', 'tie'], default='NA')
        pairs.append(merged)
    return pd.concat(pairs, ignore_index=True)


def score_rows(tasks, output):
    refs = {dataset: reference(dataset) for dataset in BUDGETS}
    frozen_pre = {}
    missing = []
    for task in tasks:
        if not receipt(task):
            missing.extend(dict(dataset=task['dataset'], task_id=task['id'], budget=task['budget'],
                                canonical_id=p, reason='no accepted fit') for p in task['test'])
            continue
        prediction = RUN/'tasks'/task['id']/'predictions.npz'
        frozen_pre[task['id']] = sha(prediction)
    tsv(output/'missing_predictions.tsv', missing, ['dataset', 'task_id', 'budget', 'canonical_id', 'reason'])
    put(output/'scoring_prediction_freeze.json', dict(prediction_sha256=frozen_pre, missing_records=len(missing),
        all_predictions_frozen_before_outer_truth=True))
    # Only after the full prediction freeze may this process materialize outer response truth.
    truth = {dataset: npz(paths_for(dataset)['truth']) for dataset in BUDGETS}
    lookups = {dataset: {v: i for i, v in enumerate(z['conditions'])} for dataset, z in truth.items()}
    core = formal_scorers()
    effects = {}
    for dataset, ref in refs.items():
        require(np.array_equal(truth[dataset]['genes'], ref['genes']), f'{dataset} truth gene order')
        effects[dataset] = {name.removesuffix('+ctrl'): vector.astype(np.float64)
                            for name, vector in zip(ref['singles'], ref['single_means'])}
    rows = []
    undefined = []
    for task in tasks:
        dataset = task['dataset']
        if task['id'] not in frozen_pre:
            continue
        ref = refs[dataset]
        r = ref['reference'].astype(np.float64)
        count = truth[dataset]['n_cells']
        path = RUN/'tasks'/task['id']/'predictions.npz'
        require(sha(path) == frozen_pre[task['id']], f"Prediction changed after freeze {task['id']}")
        z = npz(path)
        check_prediction(dataset, z, task['test'], ref)
        for i, name in enumerate(task['test']):
            idx = lookups[dataset][name]
            t = truth[dataset]['y_true'][idx]
            require(count[idx] == task['counts'][name] and np.isfinite(t).all(), f'Truth counts/finite {name}')
            aa, bb = name.split('+')
            additive = effects[dataset][aa] + effects[dataset][bb] - r
            for method, pred in [('SPED', z['y_pred'][i]), ('Empirical_Additive', additive)]:
                scored = core[dataset](t, pred, r, ref['genes'])
                row = dict(dataset=dataset, task_id=task['id'], unit=task['scope'], repeat=task['repeat'], fold=task['fold'],
                           budget=task['budget'], actual_budget=task['actual_budget'], canonical_id=name, n_cells=int(count[idx]),
                           method=method, fit_source='closed_form_singles' if method == 'Empirical_Additive' else
                           ('reused_formal_v2_full' if task['reuse'] else 'new_fit'))
                for metric in STATS[dataset]:
                    row[metric] = scored[metric]
                    if not np.isfinite(scored[metric]):
                        undefined.append(dict(task_id=task['id'], method=method, canonical_id=name, metric=metric,
                                              reason=scored.get(f'{metric}_na_reason', 'unknown')))
                rows.append(row)
    tsv(output/'undefined_metrics.tsv', undefined, ['task_id', 'method', 'canonical_id', 'metric', 'reason'])
    return pd.DataFrame(rows), frozen_pre


def expected_rows(tasks):
    return pd.DataFrame([dict(dataset=t['dataset'], task_id=t['id'], unit=t['scope'], repeat=t['repeat'], budget=t['budget'],
                              canonical_id=p, n_cells=t['counts'][p]) for t in tasks for p in t['test']])


def summarize(pairs, differences, tasks):
    all_expected = expected_rows(tasks)
    observed = pairs[pairs.method.eq('SPED')]
    rows, counts = [], []
    for dataset, aggregation, cohort, scope, expected_mask, pair_first in cohorts(all_expected):
        selected = all_expected[expected_mask]
        for budget in BUDGETS[dataset]:
            expected = selected[selected.budget.eq(budget)]
            ids = set(expected.task_id)
            names = set(expected.canonical_id)
            projection = pairs[pairs.task_id.isin(ids) & pairs.canonical_id.isin(names)]
            ds = differences[differences.task_id.isin(ids) & differences.canonical_id.isin(names)]
            seen = observed[observed.task_id.isin(ids) & observed.canonical_id.isin(names)]
            eligible = len(expected)
            coverage = dict(dataset=dataset, aggregation=aggregation, cohort=cohort, score_set=scope, budget=budget,
                            expected_records=eligible, observed_records=len(seen), missing_records=eligible-len(seen),
                            expected_unique_pairs=len(names), observed_unique_pairs=seen.canonical_id.nunique(),
                            expected_tasks=len(ids), observed_tasks=seen.task_id.nunique())
            counts.append(coverage)
            for metric in STATS[dataset]:
                comparisons = [
                    ('absolute', method, projection[projection.method.eq(method)], metric)
                    for method in ['SPED', 'Empirical_Additive']
                ] + [
                    ('paired_improvement', baseline, ds[ds.comparator.eq(baseline) & ds.metric.eq(metric)], 'improvement')
                    for baseline in ['Empirical_Additive', 'SPED_0']
                ]
                for kind, against, data, col in comparisons:
                    raw = data[['canonical_id', 'unit', col]].dropna(subset=[col])
                    if pair_first:
                        v = raw.groupby('canonical_id', sort=True)[col].mean().to_numpy()
                        mean_rule = 'pair_equal'
                    else:
                        v = raw.groupby('unit', sort=True)[col].mean().to_numpy()
                        mean_rule = 'configuration_equal_descriptive'
                    row = dict(**coverage, metric=metric, quantity=kind, method_or_comparator=against,
                               mean_rule=mean_rule, n_valid_pair_records=len(raw), n_valid_unique_pairs=raw.canonical_id.nunique(),
                               **summary_stat(v, pair_first))
                    if kind == 'paired_improvement':
                        tally = v if pair_first else raw[col].to_numpy()
                        row.update(wins=int(np.sum(tally > TIE)), ties=int(np.sum(abs(tally) <= TIE)),
                                   losses=int(np.sum(tally < -TIE)), tally_unit='unique_pair' if pair_first else 'pair_occurrence')
                    rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(counts)


def selection_tables(tasks, observed_ids):
    details = []
    for t in tasks:
        if t['id'] not in observed_ids:
            continue
        directory = RUN/'tasks'/t['id']
        s = js(directory/'selection.json')
        step = s['selected_stage2_steps']
        details.append(dict(dataset=t['dataset'], task_id=t['id'], unit=t['scope'], repeat=t['repeat'], budget=t['budget'],
                            actual_budget=t['actual_budget'], final_fit_source='formal_reuse' if t['reuse'] else 'new_fit',
                            n_inner_train=len(t['inner_fit']), n_inner_validation=len(t['inner_val']), n_final_fit=len(t['fit']),
                            step=step, step_zero=s['selected_by_validation'] and step == 0,
                            near_cap=s['selected_by_validation'] and step >= 45,
                            at_cap=s['selected_by_validation'] and step == 50,
                            tail_improving=any(x.startswith('tail_still_improving') for x in s['cap_warning_reasons']),
                            fixed_zero=s['fixed_by_zero_clause'], single_pair_validation=s['single_pair_validation'],
                            best_inner_MAE=s['best_validation_MAE']))
    detail = pd.DataFrame(details)
    summary = []
    if detail.empty:
        return detail, pd.DataFrame(summary)
    for dataset in BUDGETS:
        q = detail[detail.dataset.eq(dataset)]
        groups = {'five_configs': q} if dataset == 'Norman' else {'with_pilot4': q, 'new3': q[q.repeat.isin([2, 3, 4])]}
        for unit, group in groups.items():
            for val in BUDGETS[dataset]:
                x = group[group.budget.eq(val)]
                if x.empty:
                    continue
                ys = x[~x.fixed_zero]
                histogram = Counter(ys.step)
                summary.append(dict(dataset=dataset, cohort=unit, budget=val, n_tasks=len(x), n_selected=len(ys),
                    n_fixed_zero=len(x)-len(ys), n_single_pair_validation=int(x.single_pair_validation.sum()),
                    selected_step0=int(x.step_zero.sum()), selected_near_cap_ge45=int(x.near_cap.sum()),
                    selected_step50=int(x.at_cap.sum()), tail_still_improving=int(x.tail_improving.sum()),
                    selected_median=ys.step.median() if len(ys) else np.nan,
                    selected_min=ys.step.min() if len(ys) else np.nan,
                    selected_max=ys.step.max() if len(ys) else np.nan,
                    step_histogram=' '.join(f'{v}:{histogram[v]}' for v in sorted(histogram))))
    return detail, pd.DataFrame(summary)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--partial', action='store_true', help='Write a separate provisional snapshot with missing coverage.')
    args = parser.parse_args()
    tasks = task_plan()
    output = RUN/'partial' if args.partial else RUN
    output.mkdir(exist_ok=True)
    pairs, frozen = score_rows(tasks, output)
    require(args.partial or len(frozen) == len(tasks), 'Final scoring needs all accepted predictions')
    require(not pairs.empty, 'No accepted predictions to score')
    diffs = paired_table(pairs)
    summary, coverage = summarize(pairs, diffs, tasks)
    selection, selection_summary = selection_tables(tasks, frozen)
    if not args.partial:
        require(not coverage.missing_records.any(), 'Coverage mismatch')
    for table in (summary, coverage):
        if 'score_set' in table:
            keep = table.dataset.eq('Norman') | (table.cohort.eq('with_pilot4') & table.score_set.eq('primary_ge30'))
            table.drop(table.index[~keep], inplace=True)
    selection_summary = selection_summary[selection_summary.dataset.eq('Norman') |
                                          selection_summary.cohort.eq('with_pilot4')]
    for name, df in [('per_pair_metrics', pairs), ('paired_differences', diffs), ('curve_summary', summary), ('coverage', coverage),
                     ('selection_details', selection), ('selection_summary', selection_summary)]:
        df.to_csv(output/f'{name}.tsv', sep='\t', index=False, na_rep='NA')
    print(f'SCORED {len(frozen)}/{len(tasks)} tasks, {len(pairs)} method/pair rows, {len(diffs)} paired metric comparisons', flush=True)


if __name__ == '__main__':
    main()
