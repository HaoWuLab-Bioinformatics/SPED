"""Immutable input addresses and artifact I/O for the unified run."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

RUN = Path(__file__).resolve().parent
ROOT = RUN.parent
STORE = ROOT
FORMAL = {d: ROOT / p for d, p in [('norman', 'main/norman'),
                                   ('jz', 'main/jz')]}
DATA = {'norman': ROOT / 'inputs/norman/data', 'jz': FORMAL['jz'] / 'data'}
BUDGET = STORE / 'budget'
R3 = ROOT / 'diagnostics/splits'
LA = {'norman': ROOT / 'main/la/norman',
      'jz': STORE / 'main/la/jz'}
RAW = {
    'norman': Path(os.environ.get('SPED_NORMAN_H5AD', ROOT/'inputs/raw/norman.h5ad')),
    'jz': Path(os.environ.get('SPED_JZ_H5AD', ROOT/'inputs/raw/jz.h5ad')),
}
FOLDS = [f'r{r}_f{f}' for r in range(1, 5) for f in range(1, 6)]
NEURAL = ['SPED', 'SPED_I']
BASELINES = ['Empirical_Additive', 'OLS', 'Ridge', 'Global_Mean']
ANALYSIS_MODELS = [f'{m}_{b}' for m in NEURAL for b in ('b0', 'full')] + [
    'Empirical_Additive_b0', 'Empirical_Additive_full', 'OLS_full', 'Ridge_full',
    'Global_Mean_full', 'LA_b0', 'LA_full']
STRATEGY = 'S2a_TwoStage_SqrtW_MSE'


def need(ok, label):
    if not ok:
        raise ValueError(label)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b''):
            h.update(chunk)
    return h.hexdigest()


def npz(path, trusted_objects=False):
    with np.load(path, allow_pickle=trusted_objects) as data:
        return {k: data[k] for k in data.files}


def read(path):
    return pd.read_csv(path, sep='\t', float_precision='round_trip')


def js(path):
    return json.loads(Path(path).read_text())


def write_json(path, data):
    p = Path(path)
    tmp = p.with_name(f'.{p.name}.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    tmp.replace(p)


def writepack(path, **data):
    p = Path(path)
    tmp = p.with_name(f'.{p.stem}.{os.getpid()}.npz')
    np.savez_compressed(tmp, **data)
    tmp.replace(p)


def table(name, data):
    pd.DataFrame(data).to_csv(RUN / name, sep='\t', index=False, na_rep='NA')


def fold_info(dataset, fold):
    repeat, number = map(int, (fold[1], fold[4]))
    if dataset == 'norman':
        rows = read(FORMAL[dataset] / 'splits/split_manifest.tsv')
        rows = rows[rows.fold_id == fold]
        row = rows.iloc[0]
        return dict(test=rows[rows.assignment == 'outer_test'].condition.tolist(),
                    train=rows[rows.assignment != 'outer_test'].condition.tolist(),
                    init_seed=int(row.init_seed), batch_seed=int(row.batch_seed), repeat=repeat, fold=number)
    spec = js(FORMAL[dataset] / 'splits' / fold / 'split.json')
    return dict(test=spec['outer_test'], train=spec['outer_train'], repeat=repeat, fold=number,
                init_seed=3100+5*(repeat-1)+number, batch_seed=4100+5*(repeat-1)+number)


def refs(dataset):
    if dataset == 'norman':
        data = npz(DATA[dataset] / 'references.npz')
        data['targets'] = data['pert']
        data['single_names'] = data['single_conditions']
    else:
        data = npz(DATA[dataset] / 'reference.npz')
        data['targets'] = data['constructs']
        data['single_names'] = data['constructs']
    return data


def indexes(source, desired):
    found = {str(x): i for i, x in enumerate(source)}
    need(len(found) == len(source) and set(desired) <= set(found), 'Identifier alignment')
    return np.array([found[x] for x in desired], dtype=int)


def verified_task(path):
    marker = js(path / 'complete.json')
    need(marker['passed'], f'Upstream incomplete {path}')
    hashes = marker.get('artifact_sha256', marker.get('artifacts', {}))
    for name in ['predictions.npz', 'checkpoint.pt']:
        candidate = path / name
        if candidate.is_file():
            known = hashes.get(name, hashes.get(str(candidate)))
            if known is None:
                known = hashes.get(str(candidate.relative_to(ROOT)))
            need(known and digest(candidate) == known, f'Upstream digest {candidate}')
    return marker
