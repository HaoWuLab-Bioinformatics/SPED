"""Paths, immutable inputs, and common artifact handling."""
import csv
import hashlib
import importlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

RUN = Path(__file__).resolve().parent
ROOT = RUN.parent
NORMAN = ROOT / 'main/norman'
JZ = ROOT / 'main/jz'
DATA = {'Norman': ROOT / 'inputs/norman/data', 'Jz': JZ / 'data'}
BUDGETS = {'Norman': ['0', '5', '10', '20', '40', '60', '80', '103'],
           'Jz': ['0', '2', '5', '10', '15', '20', '30', 'full']}
STATS = {
    'Norman': ['MAE', 'RMSE', 'Pearson_delta', 'WMSE', 'Top20_Pearson_delta', 'Top20_recall'],
    'Jz': ['MAE', 'RMSE', 'reference_centered_Pearson', 'WMSE_proxyref', 'top20_Pearson', 'top20_recall'],
}
LOWER = {'MAE', 'RMSE', 'WMSE', 'WMSE_proxyref'}
SEEDS = ['init_seed', 'batch_seed', 'inner_seed']


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with open(path, 'rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else stream_sha(handle)


def stream_sha(handle):
    result = hashlib.sha256()
    for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
        result.update(block)
    return result.hexdigest()


def array_sha(values):
    arr = np.ascontiguousarray(values)
    return hashlib.sha256(arr.dtype.str.encode() + str(arr.shape).encode() + arr.tobytes()).hexdigest()


def js(path):
    return json.loads(Path(path).read_text())


def put(path, value):
    path = Path(path)
    temp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + '\n')
    temp.replace(path)


def tsv(path, rows, fields=None):
    path = Path(path)
    temp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    if fields is None:
        fields = list(dict.fromkeys(k for row in rows for k in row))
    with temp.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fields, delimiter='\t', lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def read_tsv(path):
    with Path(path).open(newline='') as handle:
        return list(csv.DictReader(handle, delimiter='\t'))


def npz(path, keys=None):
    with np.load(path, allow_pickle=False) as pack:
        return {k: pack[k] for k in (keys if keys is not None else pack.files)}


def official(dataset):
    """Load the unchanged formal modules while isolating their generic import names."""
    names = ['common', 'models', 'architectures', 's2a', 'worker_sped', 'worker']
    previous = {name: sys.modules.pop(name) for name in names if name in sys.modules}
    sys_path = sys.path[:]
    sys.path.insert(0, str(NORMAN if dataset == 'Norman' else JZ))
    try:
        common = importlib.import_module('common')
        models = importlib.import_module('models')
        trainer = importlib.import_module('worker_sped' if dataset == 'Norman' else 's2a')
        return common, models, trainer
    finally:
        sys.path[:] = sys_path
        for name in names:
            sys.modules.pop(name, None)
        sys.modules.update(previous)
        cache = RUN / 'runtime_cache'
        cache.mkdir(exist_ok=True)
        os.environ['TMPDIR'] = str(cache)


def canonical(name):
    fields = name.split('+')
    require(len(fields) == 2 and len(set(fields)) == 2 and all(fields), name)
    return '+'.join(sorted(fields, key=lambda x: (x == 'ctrl', x)))


def inner_split(dataset, names, seed):
    names = sorted(names)
    if not names:
        return [], []
    size = (len(names) + 4) // 5
    if dataset == 'Norman':
        chosen = [names[i] for i in np.random.RandomState(seed).permutation(len(names))[:size]]
    else:
        chosen = np.random.default_rng(seed).choice(names, size=size, replace=False).tolist()
    return sorted(set(names) - set(chosen)), sorted(chosen)


def paths_for(dataset):
    data = DATA[dataset]
    if dataset == 'Norman':
        return dict(reference=data/'references.npz', single_x=data/'single_expression.npy',
                    single_labels=data/'single_labels.npy', double_x=data/'double_expression.npy',
                    double_labels=data/'double_labels.npy', truth=data/'evaluation_truth.npz')
    return dict(reference=data/'reference.npz', single_x=data/'expression.npy',
                single_labels=data/'cell_labels.npy', double_x=data/'expression.npy',
                double_labels=data/'cell_labels.npy', truth=data/'evaluation_truth.npz')


def reference(dataset):
    item = npz(paths_for(dataset)['reference'])
    if dataset == 'Norman':
        item['singles'] = item['single_conditions'].tolist()
        item['perturbations'] = item['pert'].tolist()
    else:
        item['singles'] = item['constructs'].tolist()
        item['perturbations'] = item['singles']
    return item


def labels(dataset):
    p = paths_for(dataset)
    raw = np.load(p['single_labels'], allow_pickle=False)
    if dataset == 'Norman':
        return raw, np.load(p['double_labels'], allow_pickle=False)
    return raw[np.char.find(raw, '+') < 0], raw[np.char.find(raw, '+') >= 0]


def check_members(task, counts):
    train, test = (task[key] for key in ('fit', 'test'))
    inner, val = (task[key] for key in ('inner_fit', 'inner_val'))
    require(len(train) == task['actual_budget'] and len(train) == len(set(train)), task['id'])
    require(len(test) == len(set(test)) and not set(test) & set(train), task['id'])
    require(not set(inner) & set(val) and sorted(inner + val) == sorted(train), task['id'])
    require((inner, val) == inner_split(task['dataset'], train, task['inner_seed']), task['id'])
    require({n: int(counts[n]) for n in task['counts']} == task['counts'] and
            all(counts[n] > 0 for n in task['singles'] + train + test), task['id'])


def receipt(task, recheck=True):
    directory = RUN / 'tasks' / task['id']
    marker = directory / 'complete.json'
    if not marker.is_file():
        return None
    record = js(marker)
    require(record['passed'] and record['task_id'] == task['id'], f'Invalid receipt {marker}')
    require(record['task_spec_sha256'] == spec_hash(task), f'Changed task spec {marker}')
    if recheck:
        for name, expected in record['artifacts'].items():
            require(sha(directory / name) == expected, f'Artifact corruption {directory / name}')
        for name, expected in record.get('upstream_artifacts', {}).items():
            require(sha(ROOT / name) == expected, f'Upstream artifact corruption {name}')
    return record


def spec_hash(spec):
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()


def task_plan():
    for path, digest in js(RUN / 'splits/plan_lock.json').items():
        require(sha(RUN / path) == digest, f'Changed frozen plan {path}')
    return js(RUN / 'splits/tasks.json')


def admitted_counts(dataset):
    sl, dl = labels(dataset)
    return Counter(sl) + Counter(dl)
