"""Read normalized H5AD expression on the frozen gene axis and construct shared halves."""
import argparse
import hashlib

import h5py
import numpy as np
from scipy.sparse import csr_matrix

from settings import DATA, FORMAL, R3, RAW, RUN, digest, indexes, js, need, npz, read, refs, table, write_json, writepack

HALF_SEED = 730032
N_HALVES = 50


def seed(base, family, identity):
    payload = f'{base}|{family}|{identity}'.encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:16], 'big')


def categories(handle, key):
    ds = handle[f'obs/{key}']
    codes = ds[:]
    need(np.all(codes >= 0), f'Missing categories in {key}')
    return handle[ds.attrs['categories']].asstr()[:][codes]


def norm_labels(names):
    values = []
    for name in names:
        targets = sorted(x for x in name.split('+') if x != 'ctrl')
        values.append('+'.join(targets + ['ctrl']) if len(targets) == 1 else '+'.join(targets) or 'ctrl')
    return np.asarray(values)


def norman_cells(handle, ref, truth):
    labels = norm_labels(categories(handle, 'condition'))
    all_genes = handle['var/gene_id'].asstr()[:]
    cols = indexes(all_genes, ref['genes'])
    keep = np.flatnonzero(np.isin(labels, np.concatenate([truth['conditions'], ref['single_names'], ['ctrl']])))
    x = handle['X']
    int_ptr = x['indptr'][:]
    block_size = 4096
    values = np.empty((len(keep), 2000), dtype=np.float32)
    for start in range(0, len(labels), block_size):
        end = min(start+block_size, len(labels))
        lo, hi = np.searchsorted(keep, [start, end])
        if hi > lo:
            a, b = int_ptr[[start, end]]
            mat = csr_matrix((x['data'][a:b], x['indices'][a:b], int_ptr[start:end+1]-a),
                             shape=(end-start, len(all_genes)))
            values[lo:hi] = mat[keep[lo:hi]-start][:, cols].toarray()
    local_labels = labels[keep]
    for family in ('single', 'double'):
        expected = np.load(DATA['norman'] / f'{family}_labels.npy', allow_pickle=False)
        actual = np.isin(local_labels, ref['single_names'] if family == 'single' else truth['conditions'])
        need(np.array_equal(local_labels[actual], expected), f'Norman frozen {family} label order')
        cache = np.load(DATA['norman'] / f'{family}_expression.npy', mmap_mode='r', allow_pickle=False)
        need(np.array_equal(values[actual], cache), f'Norman H5AD/frozen {family} cell vectors')
    ctrl = values[local_labels == 'ctrl']
    need(len(ctrl) == int(ref['control_cell_count']) == 7353, 'Norman measured control count')
    control_exact = ctrl.mean(axis=0, dtype=np.float64)
    need(np.array_equal(control_exact.astype(np.float32), ref['reference']), 'Measured control mismatch')
    singles = np.stack([values[local_labels == n].mean(axis=0, dtype=np.float64) for n in ref['single_names']])
    single_counts = np.array([np.count_nonzero(local_labels == n) for n in ref['single_names']])
    need(np.array_equal(singles.astype(np.float32), ref['single_means']), 'Norman single means')
    return local_labels, values, keep, singles, single_counts, control_exact, cols, block_size


def jz_cells(handle, ref, truth):
    source = DATA['jz']
    meta = read(FORMAL['jz'] / 'genes.tsv')
    cols = indexes(handle['raw/var/_index'].asstr()[:], ref['genes'])
    need(np.array_equal(cols, meta.raw_column) and np.array_equal(ref['genes'], meta.gene), 'JZ raw gene IDs')
    raw = handle['raw/X']
    need(raw.shape == (167947, 37302) and raw.dtype == np.float32, 'JZ raw/X structure')
    formal_labels = np.load(source / 'cell_labels.npy', allow_pickle=False)
    source_rows = np.load(source / 'source_rows.npy', allow_pickle=False)
    catalog = read(source / 'cell_manifest.tsv')
    need(np.array_equal(catalog.source_row, source_rows) and np.array_equal(catalog.canonical_id, formal_labels)
         and len(source_rows) == 165478 and np.all(np.diff(source_rows) > 0), 'JZ frozen row alignment')
    raw_labels = categories(handle, 'TF')
    need(np.array_equal(raw_labels[source_rows], catalog.raw_label) and
         np.array_equal(handle['obs/_index'].asstr()[:][source_rows], catalog.cell_id), 'JZ raw cell identifiers')
    pairs = truth['conditions'][truth['n_cells'] >= 30]
    admitted = np.flatnonzero(np.isin(formal_labels, pairs))
    rows = source_rows[admitted]
    reference_cells = np.load(source / 'expression.npy', mmap_mode='r', allow_pickle=False)
    ordering = np.argsort(cols)
    sorted_cols, undo = cols[ordering], np.argsort(ordering)
    block_size = 512
    values = np.empty((len(rows), 2000), dtype=np.float32)
    for start in range(0, len(raw), block_size):
        end = min(start+block_size, len(raw))
        lo, hi = np.searchsorted(rows, [start, end])
        if hi > lo:
            block = raw[start:end, sorted_cols]
            need(block.shape == (end-start, 2000), 'H5 read includes non-frozen columns')
            values[lo:hi] = block[rows[lo:hi]-start][:, undo]
            need(np.array_equal(values[lo:hi], reference_cells[admitted[lo:hi]]), 'JZ raw/X cell values changed')
    single_counts = ref['single_n_cells']
    return formal_labels[admitted], values, rows, ref['single_means'], single_counts, ref['reference'], cols, block_size


def masks(dataset, ref, truth):
    m0 = np.ones(2000, dtype=bool)
    m1 = np.broadcast_to(m0, (len(truth['conditions']), 2000)).copy()
    m2 = m0.copy()
    if dataset == 'norman':
        targets = dict(zip(ref['targets'], ref['targets']))
        symbols = ref['symbols']
    else:
        vocabulary = read(FORMAL[dataset] / 'perturbation_vocabulary.tsv')
        targets = dict(zip(vocabulary.construct, vocabulary.gene))
        need(set(targets) == set(ref['targets']) and len(set(targets.values())) == 10, '10 physical TF symbols')
        symbols = ref['genes']
    lookup = {t: np.flatnonzero(symbols == sym) for t, sym in targets.items()}
    for cols in lookup.values():
        m2[cols] = False
    for i, pair in enumerate(truth['conditions']):
        for t in pair.split('+'):
            m1[i, lookup[t]] = False
    table(f'{dataset}_r3_target_gene_overlap.tsv',
          [dict(perturbation=t, gene_symbol=sym, output_overlap=len(lookup[t]),
                literal_identifier_overlap=int(t in ref['genes']),
                output_gene_ids=';'.join(ref['genes'][lookup[t]])) for t, sym in targets.items()])
    if dataset == 'norman':
        prior = npz(R3 / 'references/canonical_references.npz')
        need(m2.sum() == 1951 and np.array_equal(m2, prior['mask_g2']), 'Norman G2')
        order = indexes(prior['conditions'], truth['conditions'])
        need(np.array_equal(m1, prior['mask_g1'][order]), 'Norman G1')
    else:
        frozen = read(DATA[dataset] / 'target_graph_mapping.tsv').set_index('construct')
        need(not set(targets) & set(ref['genes']), 'Literal ORF IDs unexpectedly in the output gene axis')
        need(all(bool(lookup[t].size) == bool(frozen.loc[t, 'present_scoring_gene']) for t in targets),
             'JZ output overlap differs from formal target mapping')
        need(set(ref['genes'][~m2]) == {'PAX5', 'NR5A2'}, 'JZ mapped output genes')
    return m0, m1, m2


def split_indices(dataset, truth):
    pairs = truth['conditions']
    selected = np.ones(len(pairs), dtype=bool) if dataset == 'norman' else truth['n_cells'] >= 30
    if dataset == 'norman':
        path = R3 / 'duplicates/split_indices.npz'
        manifest = js(R3 / 'duplicates/split_manifest.json')
        need(digest(path) == manifest['split_indices_sha256'], 'Frozen Norman split digest')
        for name in ('double_expression', 'double_labels'):
            need(digest(DATA[dataset] / f'{name}.npy') == manifest[f'{name}_sha256'], f'Frozen {name} digest')
        order = indexes(npz(R3 / 'references/canonical_references.npz')['conditions'], pairs)
        frozen = npz(path)
    all_indices = {}
    for i, pair in enumerate(pairs):
        if not selected[i]:
            continue
        n = int(truth['n_cells'][i])
        if dataset == 'norman':
            a, b = (frozen[f'c{order[i]:03d}_h{half}'] for half in (1, 2))
        else:
            perms = np.stack([np.random.default_rng(seed(HALF_SEED, 'split_half', f'condition={pair}|split_id={s}'))
                              .permutation(n) for s in range(N_HALVES)]).astype(np.int32)
            a, b = perms[:, :n//2], perms[:, n//2:]
        need(a.shape == (50, n//2) and b.shape == (50, n-n//2), f'Split sizes {pair}')
        need(np.array_equal(np.sort(np.concatenate([a, b], axis=1), axis=1),
                            np.broadcast_to(np.arange(n), (50, n))), f'Split partition {pair}')
        all_indices[f'c{i:03d}_h1'] = a
        all_indices[f'c{i:03d}_h2'] = b
    return selected, all_indices


def run(dataset):
    (RUN / "cache").mkdir(exist_ok=True)
    ref = refs(dataset)
    truth = npz(DATA[dataset] / 'evaluation_truth.npz')
    need(np.array_equal(ref['genes'], truth['genes']), 'Truth genes')
    with h5py.File(RAW[dataset], 'r') as handle:
        materialize = norman_cells if dataset == 'norman' else jz_cells
        labels, values, rows, singles, scounts, exact_ref, cols, block_size = materialize(handle, ref, truth)
    selected, indices = split_indices(dataset, truth)
    y = truth['y_true'].astype(np.float64)
    halves = np.empty((int(selected.sum()), 50, 2, 2000), dtype=np.float64)
    half_order, identity_err = {}, 0.0
    for k, i in enumerate(np.flatnonzero(selected)):
        p = truth['conditions'][i]
        cell_mask = labels == p
        x = values[cell_mask].astype(np.float64)
        half_order[f'c{i:03d}_raw_rows'] = rows[cell_mask]
        n = len(x)
        a, b = (indices[f'c{i:03d}_h{h}'] for h in (1, 2))
        need(n == truth['n_cells'][i], f'Cell count {p}')
        sums = np.zeros((50, n), dtype=np.float64)
        np.put_along_axis(sums, a, 1., axis=1)
        h1 = (sums @ x)/a.shape[1]
        h2 = ((1.-sums) @ x)/b.shape[1]
        merged = (h1*a.shape[1]+h2*b.shape[1])/n
        avg = x.mean(axis=0)
        identity_err = max(identity_err, float(np.max(abs(merged-avg))))
        need(identity_err < 1e-12, f'Weighted half truth closure {p}')
        if dataset == 'norman':
            need(np.array_equal(avg.astype(np.float32), truth['y_true'][i]), f'Frozen Norman truth {p}')
        else:
            need(np.max(abs(avg-truth['y_true'][i])) < 1e-12, f'Frozen JZ truth {p}')
        y[i] = avg
        halves[k] = np.stack([h1, h2], axis=1)
    center_single = singles.mean(axis=0)
    control = ref['reference'].astype(np.float64)
    if dataset == 'jz':
        need(np.max(abs(center_single-control)) < 1e-12, 'JZ m_ref definition')
        center_single = control.copy()
    m0, m1, m2 = masks(dataset, ref, truth)
    writepack(RUN / 'cache' / f'{dataset}_references.npz', genes=ref['genes'], targets=ref['targets'],
              single_names=ref['single_names'], single_means=singles, single_counts=scounts, conditions=truth['conditions'],
              reference=control, empirical_reference_exact=exact_ref, train_single_equal=center_single,
              train_single_cellweighted=np.average(singles, axis=0, weights=scounts), y_full=y,
              y_formal=truth['y_true'].astype(np.float64), n_cells=truth['n_cells'], selected=selected,
              mask_g0=m0, mask_g1=m1, mask_g2=m2, raw_columns=cols)
    writepack(RUN / 'cache' / f'{dataset}_split_indices.npz', conditions=truth['conditions'], **indices, **half_order)
    writepack(RUN / 'cache' / f'{dataset}_half_means.npz', conditions=truth['conditions'][selected], means=halves)
    stat = RAW[dataset].stat()
    write_json(RUN / f'{dataset}_split_half_manifest.json',
               dict(raw=str(RAW[dataset]), raw_bytes=stat.st_size, raw_mtime_ns=stat.st_mtime_ns, columns=2000,
                    matrix='X (CSR)' if dataset == 'norman' else 'raw/X (dense, frozen columns only)',
                    block_rows=block_size, primary_conditions=int(selected.sum()), splits=50, directions=2,
                    base_seed=HALF_SEED, frozen_indices=str(R3/'duplicates/split_indices.npz') if dataset=='norman' else None,
                    exact_pair_readback=True, weighted_half_mean_max_abs=identity_err,
                    y_recomputed_vs_formal_max_abs=float(np.max(abs(y-truth['y_true']))),
                    reference_exact_vs_frozen_max_abs=float(np.max(abs(exact_ref-control)))))
    print('HALF PASS', dataset, int(selected.sum()), identity_err, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('dataset', choices=['norman', 'jz'])
    run(parser.parse_args().dataset)
