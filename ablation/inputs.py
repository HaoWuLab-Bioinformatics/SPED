"""Read-only adapters and pre-training freeze for the matched S2a ablation."""
import ast
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
NORMAN = BASE / "main/norman"
NORMAN_DATA = BASE / "inputs/norman"
JZ = BASE / "main/jz"
SOURCE = {"norman": NORMAN, "joungzhang": JZ}
NAMES = {"norman": "Norman2019", "joungzhang": "Joung–Zhang"}
N_PAIRS = {"norman": 128, "joungzhang": 44}
N_SINGLES = {"norman": 102, "joungzhang": 10}
ARCH = {"norman": BASE / "src/norman/sped_definition.py", "joungzhang": JZ / "architectures.py"}
ARMS = {"SPED_single_double": 1, "SPED_double_only": 0, "DirectEffect_single_double": 1, "DirectEffect_double_only": 0}
REFERENCES = ("Empirical_Additive", "WOLS_single_double", "WOLS_double_only")
FOLDS = [f"r{r}_f{f}" for r in range(1, 5) for f in range(1, 6)]
ASSEMBLY = Path(__file__).resolve().parent


def output(dataset):
    return BASE / "ablation" / dataset


def need(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with Path(path).open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else _hash_stream(fh)


def _hash_stream(fh):
    h = hashlib.sha256()
    for chunk in iter(lambda: fh.read(8 * 1024**2), b""):
        h.update(chunk)
    return h.hexdigest()


def ahash(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def js(path):
    return json.loads(Path(path).read_text())


def npz(path):
    with np.load(path, allow_pickle=False) as record:
        return {k: record[k] for k in record.files}


def read(path, **kwargs):
    return pd.read_csv(path, sep="\t", float_precision="round_trip", **kwargs)


def atomic(path, write):
    path = Path(path)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("wb") as handle:
        write(handle)
    tmp.replace(path)


def dump(path, data):
    atomic(path, lambda h: h.write((json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()))


def tsv(path, rows):
    if not isinstance(rows, pd.DataFrame):
        rows = pd.DataFrame(rows)
    atomic(path, lambda h: h.write(rows.to_csv(sep="\t", index=False, na_rep="NA").encode()))


def save(path, **data):
    atomic(path, lambda h: np.savez_compressed(h, **data))


def tokens(label):
    return [g for g in label.split("+") if g != "ctrl"]


def design(labels, targets):
    lookup = {target: i for i, target in enumerate(targets)}
    rows = np.zeros((len(labels), len(targets)), np.float64)
    for i, label in enumerate(labels):
        for target in tokens(label):
            rows[i, lookup[target]] += 1
    return rows


def sped_architecture(dataset):
    import torch.nn as nn

    path = ARCH[dataset]
    tree = ast.parse(path.read_text(), filename=str(path))
    node, = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "SPED"]
    scope = {"nn": nn}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), scope)
    return scope["SPED"]




def train_files(dataset, fk):
    if dataset == "norman":
        cache = NORMAN_DATA / "data"
        return [cache / f"{x}" for x in ("references.npz", "single_expression.npy", "single_labels.npy", "double_expression.npy", "double_labels.npy")]
    if dataset == "joungzhang":
        cache = JZ / "data"
        return [cache / x for x in ("reference.npz", "expression.npy", "cell_labels.npy", "source_rows.npy")] + [JZ / "folds" / fk / "refit_inputs.npz"]
    raise ValueError(dataset)


def model_reference(dataset, fk):
    if dataset == "norman":
        z = npz(train_files(dataset, fk)[0])
        return z["genes"], z["pert"], z["reference"]
    if dataset == "joungzhang":
        z = npz(train_files(dataset, fk)[0])
        return z["genes"], z["constructs"], z["reference"]
    raise ValueError(dataset)


def fit_input(dataset, fk, split, with_cells):
    """Load only rows admitted to the final fit, keeping historical source order."""
    genes, targets, ref = model_reference(dataset, fk)
    sources = train_files(dataset, fk)
    fit_pairs = set(split["outer_train"])
    if dataset == "norman":
        z = npz(sources[0])
        sl, dl = np.load(sources[2]), np.load(sources[4])
        ix = np.flatnonzero(np.isin(dl, list(fit_pairs)))
        labels = np.r_[sl, dl[ix]]
        ids = np.r_[np.arange(len(sl)), len(sl) + ix]
        cells = np.concatenate([np.load(sources[1], mmap_mode="r"), np.load(sources[3], mmap_mode="r")[ix]]) if with_cells else None
        constructs = labels
        fixed = dict(zip(z["single_conditions"], z["single_means"]))
        order = list(z["single_conditions"]) + sorted(fit_pairs)
    elif dataset == "joungzhang":
        z = npz(sources[0])
        pack = npz(sources[4])
        all_labels = np.load(sources[2])
        ix = pack["cell_indices"]
        want = np.flatnonzero((np.char.find(all_labels, "+") < 0) | np.isin(all_labels, list(fit_pairs)))
        need(np.array_equal(np.sort(ix), want), f"{fk} JZ fit cell mismatch")
        is_double = np.char.find(all_labels[ix], "+") >= 0
        ix = np.r_[ix[~is_double], ix[is_double]]
        ids = np.load(sources[3])[ix]
        labels = all_labels[ix]
        cells = np.load(sources[1], mmap_mode="r")[ix] if with_cells else None
        constructs = labels
        fixed = dict(zip(pack["conditions"], pack["means"]))
        need(np.array_equal(z["single_means"].mean(0), ref), "JZ reference not equal-condition mean")
        need(np.array_equal(pack["genes"], genes) and np.array_equal(pack["reference"], ref), "JZ axis mismatch")
        order = list(z["constructs"]) + list(split["outer_train"])
        need(list(pack["conditions"]) == order, "JZ condition mean order mismatch")
    else:
        raise ValueError(dataset)
    need(len(genes) == len(set(genes)) == 2000 and len(set(ids)) == len(ids), "Bad gene or cell IDs")
    need({p for p in labels if len(tokens(p)) == 2} == fit_pairs, f"{fk} effective fitted pairs differ")
    need(not set(labels) & set(split["outer_test"]), f"{fk} outer test leaked into fit")
    construct_names, inverse, counts = np.unique(constructs, return_inverse=True, return_counts=True)
    positions = {c: np.flatnonzero(inverse == k) for k, c in enumerate(construct_names)}
    need(set(order) == set(positions), "Condition order differs")
    cond_labels = np.array([np.unique(labels[positions[c]]).item() for c in order])
    weights = np.array([len(positions[c]) for c in order], dtype=np.float64)
    counts = weights.astype(int)
    single = np.array([len(tokens(c)) == 1 for c in cond_labels])
    effective_count = counts.copy()
    share = np.ones(len(order), dtype=int)
    for name in fit_pairs:
        mask = cond_labels == name
        effective_count[mask] = counts[mask].sum()
        share[mask] = mask.sum()
    weights = np.sqrt(effective_count) / share
    weights[single] /= weights[single].sum()
    weights[~single] /= weights[~single].sum()
    need(int(single.sum()) == N_SINGLES[dataset], "Unexpected single construct count")
    means = None
    if with_cells:
        means = np.stack([fixed[c] if c in fixed else cells[positions[c]].mean(0, dtype=np.float64) for c in order])
        if dataset == "joungzhang":
            need(np.allclose(means, np.stack([cells[positions[c]].mean(0, dtype=np.float64) for c in order]), atol=2e-7, rtol=0), "JZ cell means differ from verified cache")
            need(np.allclose(weights, pack["sqrt_weights"], atol=1e-12, rtol=0), "JZ weights differ from verified cache")
    ci = {c: i for i, c in enumerate(order)}
    return dict(genes=genes, targets=targets, ref=ref, cells=cells, labels=labels, constructs=constructs, ids=ids,
                cond_names=np.asarray(order), cond_labels=cond_labels, cell_condition=np.asarray([ci[c] for c in constructs]),
                n_cells=counts, effective_count=effective_count, share=share, single=single, weights=weights, means=means)










def prediction_meta(dataset, fk, split):
    pairs = np.asarray(split["outer_test"])
    return dict(pairs=pairs, constructs=pairs)


def historical_init(dataset, fk):
    return js(output(dataset)/"splits/initialization.json")[fk]
