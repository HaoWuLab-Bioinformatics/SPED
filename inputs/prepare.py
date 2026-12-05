"""Prepare the frozen scoring and training inputs from public study matrices."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NORMAN = ROOT / "inputs/norman"
JZ = ROOT / "main/jz"


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return pd.read_csv(path, sep="\t", float_precision="round_trip")


def norman(raw, verify_hvg):
    import anndata as ad
    from scipy import sparse

    def dense(x):
        return np.asarray(x.toarray() if sparse.issparse(x) else x, dtype=np.float32)

    dest = NORMAN / "data"
    dest.mkdir(parents=True, exist_ok=True)
    order = read(NORMAN / "gene_order.tsv")
    genes, symbols = order.ensembl.to_numpy(str), order.symbol.to_numpy(str)
    pair_manifest = read(ROOT / "main/norman/splits/split_manifest.tsv")
    pairs = np.asarray(sorted(pair_manifest.condition.unique()))
    mapping = read(NORMAN / "condition_mapping.tsv").set_index("raw_label").condition
    a = ad.read_h5ad(raw, backed="r")
    try:
        labels = a.obs.condition.astype(str).map(mapping).to_numpy(str)
        singles = read(NORMAN / "singles.tsv").condition.to_numpy(str)
        pert = np.asarray([x.split("+")[0] for x in singles])
        cols = a.var_names.get_indexer(genes)
        assert (cols >= 0).all() and a.n_vars == 5045
        assert np.array_equal(a.var.gene_name.astype(str).to_numpy()[cols], symbols)
        mask = np.isin(labels, [*singles, "ctrl"])
        if verify_hvg:
            import scanpy as sc
            subset = a[mask, :].to_memory()
            subset.uns.clear()
            sc.pp.highly_variable_genes(subset, n_top_genes=2000, flavor="seurat_v3", layer="counts")
            assert np.array_equal(subset.var_names[subset.var.highly_variable], genes)
        indices = np.flatnonzero(mask)
        values = dense(a.X[indices, :][:, cols])
        control = labels[indices] == "ctrl"
        sx, sl = values[~control], np.asarray(labels[indices][~control].tolist())
        ctrl = values[control]
        ctrl_ids = a.obs_names.to_numpy()[indices][control].astype(str)
        double_ix = np.flatnonzero(np.isin(labels, pairs))
        dx, dl = dense(a.X[double_ix, :][:, cols]), labels[double_ix].astype(str)
    finally:
        a.file.close()
    assert (len(sx), len(ctrl), len(dx), len(singles), len(pairs)) == (47578, 7353, 34426, 102, 128)
    means = np.stack([sx[sl == c].mean(0, dtype=np.float64) for c in singles]).astype(np.float32)
    truth = np.stack([dx[dl == p].mean(0, dtype=np.float64) for p in pairs]).astype(np.float32)
    for key, x in [("single_expression", sx), ("single_labels", sl),
                   ("double_expression", dx), ("double_labels", dl)]:
        np.save(dest / (key + ".npy"), x)
    np.savez_compressed(dest / "controls.npz", X=ctrl, cells=ctrl_ids)
    np.savez_compressed(dest / "references.npz", genes=genes, symbols=symbols,
                        reference=ctrl.mean(0, dtype=np.float64).astype(np.float32),
                        center=means.astype(np.float64).mean(0), single_conditions=singles,
                        single_means=means, pert=pert, conditions=pairs, control_cell_count=len(ctrl))
    np.savez_compressed(dest / "evaluation_truth.npz", conditions=pairs, genes=genes,
                        y_true=truth, n_cells=np.array([sum(dl == p) for p in pairs]))
    print("Norman input preparation complete", flush=True)


def decode(f, key):
    d = f["obs/" + key]
    if "obs/__categories/" + key in f:
        return f["obs/__categories/" + key].asstr()[:][d[:]]
    return d.asstr()[:]


def verify_jz_gene_order(matrix, labels, genes, mapping, pert, expected):
    """Repeat the original singles-only variance ranking in 128-row blocks."""
    single_codes = {label: i for i, perturbation in enumerate(pert)
                    for label in mapping.loc[mapping.canonical_id == perturbation, "raw_label"]}
    codes = np.array([single_codes.get(label, -1) for label in labels], dtype=np.int16)
    sums = np.zeros((len(pert), len(genes)), dtype=np.float64)
    n_cells = np.zeros(len(pert), dtype=np.int64)
    for start in range(0, len(labels), 128):
        rows = np.arange(start, min(start + 128, len(labels)))
        rows = rows[codes[rows] >= 0]
        if len(rows):
            block = matrix[rows, :]
            np.add.at(sums, codes[rows], block)
            n_cells += np.bincount(codes[rows], minlength=len(pert))
    assert n_cells.sum() == 55925
    means = sums / n_cells[:, None]
    scores = np.mean((means - means.mean(0))**2, axis=0)
    rank = np.lexsort((np.arange(len(genes)), genes, -scores))
    assert np.array_equal(rank[:len(expected)], expected)


def jz(raw, verify_hvg):
    import h5py

    dest = JZ / "data"
    dest.mkdir(parents=True, exist_ok=True)
    info = read(JZ / "genes.tsv")
    genes, cols = info.gene.to_numpy(str), info.raw_column.to_numpy(int)
    mapping = read(JZ / "condition_mapping.tsv")
    canon = dict(zip(mapping.raw_label, mapping.canonical_id))
    pert = read(JZ / "perturbation_vocabulary.tsv").sort_values("index").construct.to_numpy(str)
    with h5py.File(raw, "r") as f:
        rawgenes = f["raw/var/_index"].asstr()[:]
        assert len(set(rawgenes)) == len(rawgenes) and np.array_equal(rawgenes[cols], genes)
        ids, labels, batches = f["obs/_index"].asstr()[:], decode(f, "TF"), decode(f, "batch").astype(str)
        if verify_hvg:
            verify_jz_gene_order(f["raw/X"], labels, rawgenes, mapping, pert, cols)
        allowed = np.isin(labels, list(canon))
        rows = np.flatnonzero(allowed)
        condition = np.asarray([canon[x] for x in labels[allowed]], dtype=str)
        assert len(set(ids)) == len(ids) and len(rows) == 165478
        np.save(dest / "cell_labels.npy", condition)
        np.save(dest / "source_rows.npy", rows)
        x = np.lib.format.open_memmap(dest / "expression.npy", mode="w+", dtype="float32",
                                     shape=(len(rows), len(genes)))
        offset = 0
        for start in range(0, len(ids), 512):
            end = min(len(ids), start + 512)
            mask = allowed[start:end]
            if mask.any():
                block = f["raw/X"][start:end, :][:, cols][mask]
                assert np.isfinite(block).all() and block.min() >= 0
                x[offset:offset+len(block)] = block
                offset += len(block)
        x.flush()
        assert offset == len(rows)
    catalog = pd.DataFrame(dict(source_row=rows, cell_id=ids[rows], raw_label=labels[rows],
                                batch=batches[rows], canonical_id=condition,
                                category=np.where(np.char.find(condition, "+") >= 0, "double", "single")))
    catalog.to_csv(dest / "cell_manifest.tsv", sep="\t", index=False, na_rep="NA")
    counts = catalog.canonical_id.value_counts()
    means = {n: x[condition == n].mean(0, dtype=np.float64) for n in sorted(set(condition))}
    single = np.asfortranarray(np.stack([means[n] for n in pert]))
    reference = single.mean(0)
    pairs = read(JZ / "fold_manifest.tsv").query("repeat == 1").sort_values("pair_index").canonical_id.to_numpy(str)
    np.savez_compressed(dest / "reference.npz", genes=genes, reference=reference, constructs=pert,
                        single_means=single, single_n_cells=counts.loc[pert].to_numpy(int))
    np.savez_compressed(dest / "evaluation_truth.npz", conditions=pairs, genes=genes,
                        y_true=np.asfortranarray(np.stack([means[p] for p in pairs])), n_cells=counts.loc[pairs].to_numpy(int))
    for sp_path in sorted((JZ / "splits").glob("r?_f?/split.json")):
        stages(sp_path, genes, pert, reference, means, counts, condition, catalog, x)
    (dest / "raw_input_manifest.json").write_text(json.dumps({
        "expression_sha256": sha(dest / "expression.npy"), "matrix": "raw/X",
        "scale": "existing log1p(TP10K)", "shape": [167947, 37302],
    }, indent=2) + "\n")
    print("Joung–Zhang input preparation complete", flush=True)


def stages(sp_path, genes, pert, reference, means, counts, condition, catalog, x):
    split = json.loads(sp_path.read_text())
    fold = JZ / "folds" / sp_path.parent.name
    fold.mkdir(parents=True, exist_ok=True)
    proxy = read(sp_path.parent / "GEARS_proxy.tsv")
    by_id = pd.Series(catalog.index, index=catalog.cell_id)
    proxy_ix = by_id.loc[proxy.cell_id].to_numpy(int)
    assert np.array_equal(condition[proxy_ix], proxy.canonical_identity)
    for stage, names in [("inner", split["inner_train"]), ("refit", split["outer_train"])]:
        names = list(pert) + names
        indices = np.flatnonzero(np.isin(condition, names))
        n_cells = counts.loc[names].to_numpy(int)
        weights = np.zeros(len(names))
        for mask in [np.arange(len(names)) < len(pert), np.arange(len(names)) >= len(pert)]:
            weights[mask] = np.sqrt(n_cells[mask]) / np.sqrt(n_cells[mask]).sum()
        val = split["inner_val"] if stage == "inner" else []
        np.savez_compressed(fold / f"{stage}_inputs.npz", conditions=np.asarray(names),
                            cell_indices=indices, means=np.stack([means[n] for n in names]),
                            n_cells=n_cells, sqrt_weights=weights, reference=reference, genes=genes,
                            constructs=pert, val_conditions=np.asarray(val, dtype=str),
                            val_truth=np.stack([means[n] for n in val]) if val else np.zeros((0, len(genes))))
        target = read(sp_path.parent / f"GEARS_{stage}_cells.tsv")
        target_ix = by_id.loc[target.cell_id].to_numpy(int)
        selection = catalog.iloc[target_ix]
        assert np.array_equal(selection.canonical_id, target.canonical_id)
        assert set(selection.canonical_id) == set(names)
        np.savez_compressed(fold / f"{stage}_gears_pool.npz", genes=genes, X=x[target_ix],
                            conditions=selection.canonical_id.to_numpy(str),
                            cell_ids=selection.cell_id.to_numpy(str),
                            raw_labels=selection.raw_label.to_numpy(str),
                            category=selection.category.to_numpy(str),
                            CPA_selection_role=np.repeat("train", len(target_ix)),
                            proxy_X=x[proxy_ix], proxy_cell_ids=proxy.cell_id.to_numpy(str),
                            proxy_true_labels=proxy.original_TF_GFP_label.to_numpy(str),
                            proxy_source_constructs=proxy.canonical_identity.to_numpy(str),
                            batches=selection.batch.to_numpy(dtype="<U21"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["norman", "jz"])
    parser.add_argument("source", type=Path)
    parser.add_argument("--verify-hvg", action="store_true")
    args = parser.parse_args()
    if args.dataset == "norman":
        norman(args.source, args.verify_hvg)
    else:
        jz(args.source, args.verify_hvg)
