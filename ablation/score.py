"""Post-fit scoring and pair-cluster statistics. Reads truth only after prediction freeze."""
import argparse
import time

import numpy as np
import pandas as pd

import inputs as I

METHODS = tuple(I.ARMS) + I.REFERENCES
KEY = ["repeat", "fold", "fold_id", "pair", "seen", "primary"]
TIE = 1e-6


def metric_names(dataset):
    context = "reference" if dataset == "joungzhang" else "control"
    return ("MAE", "RMSE", f"{context}_centered_Pearson", f"{context}_centered_WMSE",
            f"Top20_{context}_centered_Pearson", "Top20_recall")


def corr(x, y, threshold=0.):
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan
    x, y = x-x.mean(), y-y.mean()
    scale = np.linalg.norm(x)*np.linalg.norm(y)
    return float(np.clip(x.dot(y)/scale,-1,1)) if scale > threshold else np.nan


def score_vector(y, p, r, genes):
    y, p, r = (np.asarray(v,dtype="float64") for v in (y,p,r))
    dif = p-y
    actual, predicted = y-r, p-r
    weights = abs(actual)
    top = np.lexsort((genes, -weights))[:20]
    predicted_top = np.lexsort((genes, -abs(predicted)))[:20]
    minimum = 0.
    return (abs(dif).mean(), np.sqrt(np.mean(dif**2)), corr(actual,predicted,minimum),
            (weights @ (dif**2))/weights.sum() if weights.sum()>0 else np.nan,
            corr(actual[top],predicted[top],minimum), len(set(top).intersection(predicted_top))/20.)


def rows_from_truth(dataset, out, folds, ledger):
    names = metric_names(dataset)
    base = I.NORMAN_DATA if dataset == "norman" else I.JZ
    t = I.npz(base/"data/evaluation_truth.npz")
    index = {k:i for i,k in enumerate(t["conditions"])}
    for fk, split in folds.items():
        cts = pairs = np.asarray(split["outer_test"])
        ix = [index[p] for p in pairs]
        truth, counts = t["y_true"][ix], t["n_cells"][ix]
        ref = I.model_reference(dataset,fk)[2]
        covered = set(g for p in split["outer_train"] for g in I.tokens(p))
        for method in METHODS:
            rel = f"folds/{fk}/{method}/predictions.npz"
            if rel not in ledger:
                continue
            z = I.npz(out/rel)
            I.need(np.array_equal(cts,z["constructs"]) and np.array_equal(pairs,z["pairs"]), f"{fk} prediction/test identifiers differ")
            I.need(np.array_equal(t["genes"],z["genes"]) and np.array_equal(ref,z["reference"]), "Prediction axes/reference differ")
            for j,(c,p) in enumerate(zip(cts,pairs)):
                seen = sum(g in covered for g in I.tokens(p))
                vals = score_vector(truth[j],z["y_pred"][j],ref,t["genes"])
                yield dict(fold_id=fk,repeat=split["repeat"],fold=split["fold"],method=method,construct=c,pair=p,
                           seen=f"seen{seen}",primary=(dataset!="joungzhang" or counts[j]>=30), n_cells=int(counts[j]),
                           **dict(zip(names,vals)))


def make_contrasts(metrics, dataset):
    rows = metrics.set_index(KEY+["method"])[list(metric_names(dataset))].unstack("method")
    all_arms = list(I.ARMS)
    components = [("SPED_gain",all_arms[0],all_arms[1]),("DirectEffect_gain",all_arms[2],all_arms[3]),
                  ("SPED_vs_DirectEffect_lambda1",all_arms[0],all_arms[2]),
                  ("SPED_vs_DirectEffect_lambda0",all_arms[1],all_arms[3]),
                  ("SPED_lambda1_vs_Empirical_Additive",all_arms[0],I.REFERENCES[0]),
                  ("SPED_lambda0_vs_Empirical_Additive",all_arms[1],I.REFERENCES[0]),
                  ("DirectEffect_lambda1_vs_WOLS",all_arms[2],I.REFERENCES[1]),
                  ("DirectEffect_lambda0_vs_WOLS",all_arms[3],I.REFERENCES[2])]
    all_values = []
    for index, metric in enumerate(metric_names(dataset)):
        x = rows[metric].reindex(columns=METHODS)
        direction = -1 if index in (0,1,3) else 1
        vals = {name:direction * (x[left] - x[right]) for name,left,right in components}
        vals["H_SPED_minus_DirectEffect_gain"] = vals["SPED_gain"]-vals["DirectEffect_gain"]
        all_values.extend(g.rename("value").reset_index().assign(contrast=name,metric=metric) for name,g in vals.items())
    return pd.concat(all_values, ignore_index=True)


def scopes(dataset):
    return ("primary_ge30","all44","low_lt30") if dataset == "joungzhang" else ("overall",)


def restrict(rows, scope):
    if scope == "primary_ge30":
        return rows.loc[rows.primary]
    if scope == "low_lt30":
        return rows.loc[~rows.primary]
    return rows


def bootstrap_universe(unique_pairs):
    rng = np.random.default_rng(6101)
    n = len(unique_pairs)
    freq = np.zeros((10000,n),dtype=np.int16)
    row = np.arange(10000)[:,None]
    draws = rng.integers(0,n,(len(freq),n))
    np.add.at(freq,(row,draws),1)
    return freq


def aggregate(metrics, contrasts, dataset):
    absolute, comparison, contributions, repeats = [], [], [], []
    names = metric_names(dataset)
    for scope in scopes(dataset):
        all_metrics, all_diffs = (restrict(df,scope) for df in (metrics,contrasts))
        unique = sorted(all_metrics.pair.unique())
        freq = bootstrap_universe(unique)
        for seen in ("overall","seen0","seen1","seen2"):
            ix = lambda df: df if seen=="overall" else df.loc[df.seen.eq(seen)]
            values, diffs = ix(all_metrics), ix(all_diffs)
            for method in METHODS:
                frame = values.loc[values.method.eq(method)]
                by = frame.groupby("pair")[list(names)].mean()
                absolute.append(dict(scope=scope,seen=seen,method=method,n_unique_pairs=frame.pair.nunique(),n_records=len(frame),
                                     **{m:by[m].mean() for m in names},
                                     **{m+"_n_valid_pairs":int(by[m].notna().sum()) for m in names},
                                     **{m+"_n_valid_records":int(frame[m].notna().sum()) for m in names}))
            labels = all_diffs[["contrast","metric"]].drop_duplicates()
            groups = diffs.groupby(["contrast","metric"],sort=False)
            for name, metric in labels.itertuples(index=False,name=None):
                q = groups.get_group((name,metric)) if (name,metric) in groups.groups else diffs.iloc[0:0]
                pair_level = q.groupby("pair").value.agg(["mean","count","size"])
                valid = pair_level["mean"].dropna()
                n = len(valid)
                lower = upper = np.nan
                draws = 0
                if n >= 10:
                    cols = pd.Index(unique).get_indexer(valid.index)
                    w = freq[:,cols]
                    counts = w.sum(1)
                    accept = counts > 0
                    series = (w[accept].astype(np.float64) @ valid.to_numpy())/counts[accept]
                    draws = len(series)
                    lower, upper = np.quantile(series,[.025,.975]).tolist()
                comparison.append(dict(scope=scope,seen=seen,contrast=name,metric=metric,n_unique_pairs=len(pair_level),
                                       n_records=len(q),n_valid_pairs=n,n_valid_records=int(pair_level["count"].sum()),
                                       mean=valid.mean(),median=valid.median(),ci_low=lower,ci_high=upper,
                                       wins=int((valid>TIE).sum()),ties=int((abs(valid)<=TIE).sum()),losses=int((valid<-TIE).sum()),
                                       bootstrap_valid_draws=draws, interpretation="descriptive" if n<10 else "reported_CI"))
                for pair,r in pair_level.iterrows():
                    contributions.append(dict(scope=scope,seen=seen,contrast=name,metric=metric,pair=pair,
                                              n_repeat_records=int(r["size"]),n_valid_repeats=int(r["count"]),mean_difference=r["mean"]))
                for repeat in range(1,5):
                    rr = q.loc[q.repeat.eq(repeat)]
                    delta = rr.value.mean()
                    direction = "NA" if np.isnan(delta) else "positive" if delta>TIE else "negative" if delta<-TIE else "tie"
                    repeats.append(dict(scope=scope,seen=seen,contrast=name,metric=metric,repeat=repeat,
                                        n_unique_pairs=rr.pair.nunique(),n_records=len(rr),n_valid_records=int(rr.value.notna().sum()),
                                        mean=delta,direction=direction))
    return tuple(pd.DataFrame(x) for x in (absolute,comparison,contributions,repeats))


def freeze_predictions(dataset, allow_partial):
    out = I.output(dataset)
    folds = I.js(out/"splits/fold_inputs.json")
    hashes, missing = {}, []
    for fk in folds:
        for method in METHODS:
            prefix = f"folds/{fk}/{method}"
            pred = out/prefix/"predictions.npz"
            if method in I.ARMS:
                marker = out/prefix/"complete.json"
                if not marker.exists():
                    missing.append(f"{fk}/{method}")
                    continue
                complete = I.js(marker)
                I.need(complete["protocol_sha256"] == I.sha(out/"protocol.json"), f"Protocol hash drift {prefix}")
                for path,h in complete["sha256"].items():
                    fullname = out/prefix/path
                    I.need(I.sha(fullname) == h, f"Hash drift {fullname}")
                    hashes[f"{prefix}/{path}"] = h
            elif pred.exists():
                hashes[f"{prefix}/predictions.npz"] = I.sha(pred)
                solution = out/prefix/"solution.npz"
                if solution.exists():
                    hashes[f"{prefix}/solution.npz"] = I.sha(solution)
            else:
                missing.append(f"{fk}/{method}")
    I.need(allow_partial or not missing, f"Predictions pending: {missing}")
    I.dump(out/"score_input_freeze.json",dict(time_unix=time.time(),files=hashes,missing=missing,
                                              truth_not_yet_read=True))
    return folds, hashes


def freeze_truth(dataset, folds):
    """Check source hashes only after the prediction/checkpoint ledger exists."""
    directory = I.NORMAN_DATA if dataset == "norman" else I.JZ
    truth = directory/"data/evaluation_truth.npz"
    I.dump(I.output(dataset)/"score_truth_manifest.json",
           dict(time_unix=time.time(),sha256={str(truth):I.sha(truth)}))



def score(dataset, allow_partial=False):
    out = I.output(dataset)
    folds, hashes = freeze_predictions(dataset,allow_partial)
    freeze_truth(dataset,folds)
    construct = pd.DataFrame(rows_from_truth(dataset,out,folds,hashes))
    I.need(not construct.empty, "No frozen predictions to score")
    metrics = list(metric_names(dataset))
    group = construct.groupby(KEY+["method"],sort=True)
    pairs = group[metrics].mean().join(group["n_cells"].sum()).join(group.size().rename("n_constructs")).reset_index()
    I.need(not pairs.duplicated(["repeat","pair","method"]).any(), "Duplicate OOF pair per repeat")
    pairs["seen_count"] = pairs.seen.str[-1].astype(int)
    for metric in metrics:
        pairs[metric+"_n_constructs_valid"] = group[metric].count().to_numpy()
    if not allow_partial:
        I.need(pairs.groupby(["method","repeat"]).size().eq(I.N_PAIRS[dataset]).all(), "Wrong OOF record count")
        I.need(len(pairs)==I.N_PAIRS[dataset]*4*len(METHODS), "Missing method or repeats")
        if dataset == "joungzhang":
            I.need(pairs.loc[pairs.primary].groupby("method").size().eq(148).all(), "JZ primary coverage differs")
    I.tsv(out/"construct_level_metrics.tsv", construct)
    I.tsv(out/"per_pair_metrics.tsv", pairs)
    diffs = make_contrasts(pairs,dataset)
    gains = diffs[diffs.contrast.isin(["SPED_gain","DirectEffect_gain"])].copy()
    gains = gains.pivot(index=KEY+["contrast"],columns="metric",values="value").reset_index().rename_axis(None,axis=1)
    gain_diff = diffs[diffs.contrast.eq("H_SPED_minus_DirectEffect_gain")].copy()
    gain_diff = gain_diff.pivot(index=KEY,columns="metric",values="value").reset_index().rename_axis(None,axis=1)
    gain_names = {m:"G_"+("Pearson" if j==2 else m) for j,m in enumerate(metrics)}
    difference_names = {m:"H_"+("Pearson" if j==2 else m) for j,m in enumerate(metrics)}
    I.tsv(out/"supervision_gains.tsv",gains.rename(columns=gain_names))
    I.tsv(out/"gain_differences.tsv",gain_diff.rename(columns=difference_names))
    I.tsv(out/"paired_differences_per_record.tsv",diffs)
    result = aggregate(pairs,diffs,dataset)
    for file, table in zip(("seen_summary","paired_comparisons","pair_repeat_contributions","repeat_directions"),result):
        I.tsv(out/f"{file}.tsv",table)
    print(dataset,"SCORED",len(pairs),"pair×repeat×method rows",flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset",choices=I.SOURCE)
    parser.add_argument("--allow-partial",action="store_true")
    args = parser.parse_args()
    score(args.dataset,args.allow_partial)
