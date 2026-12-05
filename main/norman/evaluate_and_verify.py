"""Rescore frozen full-budget predictions and write the original numerical summaries."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import common as C


def score_task_dir(
    m: str, r: int, f: int, fk: str, tdir: Path, sp: dict,
    genes: np.ndarray, ref: np.ndarray, truth_map: dict[str, np.ndarray],
) -> list[dict]:
    pz = C.load_npz(tdir / "predictions.npz")
    p_conds = pz["conditions"].astype(str).tolist()
    C.check(p_conds == sp["outer_test"], f"{m} {fk}: test condition alignment mismatch")
    C.check(np.array_equal(pz["genes"].astype(str), genes), f"{m} {fk}: gene order mismatch")
    C.check(np.allclose(pz["reference"].astype(np.float64), ref, rtol=0, atol=1e-5), f"{m} {fk}: reference mismatch")
    y_pred = pz["y_pred"].astype(np.float64)
    C.check(y_pred.shape == (len(p_conds), 2000) and np.isfinite(y_pred).all(), f"{m} {fk}: invalid prediction array")
    rows = []
    for j, cond in enumerate(p_conds):
        sc = C.score_condition(truth_map[cond], y_pred[j], ref, genes)
        rows.append(
            dict(
                method=m, repeat=r, fold=f, fold_id=fk, condition=cond,
                MAE=sc["MAE"], RMSE=sc["RMSE"], Pearson_delta=sc["Pearson_delta"],
                WMSE=sc["WMSE"], Top20_Pearson_delta=sc["Top20_Pearson_delta"],
                Top20_recall=sc["Top20_recall"],
                Pearson_delta_na_reason=sc["Pearson_delta_na_reason"],
                Top20_Pearson_delta_na_reason=sc["Top20_Pearson_delta_na_reason"],
                WMSE_na_reason=sc["WMSE_na_reason"],
            )
        )
    return rows


def main():
    complete = []
    completed_methods = [m for m in C.METHODS if m != "GEARS"] + ["LA"]
    pairs = C.ALL_FOLDS
    for method in completed_methods + ["GEARS_r1_5fold"]:
        for r, f in pairs if method != "GEARS_r1_5fold" else pairs[:5]:
            fk = C.fold_id(r, f)
            if method == "LA":
                task = C.ROOT/"main/la/norman/tasks"/f"full_{fk}"
                receipt = C.load_json(task/"complete.json")
                passed = C.sha256_file(task/"predictions.npz") == receipt["prediction_sha256"]
            else:
                task = C.task_dir(method, r, f)
                passed = C.task_is_complete(task)
            C.check(passed, f"Missing or changed prediction task {task}")
            complete.append((method, r, f, fk, task))
    references = C.load_npz(C.ORIG_CV/"data/references.npz")
    truth = C.load_npz(C.ORIG_CV/"data/evaluation_truth.npz")
    genes = references["genes"]
    C.check(np.array_equal(genes, truth["genes"]), "Truth gene order")
    truth_map = dict(zip(truth["conditions"], truth["y_true"]))
    rows = []
    for method, r, f, fk, task in complete:
        rows.extend(score_task_dir(method, r, f, fk, task, C.get_fold_split(r, f),
                                  genes, references["reference"], truth_map))
    pair_df = pd.DataFrame(rows)
    C.check(pair_df.groupby("method").size().to_dict() ==
            {**dict.fromkeys(completed_methods, 512), "GEARS_r1_5fold": 128}, "Coverage")
    C.save_tsv(C.OUT/"per_pair_metrics.tsv", pair_df)
    gears_r1_complete = True

    def summarize_group(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
        recs = []
        for k, g in df.groupby(keys, sort=False):
            if not isinstance(k, tuple):
                k = (k,)
            rec = dict(zip(keys, k))
            rec["n_records"] = int(len(g))
            rec["n_unique_pairs"] = int(g["condition"].nunique())
            for met in C.METRICS:
                v = g[met].dropna()
                rec[met] = float(v.mean()) if len(v) else np.nan
                rec[f"{met}_n_valid"] = int(len(v))
            recs.append(rec)
        return pd.DataFrame(recs)

    # 2. Full 20-fold summaries for completed methods only
    comp_pairs = pair_df[pair_df["method"].isin(completed_methods)].copy()
    fold_df = summarize_group(comp_pairs, ["method", "repeat", "fold", "fold_id"])
    rep_df = summarize_group(comp_pairs, ["method", "repeat"])
    C.save_tsv(C.OUT / "fold_metrics.tsv", fold_df)

    overall_rows = []
    for m in completed_methods:
        mr = rep_df[rep_df["method"] == m]
        rec = dict(method=m, repeat="mean_4repeats", n_records=512, n_unique_pairs=128)
        sd_rec = dict(method=m, repeat="sd_4repeats", n_records=4, n_unique_pairs=128)
        for met in C.METRICS:
            rec[met] = float(mr[met].mean())
            rec[f"{met}_n_valid"] = int(mr[f"{met}_n_valid"].sum())
            sd_rec[met] = float(mr[met].std(ddof=1))
            sd_rec[f"{met}_n_valid"] = int(mr[f"{met}_n_valid"].min())
        overall_rows.append(rec)
        overall_rows.append(sd_rec)
    rep_out = pd.concat([rep_df.assign(repeat=rep_df["repeat"].astype(str)), pd.DataFrame(overall_rows)], ignore_index=True)
    C.save_tsv(C.OUT / "repeat_summary.tsv", rep_out)

    # 3. 128-unique-pair paired comparisons for 20-fold completed methods
    desired_contrasts = [
        ("SPED_vs_Empirical_Additive", "SPED", "Empirical_Additive"),
        ("SPED_vs_Ridge", "SPED", "Ridge"),
        ("SPED_vs_OLS", "SPED", "OLS"),
        ("SPED_vs_Global_Mean", "SPED", "Global_Mean"),
        ("SPED_I_vs_SPED", "SPED_I", "SPED"),
        ("SPED_I_vs_Empirical_Additive", "SPED_I", "Empirical_Additive"),
        ("SPED_I_vs_Ridge", "SPED_I", "Ridge"),
        ("SPED_I_vs_OLS", "SPED_I", "OLS"),
        ("SPED_vs_Compositional", "SPED", "Compositional"),
        ("SPED_vs_CPA_style", "SPED", "CPA_style"),
        ("SPED_vs_GEARS", "SPED", "GEARS"),
        ("Compositional_vs_Empirical_Additive", "Compositional", "Empirical_Additive"),
        ("CPA_style_vs_Empirical_Additive", "CPA_style", "Empirical_Additive"),
        ("GEARS_vs_Empirical_Additive", "GEARS", "Empirical_Additive"),
        ("GEARS_vs_Ridge", "GEARS", "Ridge"),
    ]
    rng = np.random.default_rng(C.BOOTSTRAP_SEED)
    comp_rows = []
    for cname, lm, rm in desired_contrasts:
        if lm not in completed_methods or rm not in completed_methods:
            continue
        ldf = comp_pairs[comp_pairs["method"] == lm]
        rdf = comp_pairs[comp_pairs["method"] == rm]
        jdf = ldf.merge(rdf, on=["repeat", "fold", "condition"], suffixes=("_l", "_r"), validate="one_to_one")
        C.check(len(jdf) == 512, f"{cname}: expected 512 merged rows")
        for met in C.METRICS:
            sign = 1.0 if met in C.HIGHER_BETTER else -1.0
            jdf["imp"] = sign * (jdf[f"{met}_l"] - jdf[f"{met}_r"])
            units = jdf.groupby("condition")["imp"].agg(["mean", "count"])
            valid = units.loc[units["count"] == 4, "mean"].dropna().to_numpy(dtype=np.float64)
            reps = [float(jdf[jdf["repeat"] == r]["imp"].dropna().mean()) for r in range(1, 5)]
            dirs = "/".join("+" if v > C.TIE_TOL else "-" if v < -C.TIE_TOL else "=" if pd.notna(v) else "NA" for v in reps)
            if len(valid) > 0:
                draws = rng.integers(0, len(valid), size=(C.N_BOOTSTRAP, len(valid)))
                boot = valid[draws].mean(axis=1)
                lo, hi = np.quantile(boot, [0.025, 0.975])
                nz = valid[np.abs(valid) > 0]
                wp = float(stats.wilcoxon(nz)[1]) if len(nz) > 0 else 1.0
            else:
                lo = hi = wp = np.nan
            comp_rows.append(
                dict(
                    comparison=cname, left_method=lm, right_method=rm, metric=met,
                    is_key_contrast=(cname in {"SPED_vs_Empirical_Additive", "SPED_vs_Ridge"}),
                    n_unique_pairs_complete4=int(len(valid)), n_pair_repeat_rows=int(len(jdf)),
                    mean_improvement=float(valid.mean()) if len(valid) else np.nan,
                    median_improvement=float(np.median(valid)) if len(valid) else np.nan,
                    ci95_low=float(lo) if pd.notna(lo) else np.nan,
                    ci95_high=float(hi) if pd.notna(hi) else np.nan,
                    wins=int((valid > C.TIE_TOL).sum()),
                    ties=int((np.abs(valid) <= C.TIE_TOL).sum()),
                    losses=int((valid < -C.TIE_TOL).sum()),
                    repeat1=reps[0], repeat2=reps[1], repeat3=reps[2], repeat4=reps[3],
                    repeat_directions=dirs, wilcoxon_p_128=wp,
                    direction="positive = left better (MAE/RMSE/WMSE use right - left)",
                    unit="128 unique pairs after averaging 4 repeats",
                )
            )
    paired_cols = [
        "comparison", "left_method", "right_method", "metric", "is_key_contrast",
        "n_unique_pairs_complete4", "n_pair_repeat_rows", "mean_improvement", "median_improvement",
        "ci95_low", "ci95_high", "wins", "ties", "losses",
        "repeat1", "repeat2", "repeat3", "repeat4", "repeat_directions",
        "wilcoxon_p_128", "direction", "unit",
    ]
    paired_df = pd.DataFrame(comp_rows, columns=paired_cols)
    C.save_tsv(C.OUT / "paired_comparisons.tsv", paired_df)

    # 3b. Repeat-1 Complete 5-Fold (128 unique pairs) All-9-Methods Summary & Paired Comparisons
    r1_methods_order = [
        "SPED", "OLS", "Ridge", "CPA_style", "Empirical_Additive",
        "SPED_I", "Compositional", "GEARS_r1_5fold", "Global_Mean",
    ]
    r1_summary_rows = []
    r1_fold_rows = []
    r1_paired_rows = []

    if gears_r1_complete:
        r1_df = pair_df[(pair_df["repeat"] == 1) & (pair_df["method"].isin(r1_methods_order))].copy()
        r1_fold_df = summarize_group(r1_df, ["method", "fold", "fold_id"])
        for m in r1_methods_order:
            sub = r1_df[r1_df["method"] == m]
            fsub = r1_fold_df[r1_fold_df["method"] == m]
            C.check(len(sub) == 128 and sub["condition"].is_unique, f"Repeat-1 {m} missing pairs")
            rec = dict(method=m, scope="repeat1_128pairs_mean", n_folds=5, n_unique_pairs=128)
            fsd = dict(method=m, scope="repeat1_5fold_sd", n_folds=5, n_unique_pairs=128)
            for met in C.METRICS:
                v = sub[met].dropna()
                rec[met] = float(v.mean())
                rec[f"{met}_n_valid"] = int(len(v))
                fsd[met] = float(fsub[met].std(ddof=1))
                fsd[f"{met}_n_valid"] = int(len(fsub[met].dropna()))
            r1_summary_rows.append(rec)
            r1_summary_rows.append(fsd)
            r1_fold_rows.append(fsub)

        r1_sum_df = pd.DataFrame(r1_summary_rows)
        r1_all_folds_df = pd.concat(r1_fold_rows, ignore_index=True)
        C.save_tsv(C.OUT / "repeat1_9methods_summary.tsv", r1_sum_df)
        C.save_tsv(C.OUT / "repeat1_9methods_fold_metrics.tsv", r1_all_folds_df)

        # Paired comparisons involving GEARS_r1_5fold on exact same 128 Repeat-1 OOF pairs
        r1_contrasts = [
            ("SPED_vs_GEARS_r1_5fold", "SPED", "GEARS_r1_5fold"),
            ("OLS_vs_GEARS_r1_5fold", "OLS", "GEARS_r1_5fold"),
            ("Ridge_vs_GEARS_r1_5fold", "Ridge", "GEARS_r1_5fold"),
            ("CPA_style_vs_GEARS_r1_5fold", "CPA_style", "GEARS_r1_5fold"),
            ("Empirical_Additive_vs_GEARS_r1_5fold", "Empirical_Additive", "GEARS_r1_5fold"),
            ("SPED_I_vs_GEARS_r1_5fold", "SPED_I", "GEARS_r1_5fold"),
            ("Compositional_vs_GEARS_r1_5fold", "Compositional", "GEARS_r1_5fold"),
            ("GEARS_r1_5fold_vs_Global_Mean", "GEARS_r1_5fold", "Global_Mean"),
        ]
        rng_r1 = np.random.default_rng(C.BOOTSTRAP_SEED + 1)
        for cname, lm, rm in r1_contrasts:
            ldf = r1_df[r1_df["method"] == lm]
            rdf = r1_df[r1_df["method"] == rm]
            jdf = ldf.merge(rdf, on=["repeat", "fold", "condition"], suffixes=("_l", "_r"), validate="one_to_one")
            C.check(len(jdf) == 128, f"R1 {cname}: expected 128 merged rows")
            for met in C.METRICS:
                sign = 1.0 if met in C.HIGHER_BETTER else -1.0
                imp = (sign * (jdf[f"{met}_l"] - jdf[f"{met}_r"])).dropna().to_numpy(dtype=np.float64)
                draws = rng_r1.integers(0, len(imp), size=(C.N_BOOTSTRAP, len(imp)))
                boot = imp[draws].mean(axis=1)
                lo, hi = np.quantile(boot, [0.025, 0.975])
                nz = imp[np.abs(imp) > 0]
                wp = float(stats.wilcoxon(nz)[1]) if len(nz) > 0 else 1.0
                r1_paired_rows.append(
                    dict(
                        comparison=cname, left_method=lm, right_method=rm, metric=met,
                        n_unique_pairs=int(len(imp)),
                        mean_improvement=float(imp.mean()),
                        median_improvement=float(np.median(imp)),
                        ci95_low=float(lo), ci95_high=float(hi),
                        wins=int((imp > C.TIE_TOL).sum()),
                        ties=int((np.abs(imp) <= C.TIE_TOL).sum()),
                        losses=int((imp < -C.TIE_TOL).sum()),
                        wilcoxon_p_128=wp,
                        direction="positive = left better (MAE/RMSE/WMSE use right - left)",
                        unit="128 unique pairs in Repeat 1 (5 folds)",
                    )
                )
        r1_paired_df = pd.DataFrame(r1_paired_rows)
        C.save_tsv(C.OUT / "repeat1_9methods_paired_comparisons.tsv", r1_paired_df)



if __name__ == "__main__":
    main()
