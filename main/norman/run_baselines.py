#!/usr/bin/env python3
"""Run all 4 non-neural baselines (Empirical_Additive, OLS, Ridge, Global_Mean) across all 20 folds."""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np

import common as C


def main() -> None:
    t0 = time.time()
    refs = C.load_npz(C.ORIG_CV / "data" / "references.npz")
    genes = refs["genes"].astype(str)
    pert = refs["pert"].astype(str).tolist()
    singles = refs["single_conditions"].astype(str).tolist()
    single_means = refs["single_means"].astype(np.float64)
    reference = refs["reference"].astype(np.float64)

    sx = np.load(C.ORIG_CV / "data" / "single_expression.npy", mmap_mode="r")
    sl = np.load(C.ORIG_CV / "data" / "single_labels.npy").astype(str)
    dx = np.load(C.ORIG_CV / "data" / "double_expression.npy", mmap_mode="r")
    dl = np.load(C.ORIG_CV / "data" / "double_labels.npy").astype(str)

    # Precompute single sums & counts
    single_total_sum = sx.sum(axis=0, dtype=np.float64)
    n_single_cells = int(len(sx))
    sm_map = dict(zip(singles, single_means))
    add_effects = np.stack([sm_map[g + "+ctrl"] - reference for g in pert], axis=0)  # (102, 2000)

    for r, f in C.ALL_FOLDS:
        sp = C.get_fold_split(r, f)
        outer_train = sp["outer_train"]
        outer_test = sp["outer_test"]
        C.check(not (set(outer_train) & set(outer_test)), f"{sp['fold_id']}: overlap")

        # Compute condition means and cell counts strictly for allowed outer_train doubles (never test cells!)
        d_means_list = []
        double_total_sum = np.zeros(len(genes), dtype=np.float64)
        n_double_cells = 0
        for c in outer_train:
            ix = np.flatnonzero(dl == c)
            C.check(len(ix) > 0, f"Missing double cells for {c}")
            sub = dx[ix]
            d_means_list.append(sub.mean(axis=0, dtype=np.float64))
            double_total_sum += sub.sum(axis=0, dtype=np.float64)
            n_double_cells += int(len(ix))

        cond_names = singles + outer_train
        cond_means = np.concatenate([single_means, np.stack(d_means_list, axis=0)], axis=0)  # (204/205, 2000)
        X_train = C.design_for(cond_names, pert).astype(np.float64)
        Y_train = cond_means - reference[None, :]
        X_test = C.design_for(outer_test, pert).astype(np.float64)

        # 1. Empirical Additive
        tdir = C.task_dir("Empirical_Additive", r, f)
        if not C.task_is_complete(tdir):
            tdir.mkdir(parents=True, exist_ok=True)
            pred = (reference[None, :] + X_test @ add_effects).astype(np.float64)
            np.savez_compressed(
                tdir / "predictions.npz",
                conditions=np.array(outer_test), genes=genes, reference=reference, y_pred=pred,
            )
            np.savez_compressed(tdir / "weights.npz", effects=add_effects, pert=np.array(pert), genes=genes)
            audit = dict(
                method="Empirical_Additive", repeat=r, fold=f, fold_id=sp["fold_id"],
                kind="non_neural_analytic", formula="mean_A + mean_B - reference",
                n_train_singles=102, n_train_doubles=0, n_train_cells=n_single_cells,
                n_test_doubles=len(outer_test), no_learnable_coefficients=True,
                no_outer_truth_read=True, status="COMPLETE",
            )
            C.dump_json(tdir / "audit.json", audit)
            C.mark_complete(tdir, ["predictions.npz", "weights.npz", "audit.json"], method="Empirical_Additive", repeat=r, fold=f)

        # 2. OLS (no intercept, equal condition weights, lstsq)
        tdir = C.task_dir("OLS", r, f)
        if not C.task_is_complete(tdir):
            tdir.mkdir(parents=True, exist_ok=True)
            E_ols, residuals, rank, svals = np.linalg.lstsq(X_train, Y_train, rcond=None)
            fit_resid = X_train @ E_ols - Y_train
            pred = (reference[None, :] + X_test @ E_ols).astype(np.float64)
            np.savez_compressed(
                tdir / "predictions.npz",
                conditions=np.array(outer_test), genes=genes, reference=reference, y_pred=pred,
            )
            np.savez_compressed(tdir / "weights.npz", effects=E_ols, pert=np.array(pert), genes=genes)
            audit = dict(
                method="OLS", repeat=r, fold=f, fold_id=sp["fold_id"],
                kind="non_neural_linear", solver="np.linalg.lstsq(rcond=None)",
                condition_weights="equal_condition_mean_no_intercept",
                n_train_singles=102, n_train_doubles=len(outer_train),
                n_train_conditions=len(cond_names), n_train_cells=n_single_cells + n_double_cells,
                n_test_doubles=len(outer_test),
                design_shape=list(X_train.shape), matrix_rank=int(rank),
                singular_value_min=float(svals.min()), singular_value_max=float(svals.max()),
                condition_number=float(svals.max() / svals.min()),
                train_residual_frobenius=float(np.linalg.norm(fit_resid)),
                train_residual_mse=float(np.mean(fit_resid ** 2)),
                numerical_status="OK_FULL_RANK" if int(rank) == X_train.shape[1] else "RANK_DEFICIENT",
                no_outer_truth_read=True, status="COMPLETE",
            )
            C.dump_json(tdir / "audit.json", audit)
            C.mark_complete(tdir, ["predictions.npz", "weights.npz", "audit.json"], method="OLS", repeat=r, fold=f)

        # 3. Ridge (fixed alpha=1.0, direct solve)
        tdir = C.task_dir("Ridge", r, f)
        if not C.task_is_complete(tdir):
            tdir.mkdir(parents=True, exist_ok=True)
            A_mat = X_train.T @ X_train + 1.0 * np.eye(X_train.shape[1], dtype=np.float64)
            rhs = X_train.T @ Y_train
            E_ridge = np.linalg.solve(A_mat, rhs)
            solve_resid = float(np.max(np.abs(A_mat @ E_ridge - rhs)))
            fit_resid = X_train @ E_ridge - Y_train
            eigvals = np.linalg.eigvalsh(A_mat)
            pred = (reference[None, :] + X_test @ E_ridge).astype(np.float64)
            np.savez_compressed(
                tdir / "predictions.npz",
                conditions=np.array(outer_test), genes=genes, reference=reference, y_pred=pred,
            )
            np.savez_compressed(tdir / "weights.npz", effects=E_ridge, pert=np.array(pert), genes=genes)
            audit = dict(
                method="Ridge", repeat=r, fold=f, fold_id=sp["fold_id"],
                kind="non_neural_linear", solver="np.linalg.solve(X^T X + alpha*I, X^T Y)",
                ridge_alpha=1.0, condition_weights="equal_condition_mean_no_intercept",
                n_train_singles=102, n_train_doubles=len(outer_train),
                n_train_conditions=len(cond_names), n_train_cells=n_single_cells + n_double_cells,
                n_test_doubles=len(outer_test),
                design_shape=list(X_train.shape), matrix_rank=int(np.linalg.matrix_rank(A_mat)),
                gram_eig_min=float(eigvals.min()), gram_eig_max=float(eigvals.max()),
                condition_number=float(eigvals.max() / eigvals.min()),
                linear_system_max_residual=solve_resid,
                train_residual_frobenius=float(np.linalg.norm(fit_resid)),
                train_residual_mse=float(np.mean(fit_resid ** 2)),
                numerical_status="OK_SPD" if (eigvals.min() > 0 and solve_resid < 1e-9) else "NUMERICAL_WARNING",
                no_outer_truth_read=True, status="COMPLETE",
            )
            C.dump_json(tdir / "audit.json", audit)
            C.mark_complete(tdir, ["predictions.npz", "weights.npz", "audit.json"], method="Ridge", repeat=r, fold=f)

        # 4. Global Mean (cell-weighted allowed training singles + training doubles; excludes control & test)
        tdir = C.task_dir("Global_Mean", r, f)
        if not C.task_is_complete(tdir):
            tdir.mkdir(parents=True, exist_ok=True)
            total_cells = n_single_cells + n_double_cells
            gmean = (single_total_sum + double_total_sum) / float(total_cells)
            pred = np.tile(gmean[None, :], (len(outer_test), 1)).astype(np.float64)
            np.savez_compressed(
                tdir / "predictions.npz",
                conditions=np.array(outer_test), genes=genes, reference=reference, y_pred=pred,
            )
            np.savez_compressed(tdir / "weights.npz", global_mean=gmean, genes=genes)
            audit = dict(
                method="Global_Mean", repeat=r, fold=f, fold_id=sp["fold_id"],
                kind="non_neural_cell_mean",
                controls_included=False, test_cells_included=False,
                n_train_singles=102, n_train_doubles=len(outer_train),
                n_single_cells=n_single_cells, n_double_cells=n_double_cells,
                n_train_cells=total_cells, n_test_doubles=len(outer_test),
                no_outer_truth_read=True, status="COMPLETE",
            )
            C.dump_json(tdir / "audit.json", audit)
            C.mark_complete(tdir, ["predictions.npz", "weights.npz", "audit.json"], method="Global_Mean", repeat=r, fold=f)

    print(f"ALL 4 NON-NEURAL BASELINES COMPLETE ACROSS 20 FOLDS in {time.time() - t0:.2f}s!", flush=True)


if __name__ == "__main__":
    main()
