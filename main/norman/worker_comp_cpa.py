#!/usr/bin/env python3
"""Worker for Compositional and BatchNorm-calibrated CPA_style (Section IV.B).

Protocol:
  - Cell-level training, batch_size=256, shuffle=True, lambda_single=lambda_double=1.0
  - AdamW, initial lr=1e-3, weight_decay=1e-4
  - Max 500 epochs, min 50 epochs, validate every epoch on inner-val condition-equal MAE
  - Plateau LR decay: 10 consecutive validations without effective improvement -> lr *= 0.5, min_lr=1e-6
  - Effective improvement: val_MAE < best_eff_MAE - max(1e-6, 1e-4 * best_eff_MAE)
  - Early stopping: after epoch >= 50, stop when 30 consecutive validations have no effective improvement
  - Best epoch: minimum val_MAE over entire run (ties -> earliest epoch)
  - Final refit: fresh init with same init_seed on ALL outer-allowed data to best_epoch,
    replaying exact per-epoch LR timeline from inner validation (no outer test or new val set).
  - CPA_style uses clip_grad_norm_(1.0) + post-fit BatchNorm buffer calibration on TRAIN reference
    inputs only (float64 eval; never runs train() on test data).
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import math
import sys
import time
import traceback
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np
import torch

import common as C
import models as M


def build_cell_tensors(
    fit_doubles: list[str],
    singles: list[str],
    pert: list[str],
    sx: np.ndarray,
    sl: np.ndarray,
    dx: np.ndarray,
    dl: np.ndarray,
    device: str,
) -> dict:
    ix_d = np.flatnonzero(np.isin(dl, fit_doubles))
    cell_x = np.concatenate([np.array(sx, copy=False), dx[ix_d]], axis=0).astype(np.float32)
    cell_labels = np.concatenate([sl, dl[ix_d]], axis=0)
    C.check(set(cell_labels) == set(singles + fit_doubles), "Cell labels mismatch fit conditions")
    g1, g2, tid = C.parse_condition_ids(cell_labels.tolist(), pert)
    return dict(
        n_cells=int(len(cell_x)),
        n_single_cells=int(len(sx)),
        n_double_cells=int(len(ix_d)),
        n_singles=len(singles),
        n_doubles=len(fit_doubles),
        cell_x=torch.as_tensor(cell_x, dtype=torch.float32, device=device),
        cell_g1=torch.as_tensor(g1, dtype=torch.long, device=device),
        cell_g2_comp=torch.as_tensor(g2, dtype=torch.long, device=device),
        cell_g2_cpa=torch.as_tensor(np.minimum(g2, len(pert) - 1), dtype=torch.long, device=device),
        cell_tid=torch.as_tensor(tid, dtype=torch.long, device=device),
    )


@torch.inference_mode()
def eval_model_pairs(
    model: torch.nn.Module,
    method: str,
    pair_names: list[str],
    pert: list[str],
    ref_t: torch.Tensor,
    device: str,
) -> tuple[np.ndarray, dict | None, dict | None]:
    g1, g2, tid = C.parse_condition_ids(pair_names, pert)
    g1_t = torch.as_tensor(g1, dtype=torch.long, device=device)
    tid_t = torch.as_tensor(tid, dtype=torch.long, device=device)
    if method == "Compositional":
        model.eval()
        g2_t = torch.as_tensor(g2, dtype=torch.long, device=device)
        pred = model(g1_t, g2_t, reference=ref_t.unsqueeze(0).expand(len(g1_t), -1))
        return pred.cpu().numpy().astype(np.float64), None, None
    else:
        g2_t = torch.as_tensor(np.minimum(g2, len(pert) - 1), dtype=torch.long, device=device)
        pred, cal_audit, cal_state = M.predict_cpa_calibrated(model, g1_t, g2_t, tid_t, ref_t, n_ref_rows=256)
        return pred.cpu().numpy().astype(np.float64), cal_audit, cal_state


def run_training_pass(
    method: str,
    init_seed: int,
    batch_seed: int,
    data: dict,
    ref_t: torch.Tensor,
    genes: np.ndarray,
    pert: list[str],
    max_epochs: int,
    lr_replay: list[float] | None,
    val_names: list[str] | None,
    val_truth: np.ndarray | None,
    device: str,
) -> dict:
    if method == "Compositional":
        model = M.build_compositional(len(pert), len(genes), init_seed, device)
    else:
        model = M.build_cpa_style(len(pert), len(genes), init_seed, device)

    init_sha = M.parameter_hash(model)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    gen = torch.Generator(device="cpu").manual_seed(batch_seed)
    order_hash = hashlib.sha256()

    n = data["n_cells"]
    n_batches = (n + 255) // 256
    cum_steps = 0
    history = []
    lr_timeline = []
    val_maes = []

    best_raw_mae = float("inf")
    best_epoch = 1
    best_eff_mae = float("inf")
    no_imp_lr = 0
    no_imp_es = 0
    stop_reason = "refit_target_epoch_reached" if lr_replay is not None else "max_epochs_reached"
    clip_count = 0
    max_preclip_norm = 0.0

    g2_key = "cell_g2_comp" if method == "Compositional" else "cell_g2_cpa"

    for ep in range(1, max_epochs + 1):
        if lr_replay is not None:
            cur_lr = float(lr_replay[ep - 1])
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
        else:
            cur_lr = float(opt.param_groups[0]["lr"])
        lr_timeline.append(cur_lr)

        model.train()
        perm_cpu = torch.randperm(n, generator=gen)
        order_hash.update(perm_cpu.numpy().tobytes())
        perm = perm_cpu.to(device)
        xs = data["cell_x"][perm]
        g1s = data["cell_g1"][perm]
        g2s = data[g2_key][perm]
        tids = data["cell_tid"][perm]

        ls_sum, ld_sum, lt_sum = 0.0, 0.0, 0.0
        ns_b, nd_b = 0, 0

        for start in range(0, n, 256):
            y = xs[start:start + 256]
            a = g1s[start:start + 256]
            b = g2s[start:start + 256]
            t = tids[start:start + 256]
            bsz = len(a)
            ref_b = ref_t.unsqueeze(0).expand(bsz, -1)
            if method == "Compositional":
                out = model(a, b, reference=ref_b)
            else:
                out = model(a, b, t, ref_b)
            mse = ((out - y) ** 2).mean(dim=1)
            dbl = (t == 1)
            sgl = ~dbl
            loss = mse.sum() * 0.0
            if sgl.any():
                ls = mse[sgl].mean()
                loss = loss + ls
                ls_sum += float(ls.item())
                ns_b += 1
            if dbl.any():
                ld = mse[dbl].mean()
                loss = loss + ld
                ld_sum += float(ld.item())
                nd_b += 1
            C.check(bool(torch.isfinite(loss).item()), f"{method} non-finite loss at ep {ep}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if method == "CPA_style":
                gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
                if gnorm > 1.0:
                    clip_count += 1
                if gnorm > max_preclip_norm:
                    max_preclip_norm = gnorm
            opt.step()
            cum_steps += 1
            lt_sum += float(loss.item())

        row = dict(
            epoch=ep,
            lr=cur_lr,
            batches_in_epoch=n_batches,
            cum_optimizer_steps=cum_steps,
            train_loss=lt_sum / n_batches,
            train_single_loss=ls_sum / max(ns_b, 1),
            train_double_loss=ld_sum / max(nd_b, 1),
        )

        if val_names is not None:
            vp, _, _ = eval_model_pairs(model, method, val_names, pert, ref_t, device)
            vm = C.eval_condition_matrix(val_truth, vp, ref_t.cpu().numpy(), genes)
            vmae = vm["val_MAE"]
            val_maes.append(vmae)
            row.update(vm)

            # Best checkpoint tracking: strictly lowest MAE (ties -> earliest epoch)
            if vmae < best_raw_mae:
                best_raw_mae = vmae
                best_epoch = ep

            # Effective improvement tracking for plateau decay & early stopping
            if ep == 1:
                best_eff_mae = vmae
                no_imp_lr = 0
                no_imp_es = 0
            else:
                thresh = max(1e-6, 1e-4 * best_eff_mae)
                if vmae < best_eff_mae - thresh:
                    best_eff_mae = vmae
                    no_imp_lr = 0
                    no_imp_es = 0
                else:
                    no_imp_lr += 1
                    no_imp_es += 1

            row["no_improve_lr"] = no_imp_lr
            row["no_improve_es"] = no_imp_es
            row["best_epoch_so_far"] = best_epoch
            history.append(row)

            # Plateau LR decay (patience=10, factor=0.5, min_lr=1e-6)
            if no_imp_lr >= 10:
                new_lr = max(1e-6, cur_lr * 0.5)
                for pg in opt.param_groups:
                    pg["lr"] = new_lr
                no_imp_lr = 0

            # Early stopping (min 50 epochs; then 30 consecutive validations without effective improvement)
            if ep >= 50 and no_imp_es >= 30:
                stop_reason = f"early_stop_ep{ep}_patience30"
                break
        else:
            history.append(row)

    return dict(
        model=model,
        init_sha256=init_sha,
        minibatch_order_sha256=order_hash.hexdigest(),
        history=history,
        lr_timeline=lr_timeline,
        val_maes=val_maes,
        best_epoch=best_epoch,
        best_raw_mae=best_raw_mae,
        last_epoch=len(history),
        stop_reason=stop_reason,
        cum_optimizer_steps=cum_steps,
        grad_clip_steps=clip_count,
        max_preclip_grad_norm=max_preclip_norm,
    )


def run_task(method: str, r: int, f: int, device: str) -> None:
    fk = C.fold_id(r, f)
    tdir = C.task_dir(method, r, f)
    tdir.mkdir(parents=True, exist_ok=True)
    with (tdir / "task.lock").open("a") as lf:
        try:
            fcntl.flock(lf, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"LOCKED {method} {fk}", flush=True)
            return
        if C.task_is_complete(tdir):
            print(f"SKIP {method} {fk} (complete)", flush=True)
            return

        t0 = time.time()
        try:
            sp = C.get_fold_split(r, f)
            refs = C.load_npz(C.ORIG_CV / "data" / "references.npz")
            genes = refs["genes"].astype(str)
            pert = refs["pert"].astype(str).tolist()
            singles = refs["single_conditions"].astype(str).tolist()
            ref = refs["reference"].astype(np.float32)
            ref_t = torch.as_tensor(ref, dtype=torch.float32, device=device)

            sx = np.load(C.ORIG_CV / "data" / "single_expression.npy", mmap_mode="r")
            sl = np.load(C.ORIG_CV / "data" / "single_labels.npy").astype(str)
            dx = np.load(C.ORIG_CV / "data" / "double_expression.npy", mmap_mode="r")
            dl = np.load(C.ORIG_CV / "data" / "double_labels.npy").astype(str)

            val_truth = np.stack([dx[dl == c].mean(axis=0, dtype=np.float64) for c in sp["inner_val"]], axis=0)
            inner_data = build_cell_tensors(sp["inner_train"], singles, pert, sx, sl, dx, dl, device)
            outer_data = build_cell_tensors(sp["outer_train"], singles, pert, sx, sl, dx, dl, device)

            # 1. Inner validation (up to 500 epochs, min 50, plateau 10, ES 30)
            inner_res = run_training_pass(
                method=method, init_seed=sp["init_seed"], batch_seed=sp["batch_seed"],
                data=inner_data, ref_t=ref_t, genes=genes, pert=pert,
                max_epochs=500, lr_replay=None,
                val_names=sp["inner_val"], val_truth=val_truth, device=device,
            )
            best_ep = int(inner_res["best_epoch"])
            last_ep = int(inner_res["last_epoch"])
            cap_warn, cap_reasons = C.compute_cap_warning(
                inner_res["val_maes"], best_epoch=best_ep, last_epoch=last_ep, max_epochs=500, near_cap_margin=10,
            )
            C.save_tsv(tdir / "inner_history.tsv", inner_res["history"])
            lr_timeline = dict(
                full_inner_lrs=inner_res["lr_timeline"],
                replayed_lrs=inner_res["lr_timeline"][:best_ep],
                selected_epoch=best_ep,
                last_inner_epoch=last_ep,
            )
            C.dump_json(tdir / "lr_timeline.json", lr_timeline)

            # 2. Final refit from scratch on ALL outer-allowed data to best_ep replaying exact LR timeline
            refit_res = run_training_pass(
                method=method, init_seed=sp["init_seed"], batch_seed=sp["batch_seed"],
                data=outer_data, ref_t=ref_t, genes=genes, pert=pert,
                max_epochs=best_ep, lr_replay=lr_timeline["replayed_lrs"],
                val_names=None, val_truth=None, device=device,
            )
            C.save_tsv(tdir / "refit_history.tsv", refit_res["history"])

            # 3. Predict outer test (with exact train-reference BN calibration for CPA_style) & save checkpoint
            pred_test, cal_audit, cal_state = eval_model_pairs(
                refit_res["model"], method, sp["outer_test"], pert, ref_t, device
            )
            C.check(pred_test.shape == (len(sp["outer_test"]), 2000) and np.isfinite(pred_test).all(), f"{method} {fk} nonfinite pred")

            if method == "CPA_style":
                C.dump_json(tdir / "BN_calibration.json", cal_audit)
                ckpt_state = cal_state
            else:
                ckpt_state = {k: v.detach().cpu() for k, v in refit_res["model"].state_dict().items()}

            torch.save(
                dict(
                    state=ckpt_state,
                    method=method,
                    repeat=r, fold=f,
                    init_seed=sp["init_seed"], batch_seed=sp["batch_seed"],
                    selected_epoch=best_ep,
                    calibrated_inference_float64=(method == "CPA_style"),
                    genes=genes.tolist(),
                    pert=pert,
                    reference=ref,
                ),
                tdir / "checkpoint.pt",
            )

            # Independent CPU checkpoint replay check (without mutating test stats!)
            g1_te, g2_te, tid_te = C.parse_condition_ids(sp["outer_test"], pert)
            g1_t = torch.as_tensor(g1_te, dtype=torch.long)
            tid_t = torch.as_tensor(tid_te, dtype=torch.long)
            if method == "Compositional":
                m_rep = M.build_compositional(len(pert), len(genes), sp["init_seed"], "cpu")
                m_rep.load_state_dict(ckpt_state, strict=True)
                m_rep.eval()
                with torch.inference_mode():
                    pred_rep = m_rep(g1_t, torch.as_tensor(g2_te, dtype=torch.long), reference=torch.as_tensor(ref).unsqueeze(0).expand(len(g1_t), -1)).numpy().astype(np.float64)
            else:
                m_rep = M.build_cpa_style(len(pert), len(genes), sp["init_seed"], "cpu").double()
                m_rep.load_state_dict({k: v.double() if v.is_floating_point() else v for k, v in ckpt_state.items()}, strict=True)
                m_rep.eval()
                with torch.inference_mode():
                    pred_rep = m_rep(g1_t, torch.as_tensor(np.minimum(g2_te, len(pert) - 1), dtype=torch.long), tid_t, torch.as_tensor(ref, dtype=torch.float64).unsqueeze(0).expand(len(g1_t), -1)).numpy().astype(np.float64)
            replay_err = float(np.max(np.abs(pred_test - pred_rep)))
            C.check(replay_err < 1e-4, f"{method} {fk}: checkpoint replay mismatch {replay_err}")

            np.savez_compressed(
                tdir / "predictions.npz",
                conditions=np.array(sp["outer_test"]),
                genes=genes,
                reference=ref.astype(np.float64),
                y_pred=pred_test,
            )

            best_row = inner_res["history"][best_ep - 1]
            audit = dict(
                method=method, repeat=r, fold=f, fold_id=fk,
                strategy="Section_IV_B_Plateau_ES_LRReplay",
                init_seed=sp["init_seed"], batch_seed=sp["batch_seed"], inner_seed=sp["inner_seed"],
                init_sha256=inner_res["init_sha256"],
                n_inner_train_singles=inner_data["n_singles"],
                n_inner_train_doubles=inner_data["n_doubles"],
                n_inner_train_cells=inner_data["n_cells"],
                n_inner_val_doubles=len(sp["inner_val"]),
                n_outer_train_singles=outer_data["n_singles"],
                n_outer_train_doubles=outer_data["n_doubles"],
                n_outer_train_cells=outer_data["n_cells"],
                n_outer_test_doubles=len(sp["outer_test"]),
                best_epoch=best_ep,
                last_epoch=last_ep,
                max_epochs=500,
                best_inner_val_MAE=float(best_row["val_MAE"]),
                best_inner_val_Pearson_delta=float(best_row["val_Pearson_delta"]),
                best_inner_val_RMSE=float(best_row["val_RMSE"]),
                stop_reason=inner_res["stop_reason"],
                cap_warning=cap_warn,
                cap_warning_reasons=";".join(cap_reasons),
                inner_optimizer_steps=inner_res["cum_optimizer_steps"],
                refit_optimizer_steps=refit_res["cum_optimizer_steps"],
                batches_per_epoch_refit=(outer_data["n_cells"] + 255) // 256,
                grad_clip_enabled=(method == "CPA_style"),
                grad_clip_max_norm=1.0 if method == "CPA_style" else None,
                refit_grad_clip_steps=refit_res["grad_clip_steps"],
                refit_max_preclip_grad_norm=refit_res["max_preclip_grad_norm"],
                bn_calibrated=(method == "CPA_style"),
                checkpoint_replay_max_error=replay_err,
                elapsed_seconds=round(time.time() - t0, 2),
                no_outer_truth_read=True,
                status="COMPLETE",
            )
            C.dump_json(tdir / "audit.json", audit)
            files = ["inner_history.tsv", "lr_timeline.json", "refit_history.tsv", "checkpoint.pt", "predictions.npz", "audit.json"]
            if method == "CPA_style":
                files.append("BN_calibration.json")
            C.mark_complete(tdir, files, method=method, repeat=r, fold=f)
            print(
                f"COMPLETE {method} {fk} ({audit['elapsed_seconds']:.1f}s) | "
                f"best={best_ep}/last={last_ep} val_MAE={audit['best_inner_val_MAE']:.5f} "
                f"stop={inner_res['stop_reason']} cap={cap_warn} replay={replay_err:.2e}",
                flush=True,
            )
        except Exception:
            C.dump_json(tdir / "failure.json", dict(method=method, fold_id=fk, error=traceback.format_exc(), at=C.now_utc()))
            raise


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["Compositional", "CPA_style"], required=True)
    ap.add_argument("--folds", type=str, required=True)
    args = ap.parse_args()
    torch.set_num_threads(4)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    for idx in [int(x) for x in args.folds.split(",") if x.strip() != ""]:
        r, f = C.ALL_FOLDS[idx]
        run_task(args.method, r, f, device)


if __name__ == "__main__":
    main()
