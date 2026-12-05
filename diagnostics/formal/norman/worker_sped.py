#!/usr/bin/env python3
"""Worker for SPED and SPED_I using S2a_TwoStage_SqrtW_MSE with matched init/minibatches,
inner-validation MAE checkpoint selection, and full-data refit replaying exact LR timeline.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import os
import sys
import time
import traceback
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np
import torch

import common as C
import models as M


def verify_sped_i_adapter() -> dict:
    """Verify bulk effect-table + get_interaction matches original InteractionPerturbationModel forward & grads."""
    a, _ = M.build_sped_i_matched(102, 2000, 991, "cpu")
    with torch.no_grad():
        a.interaction_module[-1].weight.fill_(0.001)
    pairs = torch.tensor([[0, 1], [2, 3], [4, 5]], dtype=torch.long)
    ref = torch.linspace(0, 1, 2000)
    one = a(pairs[:, 0], pairs[:, 1], torch.ones(3, dtype=torch.long), ref[None].expand(3, -1))
    eff = a.effect_decoder(a.gene_emb.weight)
    two = ref + eff[pairs[:, 0]] + eff[pairs[:, 1]] + a.get_interaction(pairs[:, 0], pairs[:, 1])
    ferr = float((one - two).abs().max().item())
    C.check(ferr < 1e-5, f"SPED_I adapter forward mismatch: {ferr}")
    a.zero_grad(); one.square().mean().backward()
    grads = {n: p.grad.clone() for n, p in a.named_parameters()}
    a.zero_grad(); two.square().mean().backward()
    gerr = max(float((p.grad - grads[n]).abs().max().item()) for n, p in a.named_parameters())
    C.check(gerr < 1e-5, f"SPED_I adapter gradient mismatch: {gerr}")
    return dict(forward_maxdiff=ferr, gradient_maxdiff=gerr, passed=True)


def build_training_tensors(
    fit_doubles: list[str],
    singles: list[str],
    pert: list[str],
    single_means: np.ndarray,
    sx: np.ndarray,
    sl: np.ndarray,
    dx: np.ndarray,
    dl: np.ndarray,
    device: str,
) -> dict:
    """Assemble cell-level tensors & sqrt(n)-weighted condition-mean tensors for strictly allowed fit conditions."""
    # Single cell counts & means
    s_ncells = np.array([int(np.sum(sl == c)) for c in singles], dtype=np.int64)
    d_means_list, d_ncells_list = [], []
    for c in fit_doubles:
        ix = np.flatnonzero(dl == c)
        C.check(len(ix) > 0, f"Missing cells for {c}")
        d_means_list.append(dx[ix].mean(axis=0, dtype=np.float64).astype(np.float32))
        d_ncells_list.append(int(len(ix)))
    d_means = np.stack(d_means_list, axis=0)
    d_ncells = np.array(d_ncells_list, dtype=np.int64)

    cond_names = singles + fit_doubles
    cond_means = np.concatenate([single_means.astype(np.float32), d_means], axis=0)
    cond_ncells = np.concatenate([s_ncells, d_ncells], axis=0)
    cond_is_single = np.array([True] * len(singles) + [False] * len(fit_doubles))
    cg1, cg2, ctid = C.parse_condition_ids(cond_names, pert)

    # sqrt(n_cells) weights normalized separately within singles and within doubles
    w = np.zeros(len(cond_names), dtype=np.float64)
    for mask in [cond_is_single, ~cond_is_single]:
        raw = np.sqrt(cond_ncells[mask].astype(np.float64))
        w[mask] = raw / raw.sum()
    C.check(abs(w[cond_is_single].sum() - 1.0) < 1e-12 and abs(w[~cond_is_single].sum() - 1.0) < 1e-12, "Bad sqrt weights")

    # Cell-level arrays (strictly allowed singles + fit_doubles)
    ix_d = np.flatnonzero(np.isin(dl, fit_doubles))
    cell_x = np.concatenate([np.array(sx, copy=False), dx[ix_d]], axis=0).astype(np.float32)
    cell_labels = np.concatenate([sl, dl[ix_d]], axis=0)
    C.check(set(cell_labels) == set(cond_names), "Cell labels mismatch fit conditions")
    g1, g2, tid = C.parse_condition_ids(cell_labels.tolist(), pert)

    # Double pair table for SPED_I bulk interaction branch evaluation
    p2i = {g: i for i, g in enumerate(pert)}
    double_pair_ids = np.array([[p2i[g] for g in c.split("+")] for c in fit_doubles], dtype=np.int64)
    d_to_idx = {c: i for i, c in enumerate(fit_doubles)}
    cell_branch_idx = np.array([d_to_idx.get(c, 0) for c in cell_labels], dtype=np.int64)
    cond_branch_idx = np.array([d_to_idx.get(c, 0) for c in cond_names], dtype=np.int64)

    return dict(
        n_cells=int(len(cell_x)),
        n_single_cells=int(len(sx)),
        n_double_cells=int(len(ix_d)),
        n_singles=len(singles),
        n_doubles=len(fit_doubles),
        cell_x=torch.as_tensor(cell_x, dtype=torch.float32, device=device),
        cell_g1=torch.as_tensor(g1, dtype=torch.long, device=device),
        cell_g2=torch.as_tensor(np.minimum(g2, len(pert) - 1), dtype=torch.long, device=device),
        cell_tid=torch.as_tensor(tid, dtype=torch.long, device=device),
        cell_branch_idx=torch.as_tensor(cell_branch_idx, dtype=torch.long, device=device),
        double_pair_ids=torch.as_tensor(double_pair_ids, dtype=torch.long, device=device),
        cond_means=torch.as_tensor(cond_means, dtype=torch.float32, device=device),
        cond_g1=torch.as_tensor(cg1, dtype=torch.long, device=device),
        cond_g2=torch.as_tensor(np.minimum(cg2, len(pert) - 1), dtype=torch.long, device=device),
        cond_tid=torch.as_tensor(ctid, dtype=torch.long, device=device),
        cond_branch_idx=torch.as_tensor(cond_branch_idx, dtype=torch.long, device=device),
        cond_is_single=torch.as_tensor(cond_is_single, dtype=torch.bool, device=device),
        cond_weights=torch.as_tensor(w, dtype=torch.float32, device=device),
    )


@torch.inference_mode()
def predict_pairs(
    model: torch.nn.Module,
    method: str,
    pair_names: list[str],
    pert: list[str],
    ref_t: torch.Tensor,
    device: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (y_pred, explicit_branch) in float64."""
    model.eval()
    g1, g2, tid = C.parse_condition_ids(pair_names, pert)
    g1_t = torch.as_tensor(g1, dtype=torch.long, device=device)
    g2_t = torch.as_tensor(np.minimum(g2, len(pert) - 1), dtype=torch.long, device=device)
    dbl_f = torch.as_tensor(tid == 1, dtype=torch.float32, device=device).unsqueeze(1)
    if method == "SPED":
        eff = model.decoder(model.embedding.weight)
        base = ref_t + eff[g1_t] + eff[g2_t] * dbl_f
        branch = torch.zeros_like(base)
    else:
        eff = model.effect_decoder(model.gene_emb.weight)
        base = ref_t + eff[g1_t] + eff[g2_t] * dbl_f
        branch = model.get_interaction(g1_t, g2_t) * dbl_f
    pred = base + branch
    return pred.cpu().numpy().astype(np.float64), branch.cpu().numpy().astype(np.float64)


def fit_s2a_pass(
    method: str,
    init_seed: int,
    batch_seed: int,
    data: dict,
    ref_t: torch.Tensor,
    genes: np.ndarray,
    pert: list[str],
    stage1_epochs: int,
    stage2_steps: int,
    stage2_lr_replay: list[float] | None,
    val_names: list[str] | None,
    val_truth: np.ndarray | None,
    device: str,
) -> dict:
    """Run Stage 1 (cell-level 50 ep) + Stage 2 (sqrt-weighted condition-mean Cosine polish)."""
    if method == "SPED":
        model = M.build_sped(len(pert), init_seed, device)
        common_sha = M.common_param_sha(model, "SPED")
    else:
        model, common_sha = M.build_sped_i_matched(len(pert), len(genes), init_seed, device)

    # Stage 1: cell-level batch_size=256, AdamW(lr=1e-3, wd=1e-4), exact batch_seed
    opt1 = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    gen = torch.Generator(device="cpu").manual_seed(batch_seed)
    order_hash = hashlib.sha256()

    n = data["n_cells"]
    n_batches = (n + 255) // 256
    cum_steps = 0
    history = []
    stage1_lrs = []

    if data["n_doubles"] == 0 and val_names is None and __import__("os").environ.get("S2A_FAST_ZERO") == "1":
        from fast_single_stage1 import fit
        history, stage1_lrs, cum_steps = fit(
            model, method, opt1, data, ref_t, device, gen, order_hash, stage1_epochs)
    else:
        for ep in range(1, stage1_epochs + 1):
            model.train()
            perm_cpu = torch.randperm(n, generator=gen)
            order_hash.update(perm_cpu.numpy().tobytes())
            perm = perm_cpu.to(device)
            xs = data["cell_x"][perm]
            g1s = data["cell_g1"][perm]
            g2s = data["cell_g2"][perm]
            tids = data["cell_tid"][perm]
            brs = data["cell_branch_idx"][perm]

            ls_sum, ld_sum, lt_sum = 0.0, 0.0, 0.0
            ns_b, nd_b = 0, 0
            cur_lr = float(opt1.param_groups[0]["lr"])
            stage1_lrs.append(cur_lr)

            for start in range(0, n, 256):
                y = xs[start:start + 256]
                a = g1s[start:start + 256]
                b = g2s[start:start + 256]
                t = tids[start:start + 256]
                dbl = (t == 1)
                sgl = ~dbl
                if method == "SPED":
                    eff = model.decoder(model.embedding.weight)
                    out = ref_t + eff[a] + eff[b] * dbl.float().unsqueeze(1)
                else:
                    eff = model.effect_decoder(model.gene_emb.weight)
                    out = ref_t + eff[a] + eff[b] * dbl.float().unsqueeze(1)
                    if dbl.any():
                        raw_br = model.get_interaction(data["double_pair_ids"][:, 0], data["double_pair_ids"][:, 1])
                        out = out + raw_br[brs[start:start + 256]] * dbl.float().unsqueeze(1)
                mse = ((out - y) ** 2).mean(dim=1)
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
                C.check(bool(torch.isfinite(loss).item()), f"{method} non-finite Stage-1 loss at ep {ep}")
                opt1.zero_grad(set_to_none=True)
                loss.backward()
                opt1.step()
                cum_steps += 1
                lt_sum += float(loss.item())

            row = dict(
                stage="stage1_cell",
                stage_step=ep,
                global_step=ep,
                lr=cur_lr,
                batches_in_epoch=n_batches,
                cum_optimizer_steps=cum_steps,
                train_loss=lt_sum / n_batches,
                train_single_loss=ls_sum / max(ns_b, 1),
                train_double_loss=ld_sum / max(nd_b, 1),
            )
            if val_names is not None:
                vp, _ = predict_pairs(model, method, val_names, pert, ref_t, device)
                vm = C.eval_condition_matrix(val_truth, vp, ref_t.cpu().numpy(), genes)
                row.update(vm)
            history.append(row)

    # Record Stage-2 step 0 (= end of Stage 1) on validation if inner validation
    stage2_val_maes = []
    if val_names is not None:
        stage2_val_maes.append(history[-1]["val_MAE"])

    # Stage 2: joint S2a_TwoStage_SqrtW_MSE (sqrt(n_cells) condition means, AdamW lr=1e-4, Cosine to 1e-5)
    opt2 = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    sched2 = None if stage2_lr_replay is not None else torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=50, eta_min=1e-5)
    stage2_lrs = []
    is_s = data["cond_is_single"]
    is_d = ~is_s
    w_t = data["cond_weights"]
    cg1 = data["cond_g1"]
    cg2 = data["cond_g2"]
    ctid = data["cond_tid"]
    cbr = data["cond_branch_idx"]
    cy = data["cond_means"]
    cdbl_f = (ctid == 1).float().unsqueeze(1)

    for st in range(1, stage2_steps + 1):
        if stage2_lr_replay is not None:
            cur_lr = float(stage2_lr_replay[st - 1])
            for pg in opt2.param_groups:
                pg["lr"] = cur_lr
        else:
            cur_lr = float(opt2.param_groups[0]["lr"])
        stage2_lrs.append(cur_lr)

        model.train()
        opt2.zero_grad(set_to_none=True)
        if method == "SPED":
            eff = model.decoder(model.embedding.weight)
            out = ref_t + eff[cg1] + eff[cg2] * cdbl_f
        else:
            eff = model.effect_decoder(model.gene_emb.weight)
            out = ref_t + eff[cg1] + eff[cg2] * cdbl_f
            if data["double_pair_ids"].shape[0]:
                raw_br = model.get_interaction(data["double_pair_ids"][:, 0], data["double_pair_ids"][:, 1])
                out = out + raw_br[cbr] * cdbl_f

        mse = ((out - cy) ** 2).mean(dim=1)
        ls = (w_t[is_s] * mse[is_s]).sum()
        ld = (w_t[is_d] * mse[is_d]).sum()
        loss = ls + ld
        C.check(bool(torch.isfinite(loss).item()), f"{method} non-finite Stage-2 loss at step {st}")
        loss.backward()
        opt2.step()
        cum_steps += 1
        if sched2 is not None:
            sched2.step()

        row = dict(
            stage="stage2_s2a_sqrtw",
            stage_step=st,
            global_step=stage1_epochs + st,
            lr=cur_lr,
            batches_in_epoch=1,
            cum_optimizer_steps=cum_steps,
            train_loss=float(loss.item()),
            train_single_loss=float(ls.item()),
            train_double_loss=float(ld.item()),
        )
        if val_names is not None:
            vp, _ = predict_pairs(model, method, val_names, pert, ref_t, device)
            vm = C.eval_condition_matrix(val_truth, vp, ref_t.cpu().numpy(), genes)
            row.update(vm)
            stage2_val_maes.append(vm["val_MAE"])
        history.append(row)

    return dict(
        model=model,
        initial_common_sha256=common_sha,
        minibatch_order_sha256=order_hash.hexdigest(),
        stage1_lrs=stage1_lrs,
        stage2_lrs=stage2_lrs,
        stage2_val_maes=stage2_val_maes,
        cum_optimizer_steps=cum_steps,
        history=history,
    )


def run_fold(r: int, f: int, device: str) -> None:
    fk = C.fold_id(r, f)
    sp = C.get_fold_split(r, f)
    refs = C.load_npz(C.ORIG_CV / "data" / "references.npz")
    genes = refs["genes"].astype(str)
    pert = refs["pert"].astype(str).tolist()
    singles = refs["single_conditions"].astype(str).tolist()
    single_means = refs["single_means"].astype(np.float32)
    ref = refs["reference"].astype(np.float32)
    ref_t = torch.as_tensor(ref, dtype=torch.float32, device=device)

    sx = np.load(C.ORIG_CV / "data" / "single_expression.npy", mmap_mode="r")
    sl = np.load(C.ORIG_CV / "data" / "single_labels.npy").astype(str)
    dx = np.load(C.ORIG_CV / "data" / "double_expression.npy", mmap_mode="r")
    dl = np.load(C.ORIG_CV / "data" / "double_labels.npy").astype(str)

    # Check if both SPED and SPED_I already complete for this fold
    if C.task_is_complete(C.task_dir("SPED", r, f)) and C.task_is_complete(C.task_dir("SPED_I", r, f)):
        print(f"SKIP SPED+SPED_I {fk} (complete)", flush=True)
        return

    # Build inner_val truth ONLY from allowed inner_val doubles (inside outer_train; NEVER outer_test!)
    val_truth = np.stack([dx[dl == c].mean(axis=0, dtype=np.float64) for c in sp["inner_val"]], axis=0)
    inner_data = build_training_tensors(sp["inner_train"], singles, pert, single_means, sx, sl, dx, dl, device)
    outer_data = build_training_tensors(sp["outer_train"], singles, pert, single_means, sx, sl, dx, dl, device)

    pair_sha_check = {}
    for method in ["SPED", "SPED_I"]:
        tdir = C.task_dir(method, r, f)
        tdir.mkdir(parents=True, exist_ok=True)
        with (tdir / "task.lock").open("a") as lf:
            try:
                fcntl.flock(lf, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                print(f"LOCKED {method} {fk}", flush=True)
                continue
            if C.task_is_complete(tdir):
                print(f"SKIP {method} {fk} (complete)", flush=True)
                continue
            t0 = time.time()
            try:
                # 1. Inner validation (Stage 1: 50 ep, Stage 2: 50 steps)
                inner_res = fit_s2a_pass(
                    method=method, init_seed=sp["init_seed"], batch_seed=sp["batch_seed"],
                    data=inner_data, ref_t=ref_t, genes=genes, pert=pert,
                    stage1_epochs=50, stage2_steps=50, stage2_lr_replay=None,
                    val_names=sp["inner_val"], val_truth=val_truth, device=device,
                )
                # Select best Stage-2 step in 0..50 by lowest inner-val MAE (ties -> earliest)
                s2_maes = inner_res["stage2_val_maes"]  # length 51 (index 0..50)
                best_s2_step = int(np.argmin(s2_maes))
                best_val_mae = float(s2_maes[best_s2_step])
                cap_warn, cap_reasons = C.compute_cap_warning(
                    s2_maes[1:], best_epoch=best_s2_step, last_epoch=50, max_epochs=50, near_cap_margin=5,
                )

                # Save inner validation curve & LR timeline
                C.save_tsv(tdir / "inner_history.tsv", inner_res["history"])
                lr_timeline = dict(
                    stage1_lrs=inner_res["stage1_lrs"],
                    stage2_lrs_full=inner_res["stage2_lrs"],
                    stage2_lrs_replayed=inner_res["stage2_lrs"][:best_s2_step],
                    selected_stage1_epochs=50,
                    selected_stage2_steps=best_s2_step,
                )
                C.dump_json(tdir / "lr_timeline.json", lr_timeline)

                # 2. Final refit from scratch on ALL outer-allowed data (102 singles + 102/103 doubles)
                refit_res = fit_s2a_pass(
                    method=method, init_seed=sp["init_seed"], batch_seed=sp["batch_seed"],
                    data=outer_data, ref_t=ref_t, genes=genes, pert=pert,
                    stage1_epochs=50, stage2_steps=best_s2_step,
                    stage2_lr_replay=lr_timeline["stage2_lrs_replayed"],
                    val_names=None, val_truth=None, device=device,
                )
                C.save_tsv(tdir / "refit_history.tsv", refit_res["history"])

                # Save checkpoint BEFORE outer inference
                ckpt_state = {k: v.detach().cpu() for k, v in refit_res["model"].state_dict().items()}
                torch.save(
                    dict(
                        state=ckpt_state,
                        method=method,
                        strategy="S2a_TwoStage_SqrtW_MSE",
                        repeat=r, fold=f,
                        init_seed=sp["init_seed"], batch_seed=sp["batch_seed"],
                        selected_stage1_epochs=50,
                        selected_stage2_steps=best_s2_step,
                        genes=genes.tolist(),
                        pert=pert,
                        reference=ref,
                    ),
                    tdir / "checkpoint.pt",
                )

                # Predict outer test pairs & verify exact checkpoint replay
                pred_test, branch_test = predict_pairs(refit_res["model"], method, sp["outer_test"], pert, ref_t, device)
                C.check(pred_test.shape == (len(sp["outer_test"]), 2000) and np.isfinite(pred_test).all(), f"{method} {fk} nonfinite pred")

                # Independent checkpoint reload replay check on CPU
                if method == "SPED":
                    m_rep = M.build_sped(len(pert), sp["init_seed"], "cpu")
                else:
                    m_rep, _ = M.build_sped_i_matched(len(pert), len(genes), sp["init_seed"], "cpu")
                m_rep.load_state_dict(ckpt_state, strict=True)
                pred_replay, _ = predict_pairs(m_rep, method, sp["outer_test"], pert, torch.as_tensor(ref), "cpu")
                replay_err = float(np.max(np.abs(pred_test - pred_replay)))
                C.check(replay_err < 1e-4, f"{method} {fk}: checkpoint replay mismatch {replay_err}")

                np.savez_compressed(
                    tdir / "predictions.npz",
                    conditions=np.array(sp["outer_test"]),
                    genes=genes,
                    reference=ref.astype(np.float64),
                    y_pred=pred_test,
                    explicit_branch=branch_test,
                )

                pair_sha_check[method] = (
                    inner_res["initial_common_sha256"],
                    inner_res["minibatch_order_sha256"],
                    refit_res["initial_common_sha256"],
                    refit_res["minibatch_order_sha256"],
                )

                audit = dict(
                    method=method, repeat=r, fold=f, fold_id=fk,
                    strategy="S2a_TwoStage_SqrtW_MSE",
                    init_seed=sp["init_seed"], batch_seed=sp["batch_seed"], inner_seed=sp["inner_seed"],
                    initial_common_sha256_inner=inner_res["initial_common_sha256"],
                    minibatch_order_sha256_inner=inner_res["minibatch_order_sha256"],
                    initial_common_sha256_refit=refit_res["initial_common_sha256"],
                    minibatch_order_sha256_refit=refit_res["minibatch_order_sha256"],
                    n_inner_train_singles=inner_data["n_singles"],
                    n_inner_train_doubles=inner_data["n_doubles"],
                    n_inner_train_cells=inner_data["n_cells"],
                    n_inner_val_doubles=len(sp["inner_val"]),
                    n_outer_train_singles=outer_data["n_singles"],
                    n_outer_train_doubles=outer_data["n_doubles"],
                    n_outer_train_cells=outer_data["n_cells"],
                    n_outer_test_doubles=len(sp["outer_test"]),
                    best_epoch=50 + best_s2_step,
                    last_epoch=100,
                    max_epochs=100,
                    selected_stage1_epochs=50,
                    selected_stage2_steps=best_s2_step,
                    best_inner_val_MAE=best_val_mae,
                    best_inner_val_Pearson_delta=float(inner_res["history"][49 + best_s2_step]["val_Pearson_delta"]),
                    best_inner_val_RMSE=float(inner_res["history"][49 + best_s2_step]["val_RMSE"]),
                    stop_reason="fixed_stage1_50ep_plus_stage2_50step_budget",
                    cap_warning=cap_warn,
                    cap_warning_reasons=";".join(cap_reasons),
                    inner_optimizer_steps=inner_res["cum_optimizer_steps"],
                    refit_optimizer_steps=refit_res["cum_optimizer_steps"],
                    batches_per_epoch_refit_stage1=(outer_data["n_cells"] + 255) // 256,
                    explicit_branch_rms_test=float(np.sqrt(np.mean(branch_test ** 2))),
                    checkpoint_replay_max_error=replay_err,
                    elapsed_seconds=round(time.time() - t0, 2),
                    no_outer_truth_read=True,
                    status="COMPLETE",
                )
                C.dump_json(tdir / "audit.json", audit)
                C.mark_complete(
                    tdir,
                    ["inner_history.tsv", "lr_timeline.json", "refit_history.tsv", "checkpoint.pt", "predictions.npz", "audit.json"],
                    method=method, repeat=r, fold=f,
                )
                print(
                    f"COMPLETE {method} {fk} ({audit['elapsed_seconds']:.1f}s) | "
                    f"best_s2={best_s2_step}/50 val_MAE={best_val_mae:.5f} cap={cap_warn} replay={replay_err:.2e}",
                    flush=True,
                )
            except Exception:
                C.dump_json(tdir / "failure.json", dict(method=method, fold_id=fk, error=traceback.format_exc(), at=C.now_utc()))
                raise

    if "SPED" in pair_sha_check and "SPED_I" in pair_sha_check:
        C.check(pair_sha_check["SPED"] == pair_sha_check["SPED_I"], f"{fk}: SPED vs SPED_I init/minibatch mismatch!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=str, required=True, help="Comma-separated indices into ALL_FOLDS (0..19)")
    args = ap.parse_args()
    torch.set_num_threads(4)
    verify_sped_i_adapter()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    for idx in [int(x) for x in args.folds.split(",") if x.strip() != ""]:
        r, f = C.ALL_FOLDS[idx]
        run_fold(r, f, device)


if __name__ == "__main__":
    main()
