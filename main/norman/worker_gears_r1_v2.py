#!/usr/bin/env python3
"""Worker for Official GEARS (cell-gears 0.1.1) — Redesigned Repeat-1 5-Fold Smooth Exponential-Decay Schedule.

Must be invoked with: revision_gears_norman_validation/env/bin/python (cell-gears 0.1.1).
Outputs are written cleanly to: tasks/GEARS_r1_5fold/r1_f{1..5}/ (never modifies archived tasks/GEARS/).

Redesigned training strategy (frozen in protocol_gears_r1_addendum.json):
  - Official GEARS_Model(hidden_size=64) & official loss_fct(direction_lambda=0.1, gamma=2) unchanged
  - Adam(lr_init=5e-4, weight_decay=5e-4), batch_size=32, drop_last=True, official clip_grad_value_(1.0)
  - Deterministic ExponentialLR(gamma=0.78) over max_epochs=20:
      ep1=5.00e-4 -> ep5=1.85e-4 -> ep6=1.44e-4 -> ep10=5.35e-5 -> ep15=1.54e-5 -> ep20=4.46e-6
    Exits the unstable high-LR 4th-power regime quickly while providing 15+ epochs of stable refinement.
  - Inner checkpoint selection: lowest inner-val condition-equal MAE among stabilized post-decay epochs
    (epoch >= 6, lr <= 1.44e-4; ties -> earliest). Raw minimum across epochs 1..20 is also recorded.
  - Final refit: fresh initialization with identical init_seed & batch_seed on all outer-allowed data
    (controls + 102 singles + 102/103 outer_train doubles) replaying exact lr_timeline[:best_epoch].
  - Strictly fit-only co-expression graph & dict_filter; 300 real training controls inference;
    5,045 internal gene nodes aligned back to frozen 2,000 common scoring Ensembl genes.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.metadata as md
import os
import sys
import time
import traceback
import types
from pathlib import Path

sys.dont_write_bytecode = True

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from gears import GEARS, PertData
from gears.utils import GeneSimNetwork, filter_pert_in_go, get_coexpression_network_from_train, loss_fct

import common as C

METHOD_NAME = "GEARS_r1_5fold"
LR_INIT = 5e-4
EXP_GAMMA = 0.78
MAX_EPOCHS = 20
MIN_SELECT_EPOCH = 6


def dense(x) -> np.ndarray:
    return np.asarray(x.toarray() if sp.issparse(x) else x, dtype=np.float32)


def load_norman_gears_source() -> tuple[ad.AnnData, PertData, np.ndarray, np.ndarray, np.ndarray]:
    """Load read-only Norman 5,045-gene AnnData and verify exact alignment to frozen 2,000 scoring genes."""
    os.chdir(C.OUT)
    refs = C.load_npz(C.ORIG_CV / "data" / "references.npz")
    pdta = PertData(str(C.GEARS_VAL_DIR / "native_data"), default_pert_graph=False)
    raw_path = Path(os.environ.get("SPED_NORMAN_H5AD", C.ROOT / "inputs/raw/norman.h5ad")).resolve()
    pdta.dataset_name = "norman"
    pdta.dataset_path = str(raw_path.parent)
    pdta.adata = ad.read_h5ad(raw_path)
    pdta.set_pert_genes()
    # GEARS 0.1.1 PertData.load applies this GO filter. The formal worker
    # discarded the loader's graph cache and constructed fit-only graphs.
    admitted = pdta.adata.obs.condition.apply(lambda label: filter_pert_in_go(label, pdta.pert_names))
    pdta.adata = pdta.adata[admitted.to_numpy(), :]
    pdta.dataset_processed = {}
    a = pdta.adata
    raw = a.obs["condition"].astype(str).to_numpy()
    canon = np.array([C.canonical_condition(c) for c in raw])
    genes_5045 = a.var_names.astype(str).to_numpy()
    gene_index = pd.Index(genes_5045).get_indexer(refs["genes"].astype(str))
    C.check(len(genes_5045) == 5045 and (gene_index >= 0).all(), "GEARS 5045->2000 gene mapping failed")
    C.check(genes_5045[gene_index].tolist() == refs["genes"].astype(str).tolist(), "Ensembl ID order mismatch")
    C.check(a.var["gene_name"].astype(str).to_numpy()[gene_index].tolist() == refs["symbols"].astype(str).tolist(), "Symbol mismatch")
    ctrl_mean = np.asarray(a.X[raw == "ctrl", :].mean(axis=0)).ravel()
    C.check(np.allclose(ctrl_mean[gene_index], refs["reference"], rtol=1e-5, atol=2e-5), "Control reference mismatch")
    return a, pdta, raw, canon, gene_index


def parse_gears_pert_idx(raw_cond: str, pert2idx: dict[str, int]) -> list[int]:
    if raw_cond == "ctrl":
        return [-1]
    parts = [p for p in raw_cond.split("+") if p != "ctrl"]
    return [pert2idx[p] for p in parts]


def verify_fast_batch_identity(model: torch.nn.Module, ctrl_x: torch.Tensor, pert_list: list[str], device: str) -> float:
    """Verify SimpleNamespace batch produces identical output to official PyG Batch.from_data_list."""
    from torch_geometric.data import Batch, Data
    model.eval()
    p2i = {p: i for i, p in enumerate(pert_list)}
    p_idx = [[p2i["AHR"], p2i["FEV"]], [p2i["KLF1"]]]
    dlist = [
        Data(x=ctrl_x[0].unsqueeze(1).cpu(), pert_idx=p_idx[0]),
        Data(x=ctrl_x[1].unsqueeze(1).cpu(), pert_idx=p_idx[1]),
    ]
    pyg_b = Batch.from_data_list(dlist).to(device)
    fast_b = types.SimpleNamespace(
        x=ctrl_x[:2].reshape(-1, 1),
        pert_idx=p_idx,
        batch=torch.arange(2, device=device).repeat_interleave(ctrl_x.shape[1]),
    )
    with torch.inference_mode():
        o1 = model(pyg_b)
        o2 = model(fast_b)
    diff = float((o1 - o2).abs().max().item())
    C.check(diff < 1e-6, f"GEARS fast batch adapter mismatch vs PyG Batch: {diff}")
    return diff


@torch.inference_mode()
def predict_gears_conditions(
    model: torch.nn.Module,
    cond_names: list[str],
    ctrl_x_gpu: torch.Tensor,
    pert2idx: dict[str, int],
    n_genes: int,
    seed_base: int,
    device: str,
    n_ctrl_samples: int = 300,
) -> np.ndarray:
    """Predict condition means starting from n_ctrl_samples real training control cells (exact official GEARS inference)."""
    model.eval()
    n_ctrl = ctrl_x_gpu.shape[0]
    batch_vec = torch.arange(n_ctrl_samples, device=device).repeat_interleave(n_genes)
    preds = []
    for j, c in enumerate(cond_names):
        targets = [g for g in c.split("+") if g != "ctrl"]
        p_idx = [[pert2idx[g] for g in targets]] * n_ctrl_samples
        rng = np.random.RandomState(seed_base + j)
        pick = torch.as_tensor(rng.randint(0, n_ctrl, size=n_ctrl_samples), dtype=torch.long, device=device)
        bx = ctrl_x_gpu[pick].reshape(-1, 1)
        batch = types.SimpleNamespace(x=bx, pert_idx=p_idx, batch=batch_vec)
        out = model(batch)  # (300, 5045)
        preds.append(out.mean(dim=0).cpu().numpy().astype(np.float64))
    return np.stack(preds, axis=0)


def build_lr_schedule(max_epochs: int) -> list[float]:
    return [float(LR_INIT * (EXP_GAMMA ** (ep - 1))) for ep in range(1, max_epochs + 1)]


def fit_gears_pass(
    a: ad.AnnData,
    pdta: PertData,
    raw: np.ndarray,
    canon: np.ndarray,
    gene_index: np.ndarray,
    fit_doubles: list[str],
    singles: list[str],
    ref_2000: np.ndarray,
    genes_2000: np.ndarray,
    init_seed: int,
    batch_seed: int,
    graph_cache_dir: Path,
    graph_tag: str,
    lr_schedule: list[float],
    val_names: list[str] | None,
    val_truth_2000: np.ndarray | None,
    device: str,
    resume_path: Path | None = None,
) -> dict:
    """Train official GEARS_Model strictly on allowed fit cells (controls + 102 singles + fit_doubles)."""
    os.chdir(C.OUT)
    allowed_canon = set(["ctrl"] + singles + fit_doubles)
    fit_idx = np.flatnonzero(np.isin(canon, list(allowed_canon)))
    ctrl_idx = np.flatnonzero(raw == "ctrl")
    C.check(set(ctrl_idx).issubset(set(fit_idx)), "Controls missing from fit_idx")
    if val_names is not None:
        C.check(not (set(canon[fit_idx]) & set(val_names)), "LEAKAGE: val condition in GEARS fit_idx!")

    # Build fit-only co-expression graph
    graph_cache_dir.mkdir(parents=True, exist_ok=True)
    (graph_cache_dir / "norman").mkdir(parents=True, exist_ok=True)
    fit_raw_conds = sorted(set(raw[fit_idx].tolist()))
    pdta.node_map = {g: i for i, g in enumerate(a.var["gene_name"])}
    pdta.dataloader = {}
    pdta.split = graph_tag
    pdta.seed = init_seed
    pdta.train_gene_set_size = 1.0
    pdta.set2conditions = {"train": fit_raw_conds}
    pdta.subgroup = None
    pdta.gene_names = a.var["gene_name"]

    graph_a = a[fit_idx, :]
    edges = get_coexpression_network_from_train(
        graph_a, 0.4, 20, str(graph_cache_dir), "norman", graph_tag, init_seed, 1.0, pdta.set2conditions
    )
    coexpress_net = GeneSimNetwork(edges, a.var["gene_name"].tolist(), pdta.node_map)
    coexpress_csv = graph_cache_dir / "norman" / f"{graph_tag}_{init_seed}_1.0_0.4_20_co_expression_network.csv"

    # Build fit-only expression-driven dict_filter
    dict_filter = {}
    for rc in fit_raw_conds:
        if rc == "ctrl":
            continue
        rows = fit_idx[raw[fit_idx] == rc]
        dict_filter[rc] = np.flatnonzero(np.asarray((a.X[rows, :] != 0).sum(axis=0)).ravel() > 0)

    # Initialize official GEARS_Model
    C.set_deterministic(init_seed)
    gears_obj = GEARS(pdta, device=device, weight_bias_track=False)
    gears_obj.model_initialize(
        hidden_size=64,
        G_coexpress=coexpress_net.edge_index,
        G_coexpress_weight=coexpress_net.edge_weight,
    )
    gears_obj.dict_filter = dict_filter
    model = gears_obj.model.to(device)
    init_sha = C.sha256_state(model.state_dict())
    pert_list = gears_obj.pert_list
    pert2idx = {p: i for i, p in enumerate(pert_list)}
    n_genes = gears_obj.num_genes  # 5045
    dir_lambda = float(gears_obj.config["direction_lambda"])

    fit_x_gpu = torch.as_tensor(dense(a.X[fit_idx, :]), dtype=torch.float32, device=device)
    ctrl_x_gpu = torch.as_tensor(dense(a.X[ctrl_idx, :]), dtype=torch.float32, device=device)
    ctrl_mean_gpu = ctrl_x_gpu.mean(dim=0)
    fit_raw_arr = raw[fit_idx]
    fit_is_ctrl = (fit_raw_arr == "ctrl")
    fit_pert_idxs = [parse_gears_pert_idx(rc, pert2idx) for rc in fit_raw_arr]

    adapter_diff = verify_fast_batch_identity(model, ctrl_x_gpu, pert_list, device)

    rng_ctrl = np.random.RandomState(batch_seed)
    basal_ctrl_pick = rng_ctrl.randint(0, len(ctrl_idx), size=len(fit_idx))
    fit_basal_gpu = ctrl_x_gpu[torch.as_tensor(basal_ctrl_pick, dtype=torch.long, device=device)].clone()
    ctrl_pos = torch.as_tensor(np.flatnonzero(fit_is_ctrl), dtype=torch.long, device=device)
    fit_basal_gpu[ctrl_pos] = fit_x_gpu[ctrl_pos]

    opt = torch.optim.Adam(model.parameters(), lr=lr_schedule[0], weight_decay=5e-4)
    gen = torch.Generator(device="cpu").manual_seed(batch_seed)
    order_hash = hashlib.sha256()

    n_fit = len(fit_idx)
    bsz = 32
    n_batches = n_fit // bsz
    batch_vec = torch.arange(bsz, device=device).repeat_interleave(n_genes)
    params_list = [p for p in model.parameters() if p.requires_grad]

    cum_steps = 0
    history = []
    lr_timeline = []
    val_maes = []
    best_sel_mae = float("inf")
    best_sel_epoch = MIN_SELECT_EPOCH
    best_all_mae = float("inf")
    best_all_epoch = 1
    clip_steps_total = 0
    max_abs_grad_before_clip = 0.0
    max_epochs = len(lr_schedule)
    start_ep = 1

    if resume_path is not None and resume_path.exists():
        ck = torch.load(resume_path, map_location=device, weights_only=False)
        if int(ck.get("max_epochs", -1)) == max_epochs and ck.get("graph_tag") == graph_tag:
            model.load_state_dict(ck["model_state"], strict=True)
            opt.load_state_dict(ck["opt_state"])
            gen.set_state(ck["gen_state"].cpu())
            history = list(ck["history"])
            lr_timeline = list(ck["lr_timeline"])
            val_maes = list(ck["val_maes"])
            best_sel_mae = float(ck["best_sel_mae"])
            best_sel_epoch = int(ck["best_sel_epoch"])
            best_all_mae = float(ck["best_all_mae"])
            best_all_epoch = int(ck["best_all_epoch"])
            cum_steps = int(ck["cum_steps"])
            clip_steps_total = int(ck["clip_steps_total"])
            max_abs_grad_before_clip = float(ck["max_abs_grad_before_clip"])
            init_sha = str(ck.get("init_sha256", init_sha))
            start_ep = int(ck["epoch"]) + 1
            print(f"GEARS_r1 [{graph_tag}] RESUMED from {resume_path.name} at ep {start_ep}/{max_epochs}", flush=True)

    for ep in range(start_ep, max_epochs + 1):
        ep_t0 = time.time()
        cur_lr = float(lr_schedule[ep - 1])
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        lr_timeline.append(cur_lr)

        model.train()
        perm_cpu = torch.randperm(n_fit, generator=gen).numpy()
        order_hash.update(perm_cpu.tobytes())
        perm_gpu = torch.as_tensor(perm_cpu, dtype=torch.long, device=device)

        # Accumulate audit scalars on GPU to avoid per-batch CPU sync overhead (100% mathematically identical)
        loss_sum_t = torch.zeros((), dtype=torch.float64, device=device)
        mse_sum_t = torch.zeros((), dtype=torch.float64, device=device)
        ep_clip_t = torch.zeros((), dtype=torch.long, device=device)
        ep_gmax_t = torch.zeros((), dtype=torch.float32, device=device)

        for b_i in range(n_batches):
            sl_start = b_i * bsz
            sl_end = sl_start + bsz
            idx_gpu = perm_gpu[sl_start:sl_end]
            idx_cpu = perm_cpu[sl_start:sl_end]

            bx = fit_basal_gpu[idx_gpu].reshape(-1, 1)
            by = fit_x_gpu[idx_gpu]
            p_idxs = [fit_pert_idxs[k] for k in idx_cpu]
            perts = fit_raw_arr[idx_cpu].tolist()
            batch = types.SimpleNamespace(x=bx, pert_idx=p_idxs, batch=batch_vec)

            opt.zero_grad(set_to_none=True)
            pred = model(batch)
            loss = loss_fct(pred, by, perts, ctrl=ctrl_mean_gpu, dict_filter=dict_filter, direction_lambda=dir_lambda)
            loss.backward()

            gmax_b = torch.stack([p.grad.detach().abs().max() for p in params_list if p.grad is not None]).max()
            ep_clip_t += (gmax_b > 1.0).long()
            ep_gmax_t = torch.maximum(ep_gmax_t, gmax_b)

            torch.nn.utils.clip_grad_value_(params_list, clip_value=1.0)
            opt.step()
            cum_steps += 1
            loss_sum_t += loss.detach().to(torch.float64)
            with torch.no_grad():
                mse_sum_t += torch.mean((pred.detach() - by) ** 2).to(torch.float64)

        ep_loss = float(loss_sum_t.item()) / max(n_batches, 1)
        ep_mse = float(mse_sum_t.item()) / max(n_batches, 1)
        ep_clips = int(ep_clip_t.item())
        ep_gmax = float(ep_gmax_t.item())
        C.check(np.isfinite(ep_loss) and np.isfinite(ep_mse), f"GEARS_r1_5fold non-finite loss at ep {ep}")
        clip_steps_total += ep_clips
        if ep_gmax > max_abs_grad_before_clip:
            max_abs_grad_before_clip = ep_gmax

        row = dict(
            epoch=ep,
            lr=cur_lr,
            batches_in_epoch=n_batches,
            cum_optimizer_steps=cum_steps,
            train_loss=ep_loss,
            train_mse_all=ep_mse,
            ep_grad_clip_steps=ep_clips,
            ep_max_abs_grad=ep_gmax,
            epoch_seconds=round(time.time() - ep_t0, 2),
        )

        if val_names is not None:
            vp_5045 = predict_gears_conditions(
                model, val_names, ctrl_x_gpu, pert2idx, n_genes, seed_base=9500, device=device, n_ctrl_samples=300
            )
            vp_2000 = vp_5045[:, gene_index]
            vm = C.eval_condition_matrix(val_truth_2000, vp_2000, ref_2000, genes_2000)
            vmae = vm["val_MAE"]
            val_maes.append(vmae)
            row.update(vm)

            if vmae < best_all_mae:
                best_all_mae = vmae
                best_all_epoch = ep
            if ep >= MIN_SELECT_EPOCH and vmae < best_sel_mae:
                best_sel_mae = vmae
                best_sel_epoch = ep

            row["eligible_for_selection"] = bool(ep >= MIN_SELECT_EPOCH)
            row["best_epoch_so_far"] = best_sel_epoch if ep >= MIN_SELECT_EPOCH else -1
            row["best_all_epoch_so_far"] = best_all_epoch
            history.append(row)
            print(
                f"GEARS_r1 [{graph_tag}] ep={ep:02d}/{max_epochs} ({row['epoch_seconds']:.1f}s) "
                f"lr={cur_lr:.2e} loss={ep_loss:.4f} mse={ep_mse:.5f} "
                f"val_MAE={vmae:.5f} val_r={vm['val_Pearson_delta']:.4f} val_WMSE={vm['val_WMSE']:.4f} "
                f"best_sel={row['best_epoch_so_far']}",
                flush=True,
            )
        else:
            history.append(row)
            print(
                f"GEARS_r1 [{graph_tag}] refit ep={ep:02d}/{max_epochs} ({row['epoch_seconds']:.1f}s) "
                f"lr={cur_lr:.2e} loss={ep_loss:.4f} mse={ep_mse:.5f}",
                flush=True,
            )

        if resume_path is not None:
            tmp_rp = resume_path.with_suffix(".pt.tmp")
            torch.save(
                dict(
                    graph_tag=graph_tag,
                    max_epochs=max_epochs,
                    epoch=ep,
                    init_sha256=init_sha,
                    model_state={k: v.detach().cpu() for k, v in model.state_dict().items()},
                    opt_state=opt.state_dict(),
                    gen_state=gen.get_state().cpu(),
                    history=history,
                    lr_timeline=lr_timeline,
                    val_maes=val_maes,
                    best_sel_mae=best_sel_mae,
                    best_sel_epoch=best_sel_epoch,
                    best_all_mae=best_all_mae,
                    best_all_epoch=best_all_epoch,
                    cum_steps=cum_steps,
                    clip_steps_total=clip_steps_total,
                    max_abs_grad_before_clip=max_abs_grad_before_clip,
                ),
                tmp_rp,
            )
            os.replace(tmp_rp, resume_path)

    return dict(
        model=model,
        gears_config=gears_obj.config,
        pert_list=pert_list,
        pert2idx=pert2idx,
        ctrl_x_gpu=ctrl_x_gpu,
        n_genes=n_genes,
        init_sha256=init_sha,
        minibatch_order_sha256=order_hash.hexdigest(),
        coexpress_csv=str(coexpress_csv),
        coexpress_sha256=C.sha256_file(coexpress_csv),
        adapter_maxdiff=adapter_diff,
        n_fit_cells=int(n_fit),
        n_ctrl_cells=int(len(ctrl_idx)),
        history=history,
        lr_timeline=lr_timeline,
        val_maes=val_maes,
        best_epoch=best_sel_epoch,
        best_sel_mae=best_sel_mae,
        best_all_epoch=best_all_epoch,
        best_all_mae=best_all_mae,
        last_epoch=len(history),
        stop_reason="refit_target_epoch_reached" if val_names is None else f"fixed_schedule_{max_epochs}ep_completed",
        cum_optimizer_steps=cum_steps,
        grad_clip_steps=clip_steps_total,
        max_abs_grad_before_clip=max_abs_grad_before_clip,
        dict_filter=dict_filter,
    )


def run_fold(r: int, f: int, a: ad.AnnData, pdta: PertData, raw: np.ndarray, canon: np.ndarray, gene_index: np.ndarray, device: str) -> None:
    C.check(r == 1, f"worker_gears_r1_v2 is strictly scoped to Repeat 1, got r={r}")
    fk = C.fold_id(r, f)
    tdir = C.OUT / "tasks" / METHOD_NAME / fk
    tdir.mkdir(parents=True, exist_ok=True)
    with (tdir / "task.lock").open("a") as lf:
        try:
            fcntl.flock(lf, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"LOCKED {METHOD_NAME} {fk}", flush=True)
            return
        if C.task_is_complete(tdir):
            print(f"SKIP {METHOD_NAME} {fk} (complete)", flush=True)
            return

        t0 = time.time()
        try:
            C.check(md.version("cell-gears") == "0.1.1", f"Expected cell-gears 0.1.1, got {md.version('cell-gears')}")
            sp = C.get_fold_split(r, f)
            refs = C.load_npz(C.ORIG_CV / "data" / "references.npz")
            genes_2000 = refs["genes"].astype(str)
            singles = refs["single_conditions"].astype(str).tolist()
            ref_2000 = refs["reference"].astype(np.float64)

            # Inner-val truth strictly from inner_val doubles inside outer_train
            val_truth_2000 = np.stack(
                [dense(a.X[canon == c, :][:, gene_index]).mean(axis=0, dtype=np.float64) for c in sp["inner_val"]],
                axis=0,
            )

            full_lrs = build_lr_schedule(MAX_EPOCHS)

            # 1. Inner validation (20 epochs deterministic ExponentialLR; reuse if already completed on disk)
            inner_hist_p = tdir / "inner_history.tsv"
            lr_tl_p = tdir / "lr_timeline.json"
            inner_resume_p = tdir / "inner_resume.pt"
            refit_resume_p = tdir / "refit_resume.pt"
            resumed_from_saved_inner = False

            if inner_hist_p.exists() and lr_tl_p.exists():
                ih_df = pd.read_csv(inner_hist_p, sep="\t")
                lr_timeline = C.load_json(lr_tl_p)
                C.check(len(ih_df) == MAX_EPOCHS, f"{fk}: partial inner_history.tsv ({len(ih_df)} rows)")
                resumed_from_saved_inner = True
                best_ep = int(lr_timeline["selected_epoch"])
                last_ep = int(lr_timeline["last_inner_epoch"])
                inner_val_maes = ih_df["val_MAE"].astype(float).tolist()
                inner_coexp_csv = tdir / "inner_graph_cache" / "norman" / f"{fk}_r1v2_inner_{sp['init_seed']}_1.0_0.4_20_co_expression_network.csv"
                inner_allowed = set(["ctrl"] + singles + sp["inner_train"])
                inner_n_fit_cells = int(np.isin(canon, list(inner_allowed)).sum())
                inner_res = dict(
                    history=ih_df.to_dict(orient="records"),
                    val_maes=inner_val_maes,
                    best_epoch=best_ep,
                    best_all_epoch=int(lr_timeline["raw_best_epoch_all"]),
                    best_all_mae=float(ih_df["val_MAE"].min()),
                    last_epoch=last_ep,
                    stop_reason=f"fixed_schedule_{MAX_EPOCHS}ep_completed",
                    cum_optimizer_steps=int(ih_df["cum_optimizer_steps"].iloc[-1]),
                    n_fit_cells=inner_n_fit_cells,
                    coexpress_sha256=C.sha256_file(inner_coexp_csv) if inner_coexp_csv.exists() else "",
                    init_sha256="",
                )
                print(
                    f"GEARS_r1 [{fk}] REUSED completed inner_history.tsv (20/20) & lr_timeline.json | best_ep={best_ep}",
                    flush=True,
                )
            else:
                inner_res = fit_gears_pass(
                    a=a, pdta=pdta, raw=raw, canon=canon, gene_index=gene_index,
                    fit_doubles=sp["inner_train"], singles=singles,
                    ref_2000=ref_2000, genes_2000=genes_2000,
                    init_seed=sp["init_seed"], batch_seed=sp["batch_seed"],
                    graph_cache_dir=tdir / "inner_graph_cache", graph_tag=f"{fk}_r1v2_inner",
                    lr_schedule=full_lrs,
                    val_names=sp["inner_val"], val_truth_2000=val_truth_2000, device=device,
                    resume_path=inner_resume_p,
                )
                best_ep = int(inner_res["best_epoch"])
                last_ep = int(inner_res["last_epoch"])
                C.save_tsv(inner_hist_p, inner_res["history"])
                lr_timeline = dict(
                    scheduler=f"ExponentialLR(lr_init={LR_INIT}, gamma={EXP_GAMMA})",
                    min_select_epoch=MIN_SELECT_EPOCH,
                    full_inner_lrs=inner_res["lr_timeline"],
                    replayed_lrs=inner_res["lr_timeline"][:best_ep],
                    selected_epoch=best_ep,
                    raw_best_epoch_all=int(inner_res["best_all_epoch"]),
                    last_inner_epoch=last_ep,
                )
                C.dump_json(lr_tl_p, lr_timeline)
                del inner_res["model"]
                torch.cuda.empty_cache()

            cap_warn, cap_reasons = C.compute_cap_warning(
                inner_res["val_maes"], best_epoch=best_ep, last_epoch=last_ep, max_epochs=MAX_EPOCHS, near_cap_margin=2,
            )

            # 2. Final refit from scratch on ALL outer-allowed data to best_ep replaying exact LR timeline
            refit_res = fit_gears_pass(
                a=a, pdta=pdta, raw=raw, canon=canon, gene_index=gene_index,
                fit_doubles=sp["outer_train"], singles=singles,
                ref_2000=ref_2000, genes_2000=genes_2000,
                init_seed=sp["init_seed"], batch_seed=sp["batch_seed"],
                graph_cache_dir=tdir / "refit_graph_cache", graph_tag=f"{fk}_r1v2_refit",
                lr_schedule=lr_timeline["replayed_lrs"],
                val_names=None, val_truth_2000=None, device=device,
                resume_path=refit_resume_p,
            )
            C.save_tsv(tdir / "refit_history.tsv", refit_res["history"])

            # Save checkpoint BEFORE outer inference
            ckpt_state = {k: v.detach().cpu() for k, v in refit_res["model"].state_dict().items()}
            ckpt_cfg = {k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v) for k, v in refit_res["gears_config"].items()}
            torch.save(
                dict(
                    state=ckpt_state,
                    gears_config=ckpt_cfg,
                    pert_list=refit_res["pert_list"],
                    genes_5045=a.var_names.astype(str).tolist(),
                    gene_index_2000=gene_index.tolist(),
                    genes_2000=genes_2000.tolist(),
                    repeat=r, fold=f,
                    init_seed=sp["init_seed"], batch_seed=sp["batch_seed"],
                    selected_epoch=best_ep,
                    gears_version="0.1.1",
                    strategy="ExponentialLR_lr5e-4_gamma0.78_20ep_minSelEp6",
                ),
                tdir / "checkpoint.pt",
            )

            # Outer test prediction starting from 300 real training control cells per condition
            pred_5045 = predict_gears_conditions(
                refit_res["model"], sp["outer_test"], refit_res["ctrl_x_gpu"], refit_res["pert2idx"],
                refit_res["n_genes"], seed_base=9100, device=device, n_ctrl_samples=300,
            )
            pred_2000 = pred_5045[:, gene_index]
            C.check(pred_2000.shape == (len(sp["outer_test"]), 2000) and np.isfinite(pred_2000).all(), f"{METHOD_NAME} {fk} nonfinite pred")

            # Independent checkpoint reload replay check on ALL outer test conditions
            from gears.model import GEARS_Model
            rep_cfg = dict(ckpt_cfg)
            rep_cfg["device"] = device
            m_rep = GEARS_Model(rep_cfg).to(device)
            m_rep.load_state_dict(ckpt_state, strict=True)
            pred_rep_5045 = predict_gears_conditions(
                m_rep, sp["outer_test"], refit_res["ctrl_x_gpu"], refit_res["pert2idx"],
                refit_res["n_genes"], seed_base=9100, device=device, n_ctrl_samples=300,
            )
            replay_err = float(np.max(np.abs(pred_2000 - pred_rep_5045[:, gene_index])))
            C.check(replay_err < 1e-4, f"{METHOD_NAME} {fk}: checkpoint replay mismatch {replay_err}")

            np.savez_compressed(
                tdir / "predictions.npz",
                conditions=np.array(sp["outer_test"]),
                genes=genes_2000,
                reference=ref_2000,
                y_pred=pred_2000,
                y_pred_5045=pred_5045.astype(np.float32),
                evaluation_gene_index=gene_index,
            )

            best_row = inner_res["history"][best_ep - 1]
            audit = dict(
                method=METHOD_NAME, repeat=r, fold=f, fold_id=fk,
                strategy="ExponentialLR_lr5e-4_gamma0.78_20ep_minSelEp6",
                label="官方GEARS 0.1.1架构＋本轮重新规划的5折平滑指数衰减调度协议（Repeat 1全128组合）",
                gears_version="0.1.1",
                init_seed=sp["init_seed"], batch_seed=sp["batch_seed"], inner_seed=sp["inner_seed"],
                init_sha256=(inner_res["init_sha256"] or refit_res["init_sha256"]),
                refit_init_sha256=refit_res["init_sha256"],
                resumed_from_saved_inner=resumed_from_saved_inner,
                n_internal_gene_nodes=5045,
                n_scored_genes=2000,
                n_inner_train_singles=102,
                n_inner_train_doubles=len(sp["inner_train"]),
                n_inner_train_cells=inner_res["n_fit_cells"],
                n_inner_val_doubles=len(sp["inner_val"]),
                n_outer_train_singles=102,
                n_outer_train_doubles=len(sp["outer_train"]),
                n_outer_train_cells=refit_res["n_fit_cells"],
                n_control_cells=refit_res["n_ctrl_cells"],
                n_outer_test_doubles=len(sp["outer_test"]),
                best_epoch=best_ep,
                raw_best_epoch_all=int(inner_res["best_all_epoch"]),
                raw_best_inner_val_MAE_all=float(inner_res["best_all_mae"]),
                min_select_epoch=MIN_SELECT_EPOCH,
                last_epoch=last_ep,
                max_epochs=MAX_EPOCHS,
                lr_init=LR_INIT,
                exp_gamma=EXP_GAMMA,
                best_inner_val_MAE=float(best_row["val_MAE"]),
                best_inner_val_Pearson_delta=float(best_row["val_Pearson_delta"]),
                best_inner_val_RMSE=float(best_row["val_RMSE"]),
                best_inner_val_WMSE=float(best_row["val_WMSE"]),
                stop_reason=inner_res["stop_reason"],
                cap_warning=cap_warn,
                cap_warning_reasons=";".join(cap_reasons),
                inner_optimizer_steps=inner_res["cum_optimizer_steps"],
                refit_optimizer_steps=refit_res["cum_optimizer_steps"],
                batches_per_epoch_refit=refit_res["n_fit_cells"] // 32,
                grad_clip_enabled=True,
                grad_clip_value=1.0,
                refit_grad_clip_steps=refit_res["grad_clip_steps"],
                refit_max_abs_grad_before_clip=refit_res["max_abs_grad_before_clip"],
                inner_coexpress_sha256=inner_res["coexpress_sha256"],
                refit_coexpress_sha256=refit_res["coexpress_sha256"],
                fast_batch_adapter_maxdiff=refit_res["adapter_maxdiff"],
                checkpoint_replay_max_error=replay_err,
                inference_controls_sampled=300,
                pred_min=float(pred_2000.min()),
                pred_max=float(pred_2000.max()),
                elapsed_seconds=round(time.time() - t0, 2),
                no_outer_truth_read=True,
                status="COMPLETE",
            )
            C.dump_json(tdir / "audit.json", audit)
            C.mark_complete(
                tdir,
                ["inner_history.tsv", "lr_timeline.json", "refit_history.tsv", "checkpoint.pt", "predictions.npz", "audit.json"],
                method=METHOD_NAME, repeat=r, fold=f,
            )
            for rp in (inner_resume_p, refit_resume_p):
                if rp.exists():
                    rp.unlink()
            print(
                f"COMPLETE {METHOD_NAME} {fk} ({audit['elapsed_seconds']:.1f}s) | "
                f"best={best_ep} (raw_all={audit['raw_best_epoch_all']}) val_MAE={audit['best_inner_val_MAE']:.5f} "
                f"val_r={audit['best_inner_val_Pearson_delta']:.4f} val_WMSE={audit['best_inner_val_WMSE']:.4f} "
                f"pred=[{audit['pred_min']:.2f},{audit['pred_max']:.2f}] cap={cap_warn} replay={replay_err:.2e}",
                flush=True,
            )
        except Exception:
            C.dump_json(tdir / "failure.json", dict(method=METHOD_NAME, fold_id=fk, error=traceback.format_exc(), at=C.now_utc()))
            raise


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=str, required=True, help="Comma-separated Repeat-1 fold indices in 0..4 (r1_f1..r1_f5)")
    args = ap.parse_args()
    torch.set_num_threads(4)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    a, pdta, raw, canon, gene_index = load_norman_gears_source()
    for idx in [int(x) for x in args.folds.split(",") if x.strip() != ""]:
        C.check(0 <= idx <= 4, f"Only Repeat-1 fold indices 0..4 are allowed, got {idx}")
        r, f = C.ALL_FOLDS[idx]
        run_fold(r, f, a, pdta, raw, canon, gene_index, device)


if __name__ == "__main__":
    main()
