from __future__ import annotations
import common as C,models as M
import numpy as np,torch,hashlib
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
            if ep%5==0:print("S2a_STAGE1",method,ep,"loss",row["train_loss"],"val",row.get("val_MAE"),flush=True)

    # Record Stage-2 step 0 (= end of Stage 1) on validation if inner validation
    C.snapshot(model,"stage1_checkpoint.pt",stage=1,epochs=stage1_epochs)
    C.best_snapshot(model,0,history[-1]["val_MAE"]) if val_names is not None else None
    best_observed_mae=history[-1]["val_MAE"] if val_names is not None else float("inf")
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
            if vm["val_MAE"] < best_observed_mae:
                best_observed_mae=vm["val_MAE"];C.best_snapshot(model,st,best_observed_mae)
        history.append(row)

    C.snapshot(model,"stage2_last_checkpoint.pt",stage=2,steps=stage2_steps)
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
