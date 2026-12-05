from __future__ import annotations
import common as C,models as M
import numpy as np,torch,hashlib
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

        batch_ranges=[(a,min(a+256,n)) for a in range(0,n,256)]
        if method=="CPA_style" and n%256==1 and len(batch_ranges)>1:batch_ranges[-2:]=[(batch_ranges[-2][0],n)]
        for start,stop in batch_ranges:
            y = xs[start:stop]
            a = g1s[start:stop]
            b = g2s[start:stop]
            t = tids[start:stop]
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
                C.best_snapshot(model,ep,vmae)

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

            if ep%5==0:print("CELL_INNER",method,ep,"loss",row["train_loss"],"val",vmae,flush=True)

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

    C.snapshot(model,"last_checkpoint.pt",epoch=len(history))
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
