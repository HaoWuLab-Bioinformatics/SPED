"""Matched final fits. This module has no scoring-data adapter."""
import argparse
import copy
import fcntl
import math
import os
import time
import traceback

import numpy as np
import pandas as pd
import torch
from torch import nn

import inputs as I

BATCH = 256


def torch_save(path, data):
    I.atomic(path, lambda h: torch.save(data, h))


def state_dict(model):
    return {k: x.detach().cpu().clone() for k, x in model.state_dict().items()}


def weights_hash(state):
    return I.ahash(np.concatenate([v.numpy().reshape(-1) for v in state.values()]))


def adam(model, lr, graph=False):
    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.0001, betas=(.9,.999), eps=1e-8,
                             fused=True if graph else None, capturable=graph)


class DirectEffect(nn.Module):
    def __init__(self, effects):
        super().__init__()
        self.effect = nn.Parameter(effects.detach().clone())


def effects(model):
    return model.effect if isinstance(model, DirectEffect) else model.decoder(model.embedding.weight)


def prediction(effect, ref, a, b, d):
    first = effect[a]
    second = effect[b] * d.reshape(-1, 1)
    return (ref + first) + second


def condition_indices(design):
    used = [np.repeat(np.arange(len(row)), row.astype("int64")) for row in design]
    I.need(all(len(x) in (1,2) for x in used), "Non-single/double condition")
    return np.array([[v[0], v[-1], len(v) == 2] for v in used], dtype=np.int64)


def batch_plan(n, is_double, seed, epochs=50):
    """Make one shared order. Swap one row to fill each single-only batch."""
    rng = torch.Generator(device="cpu").manual_seed(seed)
    n_batches = math.ceil(n/BATCH)
    starts = np.arange(n_batches) * BATCH
    orders = np.empty((epochs, n), np.int32)
    swaps = []
    original = __import__("hashlib").sha256()
    for ep, target in enumerate(orders, 1):
        perm = torch.randperm(n, generator=rng).numpy()
        original.update(perm.tobytes())
        nd = np.add.reduceat(is_double[perm].astype(int), starts)
        for batch in np.flatnonzero(nd == 0):
            candidates = np.flatnonzero(nd > 1)
            I.need(len(candidates) > 0, "Insufficient double rows to give every batch a double")
            donor = candidates[np.argmin(abs(candidates-batch))]
            left = int(starts[batch])
            pos = np.flatnonzero(is_double[perm[starts[donor]:starts[donor]+BATCH]])[-1]
            right = int(starts[donor] + pos)
            swaps.append(dict(epoch=ep, recipient_batch=int(batch+1), donor_batch=int(donor+1),
                              single_fit_index=int(perm[left]), double_fit_index=int(perm[right])))
            perm[left], perm[right] = perm[right], perm[left]
            nd[batch] += 1
            nd[donor] -= 1
        target[:] = perm
    return orders, swaps, original.hexdigest()


def fit_paths(out, fk):
    return out / "folds" / fk


def order_tensors(orders, stage, device):
    n = orders.shape[1]
    padded = np.full((len(orders), math.ceil(n/BATCH)*BATCH), n, dtype=np.int32)
    padded[:, :n] = orders
    return torch.as_tensor(padded.reshape(-1,BATCH), device=device)


def setup_fold(dataset, fold, data, directory, device):
    """Persist cell and condition plans, then build independent equal states."""
    des = I.design(data["cond_labels"], data["targets"])
    cond = condition_indices(des)
    cell = cond[data["cell_condition"]]
    is_double = cell[:,2].astype(bool)
    orders, swaps, orig_hash = batch_plan(len(cell), is_double, fold["batch_seed"])
    for ep in orders:
        I.need(np.all(np.add.reduceat(is_double[ep].astype(int), np.arange(0,len(ep),BATCH)) > 0), "Single-only update")
    I.save(directory/"batch_indices.npz", order=orders, fit_source_ids=data["ids"], condition=data["cell_condition"],
           batch_starts=np.arange(0, orders.shape[1], BATCH))
    I.tsv(directory/"batch_swaps.tsv", pd.DataFrame(swaps, columns=["epoch","recipient_batch","donor_batch","single_fit_index","double_fit_index"]))
    def filtered_hash(flag):
        h = __import__("hashlib").sha256()
        for ep in orders:
            for start in range(0, len(ep), BATCH):
                b = ep[start:start+BATCH]
                b = b[flag[b]]
                h.update(np.asarray([len(b)],dtype="int32").tobytes())
                h.update(b.tobytes())
        return h.hexdigest()
    counts = dict(original_order_sha256=orig_hash, actual_order_sha256=I.ahash(orders),
                  double_batch_order_with_boundaries_sha256=filtered_hash(is_double),
                  single_batch_order_with_boundaries_sha256=filtered_hash(~is_double),
                  batches_per_epoch=math.ceil(len(cell)/BATCH), repaired_batches=len(swaps),
                  min_double_rows_per_batch=int(min(np.add.reduceat(is_double[e].astype(int),
                                                 np.arange(0, len(e), BATCH)).min() for e in orders)))
    I.dump(directory/"batch_plan.json", counts)
    table = pd.DataFrame(dict(construct=data["cond_names"], pair=data["cond_labels"], family=np.where(data["single"],"single","double"),
                              n_cells=data["n_cells"], weighting_cell_count=data["effective_count"],
                              constructs_in_unit=data["share"], weight=data["weights"]))
    I.tsv(directory/"condition_weights.tsv", table)
    I.save(directory/"fitting_conditions.npz", design=des, means=data["means"], genes=data["genes"],
           reference=data["ref"], constructs=data["cond_names"], labels=data["cond_labels"],
           targets=data["targets"], weights=data["weights"], single=data["single"])
    cov = {g: sum(g in I.tokens(p) for p in fold["outer_train"]) for g in data["targets"]}
    I.tsv(directory/"target_coverage.tsv", [dict(target=g,n_training_doubles=v) for g,v in cov.items()])
    I.tsv(directory/"seen_assignments.tsv", [dict(pair=p,seen_count=sum(cov[g]>0 for g in I.tokens(p))) for p in fold["outer_test"]])

    torch.manual_seed(fold["init_seed"])
    foundation = I.sped_architecture(dataset)(len(data["targets"])).to(device)
    initial = state_dict(foundation)
    hash0 = weights_hash(initial)
    I.need(hash0 == I.historical_init(dataset, directory.name), "SPED initial tensor hash differs from main experiment")
    with torch.no_grad():
        effect0 = effects(foundation).detach().clone()
    models = {m: copy.deepcopy(foundation) if m.startswith("SPED") else DirectEffect(effect0) for m in I.ARMS}
    I.need(all(torch.equal(v, models["SPED_double_only"].state_dict()[k])
               for k,v in models["SPED_single_double"].state_dict().items()), "SPED initial state not elementwise equal")
    I.need(torch.equal(models["DirectEffect_single_double"].effect, models["DirectEffect_double_only"].effect),
           "DirectEffect initial state not elementwise equal")
    pred_design = I.design(list(data["targets"]) + sorted(set(fold["outer_train"]) | set(fold["outer_test"])), data["targets"])
    a,b,d = torch.as_tensor(condition_indices(pred_design), device=device).T.contiguous()
    ref = torch.as_tensor(data["ref"].astype("float32"), device=device)
    predictions = {}
    rows = []
    with torch.no_grad():
        base = prediction(effect0, ref, a,b,d)
        for name, model in models.items():
            value = prediction(effects(model), ref, a,b,d)
            I.need(torch.equal(value, base), "Initial predictions differ")
            state = state_dict(model)
            rows.append(dict(method=name, init_seed=fold["init_seed"], state_sha256=weights_hash(state),
                             source_SPED_state_match=(weights_hash(state)==hash0 if name.startswith("SPED") else None),
                             single_prediction_max_diff=0., double_prediction_max_diff=0.,
                             prediction_sha256=I.ahash(value.cpu().numpy()), elementwise_equal_with_sibling=True,
                             n_parameters=sum(p.numel() for p in model.parameters())))
            predictions[name] = value.cpu().numpy()
    torch_save(directory/"initial_SPED.pt", initial)
    torch_save(directory/"initial_DirectEffect.pt", state_dict(models["DirectEffect_single_double"]))
    I.save(directory/"initial_predictions.npz", design=pred_design, **predictions)
    I.tsv(directory/"initialization_audit.tsv", rows)

    train_cell = torch.as_tensor(np.r_[cell, np.zeros((1,3), dtype="int64")].T.copy(), device=device)
    cell_expr = torch.empty((len(cell)+1, 2000), device=device, dtype=torch.float32)
    cell_expr[:-1].copy_(torch.from_numpy(data["cells"]))
    cell_expr[-1].zero_()
    pack = dict(orders=order_tensors(orders, 1, device), cell_indices=train_cell, cell_y=cell_expr,
                cond=torch.as_tensor(cond.T.copy(), device=device),
                means=torch.as_tensor(data["means"].astype("float32"), device=device),
                weights=torch.as_tensor(data["weights"].astype("float32"), device=device), ref=ref,
                uncovered=torch.as_tensor([cov[g]==0 for g in data["targets"]],device=device).reshape(-1,1),
                n=len(cell), n_uncovered=sum(v==0 for v in cov.values()), **counts)
    return models, pack


def grad_measurements(model, uncovered, audit_uncovered):
    norms = torch._foreach_norm([p.grad for p in model.parameters()])
    grad_norm = torch.linalg.vector_norm(torch.stack(norms))
    if not audit_uncovered:
        return grad_norm, grad_norm.new_zeros(())
    row = model.effect if isinstance(model, DirectEffect) else model.embedding.weight
    return grad_norm, (row.grad.abs()*uncovered).amax()


def stage1(model, pack, use_single, device, stage1_lrs):
    """Capture exactly one AdamW update and replay the pre-generated batches."""
    using_cuda = device.type == "cuda"
    optimizer = adam(model, stage1_lrs[0], using_cuda)
    orders, cell, y = pack["orders"], pack["cell_indices"], pack["cell_y"]
    logger = torch.zeros((len(orders), 5), dtype=torch.float32, device=device)
    cursor = torch.zeros((1,), dtype=torch.int64, device=device)
    audit = not use_single and pack["n_uncovered"] > 0

    def step():
        ix = orders.index_select(0,cursor).reshape(-1).long()
        a, b, d = cell.index_select(1, ix)
        rows = ix < pack["n"]
        md = d.float()
        ms = (rows & (d==0)).float()
        n_d, n_s = md.sum(), ms.sum()
        optimizer.zero_grad(set_to_none=True)
        pred = prediction(effects(model), pack["ref"], a,b,d)
        target = y.index_select(0, ix)
        if not use_single:
            # Single and padding rows have zero response gradient, including when computing diagnostic MSE.
            pred = torch.where(d[:,None].bool(), pred, pred.detach())
        mse = (pred-target).square().mean(1)
        ld = (mse*md).sum()/n_d
        ls = (mse*ms).sum()/n_s.clamp_min(1)
        loss = ld + ls if use_single else ld
        loss.backward()
        g, zero = grad_measurements(model, pack["uncovered"], audit)
        optimizer.step()
        stats = torch.stack((ld.detach(),ls.detach(),g.detach(),zero.detach(),(n_s>0).float()))
        logger.index_copy_(0, cursor, stats[None])
        cursor.add_(1)

    if using_cuda:
        initial = state_dict(model)
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            step()
            step()
        torch.cuda.current_stream(device).wait_stream(stream)
        model.load_state_dict(initial)
        for state in optimizer.state.values():
            for v in state.values():
                v.zero_()
        cursor.zero_()
        optimizer.zero_grad(set_to_none=True)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            step()
        update = graph.replay
    else:
        update = step
    steps = pack["batches_per_epoch"]
    history = []
    for epoch, lr in enumerate(stage1_lrs, 1):
        I.need(lr == stage1_lrs[0], "Stage 1 graph assumes frozen constant LR")
        t0 = time.monotonic()
        for _ in range(steps):
            update()
        arr = logger[(epoch-1)*steps:epoch*steps].cpu().numpy()
        I.need(np.isfinite(arr).all(), "Nonfinite stages or gradients")
        I.need(arr[:,3].max() == 0., "Uncovered target has a response gradient")
        d_mean = float(arr[:,0].mean(dtype=np.float64))
        s_mean = float(arr[:,1].sum(dtype=np.float64)/max(1.,arr[:,4].sum()))
        history.append(dict(stage="stage1_cell", stage_step=epoch, lr=lr, optimizer_steps=steps,
                            train_loss=d_mean+int(use_single)*float(arr[:,1].mean(dtype=np.float64)),
                            train_double_loss=d_mean, train_single_loss=s_mean,
                            single_loss_applied=int(use_single), single_loss_diagnostic_only=not use_single,
                            grad_norm_mean=float(arr[:,2].mean(dtype=np.float64)), grad_norm_max=float(arr[:,2].max()),
                            uncovered_response_grad_abs_max=float(arr[:,3].max()), seconds=time.monotonic()-t0))
    I.need(int(cursor.item()) == len(orders), "Incorrect update count")
    model.zero_grad(set_to_none=True)
    return history


def stage2_losses(model, pack, use_single):
    a,b,d = pack["cond"]
    pred = prediction(effects(model),pack["ref"],a,b,d)
    if not use_single:
        pred = torch.where(d[:,None].bool(),pred,pred.detach())
    mse = (pred-pack["means"]).square().mean(1)*pack["weights"]
    return (mse*(1-d)).sum(), (mse*d).sum()


def stage2(model, pack, use_single, lrs):
    optimizer = adam(model, .0001)
    history = []
    audit = not use_single and pack["n_uncovered"] > 0
    for step, lr in enumerate(lrs,1):
        t0 = time.monotonic()
        optimizer.param_groups[0]["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        ls, ld = stage2_losses(model,pack,use_single)
        loss = ld + ls if use_single else ld
        loss.backward()
        g, zero = grad_measurements(model,pack["uncovered"],audit)
        observed = torch.stack((loss.detach(),ld.detach(),ls.detach(),g.detach(),zero.detach())).cpu().numpy()
        I.need(np.isfinite(observed).all() and observed[4] == 0., "Nonfinite or nonzero uncovered gradient in stage 2")
        optimizer.step()
        history.append(dict(stage="stage2_s2a_sqrtw", stage_step=step, lr=lr, optimizer_steps=1,
                            train_loss=float(observed[0]), train_double_loss=float(observed[1]), train_single_loss=float(observed[2]),
                            single_loss_applied=int(use_single),single_loss_diagnostic_only=not use_single,
                            grad_norm_mean=float(observed[3]),grad_norm_max=float(observed[3]),
                            uncovered_response_grad_abs_max=float(observed[4]),seconds=time.monotonic()-t0))
    return history


def weights_objective(X, Y, weight, v):
    return float((weight * np.square(X @ v-Y).mean(1)).sum())


def references(dataset, data, test, directory):
    design = I.design(data["cond_labels"],data["targets"])
    x_test = I.design(test["pairs"],data["targets"])
    means = data["means"]
    Y = means.astype("float32").astype("float64") - data["ref"].astype("float32").astype("float64")
    weights = data["weights"].astype("float32").astype("float64")
    out = {}
    diagnostics = []
    for name in ("WOLS_single_double", "WOLS_double_only"):
        mask = np.ones(len(design),bool) if name == "WOLS_single_double" else ~data["single"]
        X, y, w = design[mask], Y[mask], weights[mask]
        sw = np.sqrt(w[:,None])
        tol = float(np.finfo("float64").eps*max(X.shape))
        solution, residuals, rank, singular = np.linalg.lstsq(X*sw, y*sw, rcond=tol)
        objective = weights_objective(X,y,w,solution)
        base = directory/name
        base.mkdir(exist_ok=True)
        I.save(base/"solution.npz", values=solution, singular_values=singular, lapack_residuals=residuals, mask=mask)
        out[name] = data["ref"].astype("float32").astype("float64") + x_test @ solution
        diagnostics.append(dict(method=name, n_rows=len(X), n_cols=X.shape[1], rank=int(rank),
                                nullity=X.shape[1]-rank, rcond=tol, singular_cutoff=tol*singular[0],
                                singular_values=__import__("json").dumps(singular.tolist()),
                                residual_weighted_frobenius=float(np.sqrt(objective*Y.shape[1])),
                                normal_equation_max_residual=float(abs((X*sw).T@((X@solution-y)*sw)).max()),
                                weighted_MSE=objective))
    single = {p.replace("+ctrl",""):v for p,v in zip(data["cond_labels"][data["single"]],means[data["single"]].astype("float64"))}
    empirical = np.asarray([sum(single[g] for g in I.tokens(p)) - data["ref"] for p in test["pairs"]])
    out["Empirical_Additive"] = empirical
    for name, pred in out.items():
        base = directory/name
        base.mkdir(exist_ok=True)
        I.save(base/"predictions.npz", pairs=test["pairs"], constructs=test["constructs"],
               genes=data["genes"], reference=data["ref"], y_pred=pred)
    I.tsv(directory/"linear_solver_diagnostics.tsv", diagnostics)
    return {r["method"]:r["weighted_MSE"] for r in diagnostics}


def completed(task, spec):
    marker = task/"complete.json"
    if not marker.exists():
        return False
    done = I.js(marker)
    I.need(done["protocol_sha256"] == spec and all(I.sha(task/f)==h for f,h in done["sha256"].items()),
           f"{task}: resume hash differs")
    return True


def fit_fold(dataset, fk, device, selected):
    t0 = time.monotonic()
    out = I.output(dataset)
    protocol_sha = I.sha(out/"protocol.json")
    split = I.js(out/"splits/fold_inputs.json")[fk]
    schedule = I.js(out/"splits/schedule_manifest.json")[fk]
    directory = fit_paths(out,fk)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory/"active.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if all(completed(directory/name,protocol_sha) for name in selected) and (directory/"linear_solver_diagnostics.tsv").exists():
            print(dataset,fk,"VERIFIED_SKIP", flush=True)
            return
        data = I.fit_input(dataset,fk,split,with_cells=True)
        I.need(I.ahash(data["genes"]) == split["genes_sha256"] and I.ahash(data["ref"]) == split["reference_sha256"], "Frozen axis changed")
        test = I.prediction_meta(dataset,fk,split)
        models, pack = setup_fold(dataset,split,data,directory,device)
        wols = references(dataset,data,test,directory)
        a,b,d = torch.as_tensor(condition_indices(I.design(test["pairs"],data["targets"])),device=device).T.contiguous()
        print(dataset,fk,"READY",len(data["cells"]),pack["batches_per_epoch"],"swaps",pack["repaired_batches"],flush=True)
        for name in selected:
            model = models[name]
            arm = directory/name
            arm.mkdir(exist_ok=True)
            if completed(arm,protocol_sha):
                continue
            lambda_s = I.ARMS[name]
            model.train()
            started = time.monotonic()
            I.dump(arm/"status.json",dict(state="RUNNING",pid=os.getpid(),device=str(device),started_unix=time.time()))
            try:
                history = stage1(model,pack,lambda_s,device,schedule["stage1_lrs"])
                I.tsv(arm/"stage1_history.tsv", history)
                print(dataset,fk,name,"STAGE1",round(time.monotonic()-started,2),"s",flush=True)
                history2 = stage2(model,pack,lambda_s,schedule["stage2_lrs_replayed"])
                I.tsv(arm/"stage2_history.tsv", pd.DataFrame(history2,columns=list(history[0])))
                state = state_dict(model)
                steps2 = len(history2)
                with torch.no_grad():
                    ls, ld = (float(x) for x in stage2_losses(model,pack,lambda_s))
                ref_id = "WOLS_single_double" if lambda_s else "WOLS_double_only"
                loss = ld+lambda_s*ls
                gap = loss-wols[ref_id]
                trace = history2 if steps2 >= 5 else history
                tail = float(trace[-5]["train_loss"]-trace[-1]["train_loss"])
                warn = name.startswith("DirectEffect") and (tail>max(1e-6,.001*trace[-5]["train_loss"]) or
                                                               gap>max(1e-5,.05*wols[ref_id]))
                ck = dict(state=state, method=name, lambda_single=lambda_s, repeat=split["repeat"], fold=split["fold"],
                          genes=data["genes"], targets=data["targets"], reference=data["ref"], schedule=schedule)
                torch_save(arm/"checkpoint.pt",ck)
                with torch.no_grad():
                    values=prediction(effects(model),pack["ref"],a,b,d).cpu().numpy()
                I.need(np.isfinite(values).all(), "Nonfinite predictions")
                I.save(arm/"predictions.npz",pairs=test["pairs"],constructs=test["constructs"],genes=data["genes"],
                       reference=data["ref"],y_pred=values)
                final = dict(state="COMPLETE", method=name, device=str(device), lambda_single=lambda_s,
                             stage1_optimizer_steps=pack["batches_per_epoch"]*50, stage2_optimizer_steps=steps2,
                             stage1_seconds=sum(x["seconds"] for x in history),
                             stage2_seconds=sum(x["seconds"] for x in history2),
                             total_seconds=time.monotonic()-started,
                             n_uncovered=pack["n_uncovered"], stage1_uncovered_gradient=max(x["uncovered_response_grad_abs_max"] for x in history),
                             stage2_uncovered_gradient=max((x["uncovered_response_grad_abs_max"] for x in history2), default=0.),
                             final_fit_single_MSE=ls, final_fit_double_MSE=ld, final_weighted_objective=loss,
                             WOLS_comparison_objective=wols[ref_id], weighted_objective_minus_WOLS=gap,
                             tail_loss_drop=tail, optimization_status="OPTIMIZATION_WARNING" if warn else "OK",
                             double_batch_sha256=pack["double_batch_order_with_boundaries_sha256"],
                             single_batch_sha256=pack["single_batch_order_with_boundaries_sha256"])
                I.dump(arm/"status.json",final)
                files=("checkpoint.pt","predictions.npz","stage1_history.tsv","stage2_history.tsv","status.json")
                I.dump(arm/"complete.json",dict(protocol_sha256=protocol_sha, sha256={f:I.sha(arm/f) for f in files}, ended_unix=time.time()))
                print(dataset,fk,name,"COMPLETE",round(final["total_seconds"],2),"s",flush=True)
                model.zero_grad(set_to_none=True)
            except Exception:
                I.dump(arm/"status.json",dict(state="FAILED",error=traceback.format_exc()))
                traceback.print_exc()
        print(dataset,fk,"FOLD_DONE",round(time.monotonic()-t0,2),"s",flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dataset", choices=I.SOURCE)
    p.add_argument("action", choices=("fit",))
    p.add_argument("--folds", default="all", help="all or comma-separated frozen fold IDs")
    p.add_argument("--arms", default="all", help="all or comma-separated fitting arms")
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    torch.set_num_threads(int(os.environ.get("ABLATION_TORCH_THREADS","1")))
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(a.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    chosen = tuple(I.ARMS) if a.arms == "all" else a.arms.split(",")
    I.need(set(chosen)<=I.ARMS.keys(),"Unknown arm")
    folds = I.FOLDS if a.folds == "all" else a.folds.split(",")
    failed = []
    for fk in folds:
        try:
            fit_fold(a.dataset,fk,device,chosen)
        except BlockingIOError:
            print(a.dataset,fk,"LOCKED_SKIP",flush=True)
        except Exception:
            directory = fit_paths(I.output(a.dataset),fk)
            directory.mkdir(parents=True,exist_ok=True)
            I.dump(directory/"failure.json",dict(error=traceback.format_exc(), at_unix=time.time()))
            traceback.print_exc()
        directory = fit_paths(I.output(a.dataset),fk)
        if any(not (directory/m/"complete.json").exists() for m in chosen):
            failed.append(fk)
    if failed:
        raise SystemExit(f"Incomplete requested folds: {failed}")


if __name__ == "__main__":
    main()
