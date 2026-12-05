"""Run the upstream LA implementation against the bound Norman manifests."""
import argparse
import fcntl
import inspect
import math
import random
import time
import subprocess
import sys
import traceback
import warnings

import h5py
from omegaconf import OmegaConf
import torch
from perturbench.data.transforms.pipelines import LinearModelPipelineControls
from perturbench.data.types import Batch
from perturbench.modelcore.models.latent_additive import LatentAdditive

from common import *

warnings.filterwarnings("ignore", message=r"You are trying to `self.log\(\)")
CONFIG = read(RUN / "adapter_config.json")
TASKS = read(RUN / "splits/tasks.json")
BI = read(RUN / "main_experiment_binding.json")
ALIGN = load(RUN / "alignment.npz")
CONTROL_ROWS = pd.read_csv(RUN / "splits/control_input_manifest.tsv", sep="\t")
TARGETS = ALIGN["targets"].tolist()
COVARIATES = {"cell_type": [BI["observed_cell_type_metadata"]]}
DEVICE = torch.device("cuda:0")
PRECISION = None
BATCH_SIZE = CONFIG["official_batch_size"]


def state_sha(state):
    result = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        result.update(name.encode())
        result.update(tensor.detach().cpu().contiguous().numpy().view(np.uint8))
    return result.hexdigest()


def cpu_state(model):
    return {k: p.detach().to("cpu", copy=True) for k, p in model.state_dict().items()}


def write_checkpoint(path, state, metadata):
    temp = path.with_suffix(".tmp")
    with h5py.File(temp, "w") as archive:
        archive.attrs["metadata"] = json.dumps(metadata)
        for name, tensor in state.items():
            archive.create_dataset(name, data=tensor.numpy(), shuffle=True, compression="gzip", compression_opts=1)
    temp.replace(path)


def read_checkpoint(path):
    with h5py.File(path) as archive:
        state = {k: torch.from_numpy(archive[k][()]) for k in archive}
        meta = json.loads(archive.attrs["metadata"])
    if state_sha(state) != meta["state_sha256"]:
        raise RuntimeError(f"State digest mismatch in {path}")
    return state, meta


def components(name):
    return [g for g in name.split("+") if g != "ctrl"]


def pipeline():
    return LinearModelPipelineControls(perturbation_uniques=TARGETS, covariate_uniques=COVARIATES,
                                       use_perturbation_embedding=False)


def code(names):
    # This is the upstream MultiLabelEncode + ToFloat transform, with fixed ordered classes.
    return pipeline()["perturbations"]([components(name) for name in names]).to(DEVICE)


def make_model(lr, init_seed):
    random.seed(init_seed)
    np.random.seed(init_seed)
    torch.manual_seed(init_seed)
    args = dict(CONFIG["model"], lr=lr)
    model = LatentAdditive(**args, transform=pipeline(), context=dict(
        perturbation_uniques=TARGETS, covariate_uniques=COVARIATES, gene_names=ALIGN["genes"].tolist(),
        perturbation_control_value="control", perturbation_combination_delimiter="+",
        use_perturbation_embedding=False), evaluation=OmegaConf.create({}))
    assert type(model) is LatentAdditive
    assert Path(inspect.getfile(type(model))).is_relative_to(UPSTREAM)
    return model


def load_controls():
    with np.load(CONTROL, allow_pickle=True) as f:
        controls = f["X"].astype(np.float32, copy=False)
        ids = f["cells"].astype(str)
        assert np.array_equal(ids, CONTROL_ROWS.cell_id) and array_sha(ids) == BI["control_cells_sha256"]
    return torch.from_numpy(controls).to(DEVICE)


def data_for(task, *, training_probe=False):
    singles = np.load(DATA / "single_expression.npy", mmap_mode="r")
    sl = np.load(DATA / "single_labels.npy")
    ctrl = load_controls()
    if task["budget"] == "0":
        # This branch never opens a double expression or evaluation truth archive.
        zero = pd.read_csv(RUN / "splits/zero_validation_cells.tsv.gz", sep="\t")
        group = zero[zero.repeat == task["repeat"]].sort_values("single_row")
        assert np.array_equal(group.condition, sl)
        valid = group.assignment.to_numpy() == "validation"
        labels = np.concatenate([np.full(len(ctrl), "ctrl"), sl])
        if training_probe:
            labels = np.concatenate([np.full(len(ctrl), "ctrl"), sl[~valid]])
            fit = np.arange(len(labels))
            full_expr = torch.cat((ctrl, torch.tensor(singles[~valid], device=DEVICE)))
            names, val_truth = [], None
        else:
            val_labels = sl[valid]
            names = sorted(set(val_labels))
            val_truth = np.stack([singles[valid & (sl == name)].mean(0, dtype=np.float64) for name in names])
            fit = np.flatnonzero(np.concatenate([np.ones(len(ctrl), dtype=bool), ~valid]))
            full_expr = torch.cat((ctrl, torch.tensor(singles, device=DEVICE)))
    else:
        fit_names = task["fit_pairs"]
        val_names = task["validation_pairs"]
        allowed = set(fit_names + val_names)
        assert not allowed.intersection(task["predict_pairs"])
        dl = np.load(DATA / "double_labels.npy")
        dx = np.load(DATA / "double_expression.npy", mmap_mode="r")
        allowed_rows = np.flatnonzero(np.isin(dl, list(allowed)))
        dlabels = dl[allowed_rows]
        # Advanced indexing touches only the fold's permitted rows.
        doubles = dx[allowed_rows]
        names = sorted(val_names)
        val_truth = np.stack([doubles[dlabels == name].mean(0, dtype=np.float64) for name in names])
        fit = np.flatnonzero(np.concatenate([np.ones(len(ctrl) + len(sl), dtype=bool), np.isin(dlabels, fit_names)]))
        labels = np.concatenate([np.full(len(ctrl), "ctrl"), sl, dlabels])
        full_expr = torch.cat((ctrl, torch.tensor(singles, device=DEVICE), torch.from_numpy(doubles).to(DEVICE)))
    known_names, codes = np.unique(labels, return_inverse=True)
    x_codes = code(known_names.tolist())[torch.from_numpy(codes).to(DEVICE)]
    limits = torch.stack((full_expr.amin(), full_expr.amax())).tolist()
    assert np.isfinite(limits).all() and limits[0] >= 0 and bool(torch.isfinite(full_expr).all())
    assert len(fit) == len(np.unique(fit))
    assert len(labels) == len(full_expr)
    if task["budget"] == "0":
        assert max(len(components(x)) for x in known_names) <= 1
    else:
        assert set(labels[fit]).isdisjoint(task["validation_pairs"] + task["predict_pairs"])
        assert set(known_names).isdisjoint(task["predict_pairs"])
    return full_expr, x_codes, fit, ctrl, names, val_truth, limits


@torch.inference_mode()
def means(model, ctrl, condition_codes, *, max_rows, dtype):
    model.eval()
    outputs = []
    ctrl_chunk = min(len(ctrl), max_rows)
    condition_chunk = max(1, max_rows // ctrl_chunk)
    with torch.autocast("cuda", dtype=dtype, enabled=dtype is not None):
        for conditions in condition_codes.split(condition_chunk):
            acc = torch.zeros((len(conditions), 2000), dtype=torch.float64, device=DEVICE)
            for controls in ctrl.split(ctrl_chunk):
                batch = Batch(gene_expression=controls.repeat(len(conditions), 1),
                              perturbations=conditions.repeat_interleave(len(controls), dim=0), covariates={})
                pred = model.predict(batch)
                acc += pred.reshape(len(conditions), len(controls), -1).sum(dim=1, dtype=torch.float64)
            outputs.append(acc / len(ctrl))
    return torch.cat(outputs, dim=0)


def fit_epoch(model, optimizer, scaler, expr, codes, rows, controls, seed, epoch):
    model.train()
    torch.cuda.manual_seed(10_000_000 + 1000 * seed + epoch)
    shuffle = np.random.default_rng(np.random.SeedSequence([seed, epoch, 0])).permutation(rows)
    assigned = np.random.default_rng(np.random.SeedSequence([seed, epoch, 1])).integers(len(controls), size=len(rows))
    torch_rows = torch.from_numpy(shuffle).to(DEVICE)
    torch_assigned = torch.from_numpy(assigned).to(DEVICE)
    loss_sum = torch.zeros((), device=DEVICE, dtype=torch.float64)
    for chosen, controls_idx in zip(torch_rows.split(BATCH_SIZE), torch_assigned.split(BATCH_SIZE), strict=True):
        batch = Batch(gene_expression=expr[chosen], perturbations=codes[chosen], covariates={},
                      controls=controls[controls_idx])
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=PRECISION, enabled=PRECISION is not None):
            loss = model.training_step(batch, 0)
        if scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        loss_sum += loss.detach().double() * len(chosen)
    return float(loss_sum.item() / len(rows))


def run_stage(folder, task, data, candidate, *, epochs, do_validate, probe=False):
    folder.mkdir(parents=True, exist_ok=True)
    expr, x_codes, fit_rows, ctrl, names, truth, limits = data
    lr = candidate["lr"]
    model = make_model(lr, task["init_seed"])
    initial = state_sha(model.state_dict())
    model.to(DEVICE)
    optimizer = model.configure_optimizers()["optimizer"]
    scaler = torch.amp.GradScaler("cuda", enabled=PRECISION == torch.float16)
    running = dict(steps=0)

    def count_step(optimizer, args, kwargs):
        running["steps"] += 1

    optimizer.register_step_post_hook(count_step)
    rows = fit_rows if do_validate or probe else np.arange(len(expr))
    if probe:
        rows = np.random.default_rng(16701).choice(rows, min(len(rows), 2 * BATCH_SIZE), replace=False)
    assert rows.size >= 2 and rows.size % BATCH_SIZE != 1, "Untested singleton batch"
    snapshot = folder / "resume.pt"
    start = 0
    history = []
    best_loss = best_eff = float("inf")
    best_epoch = last_eff = -1
    best_state = None
    if snapshot.exists():
        saved = torch.load(snapshot, map_location="cpu", weights_only=True)
        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        start = saved["next_epoch"]
        history = saved["history"]
        best_loss, best_eff, best_epoch, last_eff, best_state = saved["best"]
        running["steps"] = saved["steps"]
        del saved
    if do_validate:
        val_controls = ctrl[torch.from_numpy(CONTROL_ROWS.inner_inference.to_numpy()).to(DEVICE)]
        target_codes = code(names)
        truth = torch.from_numpy(truth).to(DEVICE)
        weights = (truth - torch.from_numpy(ALIGN["reference"]).to(DEVICE)).abs()
        valid_w = weights.sum(dim=1)
        assert bool((valid_w > 0).all())
    for epoch in range(start, epochs):
        started = time.perf_counter()
        steps_before = running["steps"]
        loss = fit_epoch(model, optimizer, scaler, expr, x_codes, rows, ctrl, task["batch_seed"], epoch)
        if not math.isfinite(loss):
            raise FloatingPointError(f"Nonfinite native reconstruction loss epoch {epoch}")
        val_loss = None
        if do_validate:
            prediction = means(model, val_controls, target_codes, max_rows=BATCH_SIZE, dtype=PRECISION)
            val_loss = float((((prediction - truth).square() * weights).sum(dim=1) / valid_w).mean().item())
            if not math.isfinite(val_loss):
                raise FloatingPointError(f"Nonfinite inner WMSE epoch {epoch}")
            if val_loss < best_loss:
                best_loss, best_epoch = val_loss, epoch
                best_state = cpu_state(model)
            if last_eff < 0 or val_loss < best_eff - max(CONFIG["improvement_abs"], CONFIG["improvement_rel"] * abs(best_eff)):
                best_eff, last_eff = val_loss, epoch
        history.append(dict(epoch=epoch, native_train_loss=loss, validation_wmse=val_loss, lr=lr,
                            updates=running["steps"]-steps_before, total_optimizer_steps=running["steps"],
                            skipped_gradscale_batches=math.ceil(len(rows)/BATCH_SIZE)-(running["steps"]-steps_before),
                            seconds=time.perf_counter()-started))
        if probe or (epoch + 1) % 10 == 0:
            print(task["task_id"], candidate["name"], folder.name, history[-1], flush=True)
        stop = (do_validate and epoch + 1 >= CONFIG["min_epochs"] and epoch - last_eff >= CONFIG["patience"])
        if not probe and ((epoch + 1) % CONFIG["resume_every_epochs"] == 0 or stop or epoch + 1 == epochs):
            table(folder / "history.tsv", history)
            if not stop and epoch + 1 < epochs:
                temp = snapshot.with_suffix(".tmp")
                torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
                                next_epoch=epoch+1, history=history, best=(best_loss, best_eff, best_epoch, last_eff, best_state),
                                steps=running["steps"]), temp)
                temp.replace(snapshot)
        if stop:
            break
    warnings_out = []
    if do_validate and len(history) == CONFIG["max_epochs"]:
        warnings_out.append("CAP_WARNING:max_epochs")
    if do_validate and len(history) > 10:
        old_best = min(row["validation_wmse"] for row in history[:-10])
        if old_best - best_loss > max(CONFIG["improvement_abs"], CONFIG["improvement_rel"]*abs(old_best)):
            warnings_out.append("CAP_WARNING:effective_improvement_in_last_10_epochs")
    if sum(h["skipped_gradscale_batches"] for h in history):
        warnings_out.append("FP16_GRADSCALER_SKIPS_RECORDED")
    if running["steps"] == 0:
        raise FloatingPointError("No successful optimizer updates")
    if probe:
        return model, history, initial
    if not do_validate:
        best_state = cpu_state(model)
        best_epoch = len(history) - 1
    metadata = dict(task_id=task["task_id"], candidate=candidate["name"], lr=lr, best_epoch=best_epoch,
                    best_wmse=best_loss if do_validate else None, n_epochs=len(history),
                    fit_cells=len(rows), batches_per_epoch=math.ceil(len(rows) / BATCH_SIZE),
                    optimizer_steps=running["steps"], updates_through_best=history[best_epoch]["total_optimizer_steps"],
                    init_sha256=initial, state_sha256=state_sha(best_state),
                    input_min=limits[0], input_max=limits[1], warnings=warnings_out,
                    optimizer_defaults={k: v for k, v in optimizer.defaults.items()},
                    peak_cuda_mib=round(torch.cuda.max_memory_reserved()/2**20, 2))
    checkpoint = folder / "best.h5"
    write_checkpoint(checkpoint, best_state, metadata)
    metadata["checkpoint_sha256"] = sha(checkpoint)
    metadata["history_sha256"] = sha(folder / "history.tsv")
    dump(folder / "complete.json", metadata)
    snapshot.unlink(missing_ok=True)
    return metadata


def verify_stage(folder):
    metadata = read(folder / "complete.json")
    for file, key in (("best.h5", "checkpoint_sha256"), ("history.tsv", "history_sha256")):
        assert sha(folder / file) == metadata[key], f"{folder}: checksum mismatch in {file}"
    return metadata


def predict(task, folder, selected, ctrl):
    state, meta = read_checkpoint(folder / "refit" / "best.h5")
    model = make_model(selected["lr"], task["init_seed"])
    model.load_state_dict(state, strict=True)
    del state
    model.to(DEVICE).eval()
    before = state_sha(model.state_dict())
    assert before == meta["state_sha256"]
    conditions = task["predict_pairs"]
    code_for_prediction = code(conditions)
    assert bool((code_for_prediction.sum(dim=1) == 2).all())
    prediction = means(model, ctrl, code_for_prediction, max_rows=CONFIG["inference_max_rows"], dtype=None).cpu().numpy()
    assert np.isfinite(prediction).all() and prediction.min() >= 0
    checks = [conditions[0], conditions[-1]]
    reversed_conditions = ["+".join(components(c)[::-1]) for c in checks]
    assert torch.equal(code(checks), code(reversed_conditions))
    replay = means(model, ctrl, code(checks), max_rows=CONFIG["inference_max_rows"], dtype=None).cpu().numpy()
    reversed_rechunked = means(model, ctrl, code(reversed_conditions), max_rows=3001, dtype=None).cpu().numpy()
    expected = prediction[[0, -1]]
    assert np.array_equal(replay, expected)
    chunk_diff = float(np.max(np.abs(replay - reversed_rechunked)))
    assert chunk_diff < 2e-6, chunk_diff
    assert state_sha(model.state_dict()) == before and not model.training
    if not (folder / "predictions.npz").exists():
        temp = folder / "predictions.tmp.npz"
        np.savez_compressed(temp, genes=ALIGN["genes"], conditions=np.asarray(conditions), y_pred=prediction,
                            reference=ALIGN["reference"], c_single=ALIGN["c_single"])
        temp.replace(folder / "predictions.npz")
    else:
        assert np.array_equal(np.load(folder / "predictions.npz")["y_pred"], prediction)
    return dict(prediction_sha256=sha(folder / "predictions.npz"), repeat_inference_exact=True,
                changed_chunk_max_abs=chunk_diff, state_unchanged=True, strict_reload=True,
                targets=len(conditions), control_cell_ids_sha256=BI["control_cells_sha256"],
                control_cells=len(ctrl), model_state_sha256=before)


def probe():
    task = next(t for t in TASKS if t["budget"] == "0")
    data = data_for(task, training_probe=True)
    _, _, _, ctrl, _, _, limits = data
    singles = TARGETS[:2]
    names = ["ctrl", singles[0] + "+ctrl", "+".join(singles), "+".join(singles[::-1])]
    enc = code(names)
    assert enc.sum(dim=1).tolist() == [0, 1, 2, 2]
    assert torch.equal(enc[2], enc[3]) and enc[2, :2].tolist() == [1.0, 1.0]
    torch.cuda.reset_peak_memory_stats()
    candidate = CONFIG["candidates"][0]
    model, history, initial = run_stage(RUN / "probe", task, data, candidate, epochs=4, do_validate=False, probe=True)
    model.eval()
    with torch.inference_mode():
        res = model.predict(Batch(gene_expression=ctrl[:4], perturbations=enc, covariates={}))
    assert res.shape == (4, 2000) and torch.isfinite(res).all() and res.min() >= 0
    a = means(model, ctrl[:20], enc[2].unsqueeze(0), max_rows=10, dtype=None)
    b = means(model, ctrl[:20], enc[3].unsqueeze(0), max_rows=10, dtype=None)
    assert torch.equal(a, b)
    audit = dict(batch_size=BATCH_SIZE, precision=str(PRECISION), gpu=torch.cuda.get_device_name(), history=history,
                  peak_cuda_mib=torch.cuda.max_memory_reserved()/2**20, initial_sha256=initial,
                  parameters=sum(p.numel() for p in model.parameters()), input_limits=limits,
                  actual_output_head=type(model.decoder).__name__, encoded_nonzeros=[0, 1, 2, 2],
                  reversed_equal=True, training_side_only=True, output_min=float(res.min().item()),
                  output_max=float(res.max().item()))
    dump(RUN / "probe.json", audit)
    print(audit, flush=True)


def verify_freeze(check_environment=True):
    assert subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=UPSTREAM, text=True).strip() == COMMIT
    model_file = Path(inspect.getfile(LatentAdditive))
    assert sha(model_file) == "3c12651369b226d4a74bcbd09614af9ceecce18c7a1ab1e7b990b3ddd6d2084b"
    if check_environment:
        from importlib.metadata import version
        versions = read(RUN / "versions.json")
        for package, expected in versions.items():
            assert version(package) == expected, (package, version(package), expected)


def task_run(task):
    folder = RUN / "tasks" / task["task_id"]
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "active.lock", "a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        if (folder / "complete.json").exists():
            assert sha(folder / "predictions.npz") == read(folder / "complete.json")["prediction_sha256"]
            return
        dump(folder / "status.json", dict(status="running", pid=os.getpid(), time=time.time()))
        try:
            data = data_for(task)
            torch.cuda.reset_peak_memory_stats()
            records = []
            for candidate in CONFIG["candidates"]:
                trial = folder / candidate["name"]
                if (trial / "complete.json").exists():
                    metadata = verify_stage(trial)
                else:
                    metadata = run_stage(trial, task, data, candidate, epochs=CONFIG["max_epochs"], do_validate=True)
                records.append(metadata)
            best = min(records, key=lambda r: (r["best_wmse"], r["candidate"] != "official", r["best_epoch"], r["lr"]))
            assert len({r["init_sha256"] for r in records}) == 1
            dump(folder / "selected.json", best)
            refit = folder / "refit"
            if (refit / "complete.json").exists():
                final = verify_stage(refit)
            else:
                final = run_stage(refit, task, data, dict(name=best["candidate"], lr=best["lr"]),
                                  epochs=best["best_epoch"] + 1, do_validate=False)
            assert final["init_sha256"] == best["init_sha256"]
            acceptance = predict(task, folder, best, data[3])
            dump(folder / "complete.json", dict(**acceptance, refit_checkpoint_sha256=final["checkpoint_sha256"],
                 selected=best["candidate"], lr=best["lr"], refit_epochs=final["n_epochs"]))
            dump(folder / "status.json", dict(status="complete", time=time.time()))
        except Exception as exc:
            dump(folder / "status.json", dict(status="failed", time=time.time(), error=str(exc),
                                              traceback=traceback.format_exc()))
            raise


def main():
    global PRECISION, BATCH_SIZE
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["probe", "train", "verify"])
    p.add_argument("--budget", choices=["0", "full", "all"], default="all")
    p.add_argument("--task")
    p.add_argument("--precision", choices=["fp16", "bf16", "fp32"], default="fp16")
    p.add_argument("--batch-size", type=int, default=CONFIG["official_batch_size"])
    args = p.parse_args()
    if args.mode == "verify":
        verify_freeze()
        return
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    assert torch.cuda.is_available()
    if args.mode == "probe":
        BATCH_SIZE, precision = args.batch_size, args.precision
    else:
        verify_freeze()
        protocol = read(RUN / "protocol.json")
        BATCH_SIZE, precision = protocol["batch_size"], protocol["precision"]
    PRECISION = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": None}[precision]
    if args.mode == "probe":
        probe()
        return
    for task in TASKS:
        if args.budget not in ("all", task["budget"]) or (args.task and task["task_id"] != args.task):
            continue
        task_run(task)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
