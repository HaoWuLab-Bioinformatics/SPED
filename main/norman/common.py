"""Shared utilities, constants, seeds, and frozen unified 6-metric scorer for revision_norman_main_cv_v2."""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

OUT = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[2]
ORIG_CV = ROOT / "inputs/norman"
PILOT_DIR = ROOT / "src/norman"
GEARS_VAL_DIR = OUT

import sys
MAIN_PY = Path(sys.executable)
GEARS_PY = MAIN_PY

METHODS = [
    "SPED",
    "SPED_I",
    "Compositional",
    "CPA_style",
    "GEARS",
    "Empirical_Additive",
    "OLS",
    "Ridge",
    "Global_Mean",
]
NEURAL_METHODS = ["SPED", "SPED_I", "Compositional", "CPA_style", "GEARS"]
NON_NEURAL_METHODS = ["Empirical_Additive", "OLS", "Ridge", "Global_Mean"]

METHOD_DISPLAY = {
    "SPED": "SPED",
    "SPED_I": "SPED_I",
    "Compositional": "Compositional",
    "CPA_style": "CPA-style (BN-calibrated)",
    "GEARS": "GEARS (official 0.1.1 arch + unified protocol)",
    "Empirical_Additive": "Empirical Additive",
    "OLS": "OLS",
    "Ridge": "Ridge (alpha=1.0)",
    "Global_Mean": "Global Mean",
}

ALL_FOLDS = [(r, f) for r in range(1, 5) for f in range(1, 6)]
METRICS = [
    "MAE",
    "RMSE",
    "Pearson_delta",
    "WMSE",
    "Top20_Pearson_delta",
    "Top20_recall",
]
HIGHER_BETTER = {"Pearson_delta", "Top20_Pearson_delta", "Top20_recall"}
TIE_TOL = 1e-6
BOOTSTRAP_SEED = 6101
N_BOOTSTRAP = 10000


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_array(arr: np.ndarray) -> str:
    a = np.ascontiguousarray(arr)
    return hashlib.sha256(a.dtype.str.encode() + str(a.shape).encode() + a.tobytes()).hexdigest()


def sha256_state(sd: dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for k in sorted(sd.keys()):
        h.update(k.encode("utf-8"))
        h.update(sd[k].detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def dump_json(path: Path, obj: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str) + "\n")
    tmp.replace(path)


def load_json(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def save_tsv(path: Path, rows: list[dict] | pd.DataFrame) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, sep="\t", index=False, na_rep="NA")
    tmp.replace(path)


def load_npz(path: Path, keys: list[str] | None = None) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=True) as z:
        return {k: z[k] for k in (z.files if keys is None else keys)}


def fold_id(r: int, f: int) -> str:
    return f"r{r}_f{f}"


def init_seed_for(r: int, f: int) -> int:
    return 3100 + 5 * (r - 1) + f


def batch_seed_for(r: int, f: int) -> int:
    return 4100 + 5 * (r - 1) + f


def inner_seed_for(r: int, f: int) -> int:
    return 9000 + 100 * r + f


def task_dir(method: str, r: int, f: int) -> Path:
    return OUT / "tasks" / method / fold_id(r, f)


def set_deterministic(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


def canonical_condition(name: str) -> str:
    parts = str(name).split("+")
    genes = sorted(p for p in parts if p != "ctrl")
    if len(genes) == 2:
        return "+".join(genes)
    if len(genes) == 1:
        return genes[0] + "+ctrl"
    return "ctrl"


def design_for(names: list[str], pert: list[str]) -> np.ndarray:
    p2i = {g: i for i, g in enumerate(pert)}
    out = np.zeros((len(names), len(pert)), dtype=np.float32)
    for i, c in enumerate(names):
        for g in str(c).split("+"):
            if g != "ctrl":
                out[i, p2i[g]] += 1.0
    return out


def parse_condition_ids(names: list[str], pert: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (g1, g2_with_ctrl_placeholder, type_id): single->g2=len(pert), type=0; double->type=1."""
    p2i = {g: i for i, g in enumerate(pert)}
    n_pert = len(pert)
    n = len(names)
    g1 = np.zeros(n, dtype=np.int64)
    g2 = np.full(n, n_pert, dtype=np.int64)
    tid = np.zeros(n, dtype=np.int64)
    for i, c in enumerate(names):
        genes = [g for g in str(c).split("+") if g != "ctrl"]
        if len(genes) == 1:
            g1[i] = p2i[genes[0]]
            g2[i] = n_pert
            tid[i] = 0
        elif len(genes) == 2:
            g1[i] = p2i[genes[0]]
            g2[i] = p2i[genes[1]]
            tid[i] = 1
        else:
            raise ValueError(f"Unexpected non-pert condition: {c}")
    return g1, g2, tid


# ── Unified Independent 6-Metric Scorer (float64, deterministic Top-20 tie-break) ──

def safe_pearson(a: np.ndarray, b: np.ndarray) -> tuple[float, str]:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        return float("nan"), "nonfinite_vector"
    if np.ptp(a) == 0.0:
        return float("nan"), "constant_truth_vector"
    if np.ptp(b) == 0.0:
        return float("nan"), "constant_prediction_vector"
    ac = a - a.mean()
    bc = b - b.mean()
    den = float(np.linalg.norm(ac) * np.linalg.norm(bc))
    if den == 0.0:
        return float("nan"), "numerically_zero_centered_norm"
    return float(np.clip(np.dot(ac, bc) / den, -1.0, 1.0)), ""


def top20_indices(delta: np.ndarray, genes: np.ndarray | list[str]) -> np.ndarray:
    """Select Top-20 by descending |delta|; deterministic tie-break by Ensembl gene ID ascending."""
    g_arr = np.asarray(genes, dtype=str)
    check(len(delta) >= 20 and len(set(g_arr.tolist())) == len(g_arr), "Invalid gene vector for Top-20")
    return np.lexsort((g_arr, -np.abs(np.asarray(delta, dtype=np.float64))))[:20]


def score_condition(
    truth: np.ndarray,
    pred: np.ndarray,
    reference: np.ndarray,
    genes: np.ndarray | list[str],
) -> dict:
    """Compute all 6 pre-specified metrics in float64 for one condition mean vector."""
    t = np.asarray(truth, dtype=np.float64)
    p = np.asarray(pred, dtype=np.float64)
    r = np.asarray(reference, dtype=np.float64)
    err = p - t
    dt = t - r
    dp = p - r
    w = np.abs(dt)
    wsum = float(w.sum())
    it = top20_indices(dt, genes)
    ip = top20_indices(dp, genes)
    rho, rho_reason = safe_pearson(dt, dp)
    trho, trho_reason = safe_pearson(dt[it], dp[it])
    return dict(
        MAE=float(np.abs(err).mean()),
        RMSE=float(np.sqrt(np.mean(err * err))),
        Pearson_delta=rho,
        WMSE=float(np.sum((err * err) * w) / wsum) if wsum > 0.0 else float("nan"),
        Top20_Pearson_delta=trho,
        Top20_recall=float(len(set(it.tolist()) & set(ip.tolist())) / 20.0),
        Pearson_delta_na_reason=rho_reason,
        Top20_Pearson_delta_na_reason=trho_reason,
        WMSE_na_reason="" if wsum > 0.0 else "zero_sum_abs_delta",
    )


def eval_condition_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    reference: np.ndarray,
    genes: np.ndarray | list[str],
) -> dict[str, float]:
    """Equal-weight condition average of MAE, RMSE, Pearson_delta, WMSE for inner validation."""
    maes, rmses, pears, wmses = [], [], [], []
    for i in range(len(y_true)):
        sc = score_condition(y_true[i], y_pred[i], reference, genes)
        maes.append(sc["MAE"])
        rmses.append(sc["RMSE"])
        if not math.isnan(sc["Pearson_delta"]):
            pears.append(sc["Pearson_delta"])
        if not math.isnan(sc["WMSE"]):
            wmses.append(sc["WMSE"])
    return dict(
        val_MAE=float(np.mean(maes)),
        val_RMSE=float(np.mean(rmses)),
        val_Pearson_delta=float(np.mean(pears)) if pears else float("nan"),
        val_WMSE=float(np.mean(wmses)) if wmses else float("nan"),
        val_Pearson_valid=len(pears),
    )


def compute_cap_warning(
    val_maes: list[float],
    best_epoch: int,
    last_epoch: int,
    max_epochs: int,
    near_cap_margin: int = 10,
) -> tuple[bool, list[str]]:
    """Flag CAP_WARNING if cap reached, best epoch near cap, or tail still effectively improving."""
    reasons = []
    if last_epoch >= max_epochs:
        reasons.append(f"hit_max_cap({last_epoch}/{max_epochs})")
    if best_epoch >= max_epochs - near_cap_margin:
        reasons.append(f"best_near_cap({best_epoch}/{max_epochs})")
    if len(val_maes) >= 5:
        tail = val_maes[-5:]
        drop = tail[0] - tail[-1]
        thresh = max(1e-6, 1e-4 * tail[0])
        slope = float(np.polyfit(np.arange(5, dtype=np.float64), np.asarray(tail, dtype=np.float64), 1)[0])
        if slope < 0.0 and drop > thresh:
            reasons.append(f"tail_still_improving(drop={drop:.2e},slope={slope:.2e})")
    return bool(reasons), reasons


def task_is_complete(tdir: Path) -> bool:
    cp = tdir / "complete.json"
    if not cp.exists():
        return False
    try:
        v = load_json(cp)
        if not v.get("passed", False):
            return False
        for rel, h in v.get("artifact_sha256", {}).items():
            p = tdir / rel
            if not p.exists() or sha256_file(p) != h:
                return False
        return True
    except Exception:
        return False


def mark_complete(tdir: Path, files: list[str], **extra) -> None:
    arts = {}
    for rel in files:
        p = tdir / rel
        check(p.exists(), f"Missing artifact for completion: {p}")
        arts[rel] = sha256_file(p)
    dump_json(tdir / "complete.json", dict(passed=True, completed_at=now_utc(), artifact_sha256=arts, **extra))


def get_fold_split(r: int, f: int) -> dict:
    sf = pd.read_csv(ROOT / "main/norman/splits/split_manifest.tsv", sep="\t")
    g = sf[(sf["repeat"] == r) & (sf["fold"] == f)]
    outer_test = sorted(g[g["assignment"] == "outer_test"]["condition"].astype(str).tolist())
    inner_val = sorted(g[g["assignment"] == "inner_val"]["condition"].astype(str).tolist())
    inner_train = sorted(g[g["assignment"] == "inner_train"]["condition"].astype(str).tolist())
    outer_train = sorted(inner_train + inner_val)
    check(len(outer_train) + len(outer_test) == 128, f"r{r}_f{f}: outer split != 128")
    check(not (set(outer_train) & set(outer_test)), f"r{r}_f{f}: outer overlap")
    check(not (set(inner_train) & set(inner_val)), f"r{r}_f{f}: inner overlap")
    return dict(
        repeat=r,
        fold=f,
        fold_id=fold_id(r, f),
        outer_train=outer_train,
        outer_test=outer_test,
        inner_train=inner_train,
        inner_val=inner_val,
        init_seed=init_seed_for(r, f),
        batch_seed=batch_seed_for(r, f),
        inner_seed=inner_seed_for(r, f),
    )
