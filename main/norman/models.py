"""Frozen neural architectures and BatchNorm calibration for revision_norman_main_cv_v2.

Exact verified implementations reused without architectural search:
  - SPED                        : pilot.SPED(102)
  - SPED_I                      : ppline.interaction_model.InteractionPerturbationModel(102, 2000, 64, 512, 256)
  - Compositional               : ppline.compositional_point_baseline.CompositionalPerturbationMLP(103, 0, 2000, 64, 512, False)
  - CPA_style (BN-calibrated)   : ppline.cpa_standalone.CPAModel(2000, 102, 64, 512, 0.0) + exact train-reference BN buffer calibration
"""
from __future__ import annotations

import copy
import hashlib
import sys
from pathlib import Path

import torch
import torch.nn as nn

import common as C

sys.path.insert(0, str(C.PILOT_DIR))
import sped_definition as pilot  # noqa: E402

sys.path.insert(0, str(C.ROOT / "src/norman"))
from interaction_model import InteractionPerturbationModel  # noqa: E402
from compositional_point_baseline import CompositionalPerturbationMLP  # noqa: E402
from cpa_standalone import CPAModel  # noqa: E402


def parameter_hash(model: nn.Module) -> str:
    return hashlib.sha256(
        b"".join(p.detach().cpu().contiguous().numpy().tobytes() for p in model.parameters())
    ).hexdigest()


def build_sped(n_pert: int, init_seed: int, device: str) -> pilot.SPED:
    C.set_deterministic(init_seed)
    return pilot.SPED(n_pert).to(device)


def build_sped_i_matched(n_pert: int, n_genes: int, init_seed: int, device: str) -> tuple[InteractionPerturbationModel, str]:
    """Create SPED_I with exact bit-for-bit common parameter initialization matching SPED."""
    C.set_deterministic(init_seed)
    base = pilot.SPED(n_pert)
    C.set_deterministic(init_seed)
    model = InteractionPerturbationModel(n_pert, n_genes, emb_dim=64, effect_hidden=512, interaction_hidden=256)
    model.gene_emb.load_state_dict(base.embedding.state_dict())
    model.effect_decoder.load_state_dict(base.decoder.state_dict())
    assert torch.equal(model.gene_emb.weight, base.embedding.weight)
    assert all(torch.equal(x, y) for x, y in zip(model.effect_decoder.parameters(), base.decoder.parameters()))
    common_sha = hashlib.sha256(
        b"".join(p.detach().cpu().contiguous().numpy().tobytes() for m in [model.gene_emb, model.effect_decoder] for p in m.parameters())
    ).hexdigest()
    return model.to(device), common_sha


def common_param_sha(model: nn.Module, method: str) -> str:
    mods = (model.embedding, model.decoder) if method == "SPED" else (model.gene_emb, model.effect_decoder)
    return hashlib.sha256(
        b"".join(p.detach().cpu().contiguous().numpy().tobytes() for m in mods for p in m.parameters())
    ).hexdigest()


def build_compositional(n_pert: int, n_genes: int, init_seed: int, device: str) -> CompositionalPerturbationMLP:
    """n_genes_vocab = n_pert + 1 (last index is ctrl placeholder for singles); use_batch=False."""
    C.set_deterministic(init_seed)
    return CompositionalPerturbationMLP(
        n_genes=n_pert + 1,
        n_batches=0,
        out_dim=n_genes,
        emb_dim=64,
        hidden=512,
        use_batch=False,
    ).to(device)


def build_cpa_style(n_pert: int, n_genes: int, init_seed: int, device: str) -> CPAModel:
    C.set_deterministic(init_seed)
    return CPAModel(
        n_genes=n_genes,
        n_perturbations=n_pert,
        latent_dim=64,
        hidden_dim=512,
        dropout=0.0,
    ).to(device)


@torch.no_grad()
def calibrate_cpa_bn(model_fp64: CPAModel, n_ref_rows: int, ref_fp64: torch.Tensor) -> dict:
    """Post-fit BatchNorm buffer calibration on TRAIN reference inputs ONLY (no targets, no test data).

    Reproduces revision_joungzhang_completion/bn_calibration.py sequentially per BatchNorm1d layer.
    """
    before = parameter_hash(model_fp64)
    model_fp64.eval()
    assert all(not isinstance(m, nn.Dropout) or m.p == 0 for m in model_fp64.modules())
    dev = next(model_fp64.parameters()).device
    dummy_g1 = torch.zeros(n_ref_rows, dtype=torch.long, device=dev)
    dummy_g2 = torch.zeros(n_ref_rows, dtype=torch.long, device=dev)
    dummy_k = torch.zeros(n_ref_rows, dtype=torch.long, device=dev)
    ref_in = ref_fp64.to(dev, dtype=torch.float64).unsqueeze(0).expand(n_ref_rows, -1)

    rows = []
    for name, bn in model_fp64.named_modules():
        if not isinstance(bn, nn.BatchNorm1d):
            continue
        captured = []
        hook = bn.register_forward_pre_hook(lambda mod, args: captured.append(args[0].detach().clone()))
        model_fp64(dummy_g1, dummy_g2, dummy_k, ref_in)
        hook.remove()
        x = captured[0]
        mean = x.double().mean(0).to(x.dtype)
        var = x.double().var(0, unbiased=True).to(x.dtype)
        rows.append(
            dict(
                module=name,
                n=int(len(x)),
                old_mean_max_gap=float((bn.running_mean - mean).abs().max().item()),
                old_var_mean=float(bn.running_var.mean().item()),
                empirical_var_max=float(var.max().item()),
            )
        )
        bn.running_mean.copy_(mean)
        bn.running_var.copy_(var)
        bn.num_batches_tracked.fill_(1)

    after = parameter_hash(model_fp64)
    assert before == after, "BN calibration modified learnable parameters!"
    return dict(
        parameter_sha256_before=before,
        parameter_sha256_after=after,
        parameters_unchanged=True,
        no_targets_used=True,
        no_optimizer_updates=True,
        no_test_data_used=True,
        modules=rows,
    )


@torch.no_grad()
def predict_cpa_calibrated(
    model_fp32: CPAModel,
    g1: torch.Tensor,
    g2: torch.Tensor,
    tid: torch.Tensor,
    ref_fp32: torch.Tensor,
    n_ref_rows: int = 256,
) -> tuple[torch.Tensor, dict, dict]:
    """Create calibrated fp64 eval copy (without mutating model_fp32) and return (preds_fp64, cal_audit, cal_state)."""
    dev = next(model_fp32.parameters()).device
    m_cal = copy.deepcopy(model_fp32).double().to(dev)
    cal_audit = calibrate_cpa_bn(m_cal, n_ref_rows=n_ref_rows, ref_fp64=ref_fp32.double())
    m_cal.eval()
    ref_in = ref_fp32.to(dev, dtype=torch.float64).unsqueeze(0).expand(len(g1), -1)
    preds = m_cal(g1.to(dev), g2.to(dev), tid.to(dev), ref_in)
    # Store original fp32 parameter values + calibrated fp64 BN running buffers
    state = {
        k: (v.detach().cpu() if ("running_" in k or "num_batches_tracked" in k) else v.detach().cpu().float())
        for k, v in m_cal.state_dict().items()
    }
    return preds, cal_audit, state
