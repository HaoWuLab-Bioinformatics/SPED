# SPED: Single-Perturbation Effect Decomposition

Official code and reproducibility package for **SPED: Single-Perturbation Effect Decomposition for Data-Efficient Prediction of Unmeasured Double-Gene Combinations** (*Bioinformatics*, 2026).

SPED predicts transcriptional responses to unmeasured double-gene perturbations by decomposing combinatorial effects through a shared decoder trained with direct single-perturbation supervision. This repository provides the model implementations, frozen cross-validation splits, environment specifications, and scripts required to reproduce all benchmark, budget-curve, ablation, and diagnostic analyses reported in the paper on **Norman2019** (K562 CRISPRa) and **Joung–Zhang** (combinatorial TF overexpression).

## Repository Structure

```text
.
├── src/                # Core SPED and standalone baseline model definitions
├── inputs/             # Preprocessing script, frozen gene lists, condition mappings, and field docs
├── environment/        # Exact Python dependency specifications and package source hashes
├── main/               # Full-budget benchmark scripts, configs, and splits (Norman2019, Joung–Zhang, LA)
├── budget/             # Low-budget S2a double-perturbation learning-curve experiments and splits
├── ablation/           # Four-arm matched ablation (SPED vs. DirectEffect, lambda_single in {0, 1})
├── diagnostics/        # Same-fold attribution, target-exclusion, centering, permutation, and split-half calibration
├── verify_splits.py    # Consistency checker for all frozen splits and manifests
├── manifest.tsv        # File inventory with byte sizes and SHA-256 digests
└── SHA256SUMS          # Checksums for verifying repository integrity
```

Run all commands below from the repository root. Scripts write prepared inputs, checkpoints, predictions, and summary TSVs into the corresponding subdirectories. You can verify file integrity at any time with:

```sh
sha256sum -c SHA256SUMS
```

## 1. Environment Setup

The reference experiments were run with **Python 3.10.18** and **PyTorch 2.6.0 (CUDA 12.4)** on NVIDIA A800 GPUs (preprocessing and scoring run on CPU).

- **Core environment** (SPED, SPED_I, Compositional, CPA-style, DirectEffect, OLS/Ridge, diagnostics):
  ```sh
  python -m pip install --index-url https://download.pytorch.org/whl/cu124 torch==2.6.0+cu124
  python -m pip install -r environment/core.txt
  ```
- **GEARS environments**: Install GEARS in separate environments using `environment/gears-norman.txt` (Norman2019) and `environment/gears-jz.txt` (Joung–Zhang). The corresponding `environment/gears-*-source.tsv` files record exact package module hashes.
- **PerturBench Latent Additive (LA) environment**: See Section 3 below for the pinned PerturBench setup (`environment/la.txt`).

## 2. Public Datasets and Preprocessing

Download the two public raw datasets and place them under `inputs/raw/`:

1. **Norman2019** ([GEO GSE133344](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE133344))
   - Download GEARS' processed `norman/perturb_processed.h5ad` from [Harvard Dataverse (file 6154020)](https://dataverse.harvard.edu/api/access/datafile/6154020) and extract it to `inputs/raw/norman.h5ad`.
   - This input provides the 5,045-gene universe and log-normalized expression matrix; preprocessing selects the frozen 2,000 Ensembl IDs and constructs the measured control reference from 7,353 unperturbed cells (the optional `--verify-hvg` flag checks Seurat v3 HVG selection on singles and controls using the counts layer).
   - For the GEARS baseline on Norman2019, also download [Harvard Dataverse (file 6153417)](https://dataverse.harvard.edu/api/access/datafile/6153417) to `main/norman/native_data/gene2go_all.pkl`.

2. **Joung–Zhang** ([GEO GSE217066](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE217066))
   - Download and decompress [GSE217066_210715_combinatorial.h5ad.gz](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE217nnn/GSE217066/suppl/GSE217066_210715_combinatorial.h5ad.gz) to `inputs/raw/jz.h5ad`.
   - Preprocessing reads the log1p(TP10K) expression matrix using the frozen gene order and construct mapping, computes the equal-weight single-condition reference ($m_{\mathrm{ref}}$) across the 10 single conditions, and uses the frozen 640-cell single-perturbation basal proxy pool (64 actual TF+GFP donors per single condition) for LA and GEARS.

Prepare the frozen inputs and verify all split manifests:

```sh
python -B inputs/prepare.py norman inputs/raw/norman.h5ad --verify-hvg
python -B inputs/prepare.py jz inputs/raw/jz.h5ad
python -B verify_splits.py
```

Detailed field definitions and source digests are documented in [`inputs/fields.md`](inputs/fields.md). To point diagnostic or Norman GEARS scripts to custom raw dataset locations, set the `SPED_NORMAN_H5AD` and `SPED_JZ_H5AD` environment variables.

## 3. Reproducing the Full-Budget Benchmark

- **Norman2019**: 4 repeats × 5 folds (128 double-perturbation pairs; 512 held-out records per method). GEARS is evaluated across the 5 Repeat 1 folds using its exponential decay schedule.
- **Joung–Zhang**: 4 repeats × 5 folds (37 primary pairs; 148 primary records per method). The GEARS adapter uses the capped per-condition fitting sample, fit-only graphs, and balanced basal input pool.

### SPED, SPED_I, and Baselines (OLS, Ridge, Compositional, CPA-style, GEARS)

```sh
# Norman2019
folds=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19
python -B main/norman/run_baselines.py
python -B main/norman/worker_sped.py --folds "$folds"
python -B main/norman/worker_comp_cpa.py --method Compositional --folds "$folds"
python -B main/norman/worker_comp_cpa.py --method CPA_style --folds "$folds"
python -B main/norman/worker_gears_r1_v2.py --folds 0,1,2,3,4

# Joung–Zhang
python -B main/jz/baselines.py
for r in 1 2 3 4
do
    for f in 1 2 3 4 5
    do
        for method in SPED SPED_I Compositional CPA_style
        do
            python -B main/jz/worker.py --method "$method" --repeat "$r" --fold "$f" --device cuda:0
        done
        python -B main/jz/gears_worker.py --repeat "$r" --fold "$f" --device cuda:0
    done
done
```

### PerturBench Latent Additive (LA) and Evaluation Scoring

Run LA in a dedicated environment with the pinned [PerturBench commit](https://github.com/altoslabs/perturbench/tree/c84038bc1ea409aa54f3832cfa6f34f5059adf0c) and the supplied adapter configurations (which freeze hyperparameter selection, refit, and inference):

```sh
git clone https://github.com/altoslabs/perturbench third_party/perturbench
git -C third_party/perturbench checkout c84038bc1ea409aa54f3832cfa6f34f5059adf0c
python -m pip install --index-url https://download.pytorch.org/whl/cu124 torch==2.6.0+cu124 torchvision==0.21.0+cu124
python -m pip install -r environment/core.txt -r environment/la.txt
export PYTHONPATH="$PWD/third_party/perturbench/src"

python -B main/la/norman/train.py train --budget full
python -B main/la/jz/train.py train --budget full

# Aggregate evaluation and verification
python -B main/norman/evaluate_and_verify.py
python -B main/jz/score.py
```

The scoring scripts write per-pair, per-fold, and aggregate summary TSVs into `main/norman/` and `main/jz/`. Primary benchmark tables correspond to `repeat_summary.tsv` and `repeat1_9methods_summary.tsv` for Norman2019, and `aggregate_summary.tsv` (`with_pilot / primary_ge30`) for Joung–Zhang.

## 4. Low-Budget Double-Perturbation Learning Curve

To reproduce the nested double-perturbation budget curve across all 200 tasks listed in `budget/splits/tasks.json`, run `budget/fit.py` for each `TASK_ID` and then aggregate scores:

```sh
# Run for every TASK_ID in budget/splits/tasks.json
python -B budget/fit.py <TASK_ID> --device cuda:0

# Aggregate curve metrics
python -B budget/score_run.py
```

- At zero double-perturbation budget, Stage 2 refinement is fixed at 50 steps; at positive budget tiers, steps are selected on budget-restricted inner pairs and refit on that tier.
- Full-budget Joung–Zhang reuses the corresponding formal SPED prediction task.
- `budget/curve_summary.tsv` reports 125 Norman2019 records across five configurations and 148 Joung–Zhang primary records across eight budget tiers.
- A lightweight synthetic adapter check can be run on CPU via `python -B budget/synthetic.py --device cpu`.

## 5. Same-Fold Attribution and Calibration Diagnostics

Before exporting diagnostics, complete the full-budget benchmark runs (Section 3), the zero-budget LA runs (`--budget 0`), and the matched Joung–Zhang SPED zero- and full-budget tasks:

```sh
python -B main/la/norman/train.py train --budget 0
python -B main/la/jz/train.py train --budget 0

for dataset in norman jz
do
    python -B diagnostics/prepare_halves.py "$dataset"
    python -B diagnostics/train_b0.py "$dataset" --device cuda:0
    python -B diagnostics/export_predictions.py "$dataset"
    python -B diagnostics/export_predictions.py "$dataset" --finalize
    python -B diagnostics/run_analysis.py "$dataset"
done
```

`export_predictions.py` replays full-budget checkpoints to recover SPED and SPED_I components and combines them with same-fold zero-budget fits. The resulting output TSVs (`*_r2_*` and `*_r3_*`) report symmetric attribution, target-gene exclusion, perturbation-centered metrics, permutation controls, within-condition split-half calibration, and paired statistical comparisons.

## 6. Four-Arm Matched Ablation

To isolate the effects of single-perturbation supervision ($\lambda_{\mathrm{single}} \in \{0, 1\}$) and shared-decoder parameterization (`SPED` vs. `DirectEffect`) on identical outer folds and schedules:

```sh
python -B ablation/train.py norman fit --device cuda:0
python -B ablation/train.py joungzhang fit --folds r1_f1,r1_f2,r1_f3,r1_f4,r1_f5,r2_f1 --device cuda:0
python -B ablation/train.py joungzhang fit --folds r2_f2,r2_f3,r2_f4,r2_f5,r3_f1,r3_f2,r3_f3,r3_f4,r3_f5,r4_f1,r4_f2,r4_f3,r4_f4,r4_f5 --device cpu

python -B ablation/score.py norman
python -B ablation/score.py joungzhang
```

Scoring evaluates all four arms together with empirical additivity and WOLS on shared outer ground truth, writing `seen_summary.tsv` and `paired_comparisons.tsv`.

## Citation

If you use SPED or this reproducibility benchmark in your research, please cite:

> Shibo Zhu, Xin Li, and Hao Wu. **SPED: Single-Perturbation Effect Decomposition for Data-Efficient Prediction of Unmeasured Double-Gene Combinations.** *Bioinformatics*, 2026.

## Acknowledgments

External baseline implementations and references are adapted from [GEARS](https://github.com/snap-stanford/GEARS), [PerturBench](https://github.com/altoslabs/perturbench), and the [CPA architecture](https://github.com/theislab/cpa).
