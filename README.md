# SPED reproducibility code for BIOINF-2026-2788

This archive contains the formal experiments used for the 3 December 2026 main results. Run commands from the archive root. They write inputs, checkpoints, predictions and TSVs into the unpacked copy. Verify the payload with `sha256sum -c SHA256SUMS`.

## Environment and public inputs

Use Python 3.10.18, PyTorch 2.6.0 with CUDA 12.4 (`torch==2.6.0+cu124`) and `environment/core.txt`. Install GEARS into separate environments using the matching Norman and Joung–Zhang requirements. The source hash TSVs identify the exact package modules. The formal CUDA runs used NVIDIA A800 GPUs. Preprocessing and scoring run on CPU.

- **Norman2019.** Extract GEARS’ `norman/perturb_processed.h5ad` from [Harvard Dataverse file 6154020](https://dataverse.harvard.edu/api/access/datafile/6154020) to `inputs/raw/norman.h5ad`. The processed input inherits the 5,045-gene universe and normalized X from GEARS. Select the frozen 2,000 Ensembl IDs and build the measured control reference from 7,353 cells. The optional HVG check runs Seurat v3 on singles and controls using the counts layer. GEARS also needs [Dataverse file 6153417](https://dataverse.harvard.edu/api/access/datafile/6153417) as `main/norman/native_data/gene2go_all.pkl`. [GEO GSE133344](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE133344)
- **Joung–Zhang.** Decompress [GSE217066_210715_combinatorial.h5ad.gz](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE217nnn/GSE217066/suppl/GSE217066_210715_combinatorial.h5ad.gz) to `inputs/raw/jz.h5ad`. Read the existing log1p(TP10K) raw/X with the frozen gene order and construct mapping. The scoring reference equally averages the ten single-condition means. LA and GEARS use a separate basal pool of 64 actual TF+GFP donors per single condition. The GEARS proxy manifests and LA manifest freeze the corresponding cell identities. [GEO GSE217066](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE217066)

```sh
python -B inputs/prepare.py norman inputs/raw/norman.h5ad --verify-hvg
python -B inputs/prepare.py jz inputs/raw/jz.h5ad
python -B verify_splits.py
```

See [split fields and source digests](inputs/fields.md). Pass alternate raw paths to the diagnostic and Norman GEARS entries with `SPED_NORMAN_H5AD` and `SPED_JZ_H5AD`.

## Full-budget benchmark

Norman uses four repeats of five folds, 128 pairs and 512 held-out records per method. GEARS uses the five r1 folds and the accepted exponential decay schedule. Joung–Zhang v2 uses all four repeats, with 37 pairs and 148 primary records. Its GEARS adapter uses the capped per-condition fitting sample, fit-only graphs and balanced basal input pool.

```sh
folds=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19
python -B main/norman/run_baselines.py
python -B main/norman/worker_sped.py --folds "$folds"
python -B main/norman/worker_comp_cpa.py --method Compositional --folds "$folds"
python -B main/norman/worker_comp_cpa.py --method CPA_style --folds "$folds"
python -B main/norman/worker_gears_r1_v2.py --folds 0,1,2,3,4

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

For LA, use a dedicated environment with the core and LA requirements, and the pinned [PerturBench checkout](https://github.com/altoslabs/perturbench/tree/c84038bc1ea409aa54f3832cfa6f34f5059adf0c). The supplied adapter configurations freeze selection, refit and inference.

```sh
git clone https://github.com/altoslabs/perturbench third_party/perturbench
git -C third_party/perturbench checkout c84038bc1ea409aa54f3832cfa6f34f5059adf0c
python -m pip install --index-url https://download.pytorch.org/whl/cu124 torch==2.6.0+cu124 torchvision==0.21.0+cu124
python -m pip install -r environment/core.txt -r environment/la.txt
export PYTHONPATH="$PWD/third_party/perturbench/src"
python -B main/la/norman/train.py train --budget full
python -B main/la/jz/train.py train --budget full
python -B main/norman/evaluate_and_verify.py
python -B main/jz/score.py
```

The scorers write per-pair, fold and aggregate TSVs into the main experiment directories. Use the Norman `repeat_summary.tsv` and `repeat1_9methods_summary.tsv`, and Joung–Zhang `aggregate_summary.tsv` at `with_pilot / primary_ge30`. LA is a separate row in the full benchmark. The GEARS and LA entries implement the benchmark adaptations.

## S2a budget curve

Pass each of the 200 task IDs in `budget/splits/tasks.json` to `python -B budget/fit.py TASK_ID --device cuda:0`, then run `python -B budget/score_run.py`. Zero fixes 50 Stage 2 steps. Positive tiers select steps on budget-restricted inner pairs and refit on that tier. Joung–Zhang full reuses the corresponding formal v2 SPED prediction task. `budget/curve_summary.tsv` reports 125 Norman records across five configurations and 148 Joung–Zhang primary records at each of eight tiers. `python -B budget/synthetic.py --device cpu` runs the small adapter fit check.

## Same-fold attribution and calibration

Run both LA train entries with `--budget 0`. Complete the formal full runs and the matched Joung–Zhang SPED zero and full budget tasks before the diagnostic export.

```sh
for dataset in norman jz
do
    python -B diagnostics/prepare_halves.py "$dataset"
    python -B diagnostics/train_b0.py "$dataset" --device cuda:0
    python -B diagnostics/export_predictions.py "$dataset"
    python -B diagnostics/export_predictions.py "$dataset" --finalize
    python -B diagnostics/run_analysis.py "$dataset"
done
```

Export replays the full checkpoints to recover the SPED/SPED_I components. The zero sources use the same-fold S2a fits, including the matched budget-run Joung–Zhang SPED zero tier. Output TSVs named `*_r2_*` and `*_r3_*` cover symmetric attribution, target exclusion, response centering, permutations, split halves and paired statistics.

## Four-arm matched ablation

```sh
python -B ablation/train.py norman fit --device cuda:0
python -B ablation/train.py joungzhang fit --folds r1_f1,r1_f2,r1_f3,r1_f4,r1_f5,r2_f1 --device cuda:0
python -B ablation/train.py joungzhang fit --folds r2_f2,r2_f3,r2_f4,r2_f5,r3_f1,r3_f2,r3_f3,r3_f4,r3_f5,r4_f1,r4_f2,r4_f3,r4_f4,r4_f5 --device cpu
python -B ablation/score.py norman
python -B ablation/score.py joungzhang
```

SPED and DirectEffect each use `lambda_single` 0 and 1 with the saved SPED timeline. The scorer uses common outer truth for all four arms, empirical additivity and WOLS. See `seen_summary.tsv` and `paired_comparisons.tsv`.

Baseline sources are [GEARS](https://github.com/snap-stanford/GEARS), [PerturBench](https://github.com/altoslabs/perturbench) and the [CPA architecture](https://github.com/theislab/cpa).
