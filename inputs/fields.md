# Frozen inputs and identifiers

- **Main Norman.** `main/norman/splits/split_manifest.tsv` is keyed by repeat, fold and condition. The roles are inner_train, inner_val and outer_test. Final fitting combines the two inner roles. Outer seeds 1101–1104 select the original permutations. Inner, initialization and batch seeds appear in the same rows. `outer_source.csv` gives the archived outer list.
- **Main Joung–Zhang.** `main/jz/fold_manifest.tsv` gives repeat seeds 1101, 20261114, 20261115 and 20261116, each test fold, raw construct IDs and cell counts. Each `split.json` freezes the ordered outer and inner lists and three per-fold seeds. Primary scoring uses `n_cells >= 30`. GEARS stage TSVs give ordered capped target IDs and its proxy TSVs give the 640 ordered inference donors.
- **LA.** The task lists give fit, validation and inference conditions and seeds. Zero validation uses frozen single-cell indices. The Norman control manifest follows the measured control order. Joung–Zhang LA indexes the expression cache through its proxy manifest’s matrix_row field.
- **S2a budget.** Scope identifies a Norman configuration or a Joung–Zhang fold. Fit is the refit quota and inner_fit and inner_val partition it. Test stays fixed across tiers. Actual_budget gives the fitted double count. Archived_rank_order and jz_budget_order.tsv give the selected order. The 40 Norman budget files retain the original named outer memberships. Selection_details.tsv records step selection. Reuse.evidence records the original Joung–Zhang full digests.
- **Attribution and calibration.** Fold identifiers and seeds follow full-budget CV. Prediction-source TSVs identify the original full and zero inputs by digest. The older Norman split-half index NPZ contains 50 pairs of condition-local index lists. Its companion mask file retains condition order and target masks read by the new run. The Joung–Zhang script deterministically generates the 50 split-half partitions.
- **Ablation.** Fold_inputs.json records outer and inner roles. Schedule_manifest.json preserves the 50 Stage 1 learning rates and selected Stage 2 prefix. Initialization.json preserves the main SPED tensor checksum. Seen_assignments.tsv counts endpoints present in the fold's training doubles.

## Public matrix fingerprints

| File | SHA-256 |
| --- | --- |
| Norman GEARS H5AD | 23ffb0fac6a847ff927cf7509d80d85052bfefbfb97610786a2dafaaefa0b6a0 |
| Joung–Zhang compressed H5AD | `6008ac8a187e1a20b386a33d3b5c75d0cb0f8f00908bf6b5306bf40a7372c8c0` |
| Joung–Zhang decompressed H5AD | `69e6f63cf3e6cbe0fb6c8991617001c077269898c47f7ec2d9c8320110cfd02c` |
| Prepared Joung–Zhang expression.npy | `a866ffa4dca3790dd743aefe67ca07b992090f36b488230f5edec0b82c0ca8b0` |
