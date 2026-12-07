# Full validation — completed development evaluation

**Scope: full frozen validation cohort, four fixed adapted ProtiCelli endpoints.** This is development evidence, not a fresh final TEST result.

- Completed: 2026-11-26T05:05:30-05:00.
- Coverage: **114,405 images per model**, **1,040 protein groups**, **875 independent components**.
- Source exposure: **111,383 HPA images** and **3,022 KOLF images**. KOLF covers 14 groups.
- Saved predictions reopened and scored: **457,620**; complete coverage, no failed outputs.
- Report job: `2129619`. This report did not read TEST targets.

## Model scores

| Model | Protein mean | 95% component-bootstrap interval | Pooled score | HPA protein mean | KOLF protein mean |
|---|---:|---|---:|---:|---:|
| B-PG | 0.48900214 | [0.48445708, 0.49335305] | 0.50905804 | 0.48862956 | 0.52545334 |
| B-SEQ | 0.48993167 | [0.48536392, 0.49424406] | 0.50974344 | 0.48954838 | 0.52626241 |
| L-PG | 0.49411421 | [0.48961700, 0.49838348] | 0.51499574 | 0.49378661 | 0.52383903 |
| L-SEQ | 0.49196166 | [0.48751287, 0.49619991] | 0.51302188 | 0.49166438 | 0.51938877 |

## Paired protein-level comparisons

| Comparison (left minus right) | Paired protein-mean difference | 95% component-bootstrap interval | Protein wins / losses / ties | Role |
|---|---:|---|---|---|
| B-PG minus B-SEQ | -0.00092952 | [-0.00116266, -0.00069521] | 376 / 664 / 0 | Primary |
| L-PG minus L-SEQ | +0.00215255 | [+0.00178420, +0.00252268] | 703 / 337 / 0 | Secondary |
| L-PG minus B-PG | +0.00511207 | [+0.00449897, +0.00574472] | 733 / 307 / 0 | Secondary |
| L-SEQ minus B-SEQ | +0.00203000 | [+0.00146701, +0.00261195] | 600 / 440 / 0 | Secondary |

The prespecified primary B-PG versus B-SEQ comparison is negative (−0.00092952); the corresponding LoRA-family PG increment is positive (+0.00215255). L-PG has the highest validation protein mean among these four adapted models. R0 and the TRAIN-only baselines are not included in this particular validation report; their absence must not be interpreted as zero scores or poor performance. Their completed same-cohort capped TEST results appear in [../capped_test_12](../capped_test_12/README.md).

## Pooled metric components

| Model | MAE score | RMSE score | Maximum-error score | Cosine-similarity score |
|---|---:|---:|---:|---:|
| B-PG | 0.63941853 | 0.50777661 | 0.10207805 | 0.78695898 |
| B-SEQ | 0.64082458 | 0.50967275 | 0.10207805 | 0.78639837 |
| L-PG | 0.64905795 | 0.51529585 | 0.10381575 | 0.79181342 |
| L-SEQ | 0.64613800 | 0.51228049 | 0.10276789 | 0.79090113 |

## Models

| Label | Frozen system evaluated |
|---|---|
| B-SEQ | ProtiCelli with a trained stage-aware sequence bridge; original DiT and VAE frozen |
| B-PG | Same bridge family with sequence plus aligned modified-PEGASUS features |
| L-SEQ | Sequence bridge plus rank-8 LoRA on `attn1.to_q` and `attn1.to_v`, DiT blocks 18–23 |
| L-PG | Same LoRA family with sequence plus aligned modified-PEGASUS features |
| R0 | Unchanged pretrained **CELL-Diff**, a separate backbone from ProtiCelli |
| TRAIN-MEAN | Image-weighted mean target image fitted on TRAIN only |
| TRAIN-NEAREST | TRAIN-only protein-template control retrieved using sequence embeddings |

The four adapted models start from matched frozen ProtiCelli weights and newly initialized bridges, with matched LoRA initialization within that family. They each completed one committed pass over 1,029,569 TRAIN images, using 205,914 optimizer updates and training seed 17. DiT base weights, VAE, sequence encoder and all four modified-PEGASUS members remain frozen except the explicitly allowed LoRA updates. Augmentation is aligned D4 rotations/reflections across all training channels. The fixed final endpoints were locked before TEST.

Adapted models use FP32 native Euler-EDM50; R0 uses FP32 CELL-Diff DDIM50. R0 is an external pretrained reference, so differences from it combine backbone, pretraining, conditioning and local-adaptation differences. Within-family PG versus SEQ comparisons are the matched descriptor comparisons.


## Reading the scores

Higher values are better for the primary score, pooled score and four transformed component scores shown below. `protein_mean` is the equally weighted mean of scores computed for each protein group from that group's image statistics. `pooled_score` recomputes the score using sufficient statistics and the maximum error over all images; it is a distinct summary, not the same estimator.

The unchanged pinned local research scorer uses the full original 512 × 512 grid and original target intensity units (uint8/255). These local public-training holdout scores are **not official private DREAM challenge scores**, and they do not certify competition deployment. MAE/RMSE/cosine raw quantities and sufficient statistics, where reported, are distinguished from their transformed score components in the CSV headers. No output clipping or rescoring was added for this export.

Intervals use 10,000 bootstrap draws with seed 17 over **875 independent homology/image-ancestry components**, preserving linked proteins and all their images together. Protein groups, cells and inference repeats are not treated as independent training-seed replications. There is one training seed and one sampling seed (17); no formal significance or robustness across training seeds is claimed.


## Files

| File | Contents |
|---|---|
| [model_scores.csv](model_scores.csv) | All four model scores, component intervals, pooled components and source summaries |
| [paired_comparisons.csv](paired_comparisons.csv) | All four registered validation contrasts and domain-specific paired summaries |
| [protein_scores.csv](protein_scores.csv) | 4,160 model–protein-group rows with score components |
| [summary.json](summary.json) | Compact machine-readable completed report |
| [provenance.json](provenance.json) | Exact source-report and exported CSV hashes |

The original source report has no separate domain–protein CSV; no such file is invented here. HPA/KOLF means and paired summaries are retained in the model and contrast CSVs. Historical head-training compatibility and upstream pretraining overlap remain unresolved. No new normalization, training, prediction or scoring occurred during packaging. No graphs or image files are included.
