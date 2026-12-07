# Capped local TEST — completed

**Scope: 12 images maximum per protein group; full uncapped TEST not completed.**

- Completed: 2026-11-27T05:36:56-05:00.
- Coverage: **12,588 images per model**, **1,049 protein groups**, **875 independent components**, seven models.
- Source exposure: **12,545 HPA images** and **43 KOLF images**. KOLF covers 14 protein groups and is a small, imbalanced domain subset.
- Saved predictions reopened and scored: **88,116**. Complete model coverage, no failed outputs.
- Scoring job: `2155408`; finalizer: `2155409`; independent completion observer: `2112172` (PASS).

## Model scores

| Model | Protein mean | 95% component-bootstrap interval | Pooled score | HPA protein mean | KOLF protein mean |
|---|---:|---|---:|---:|---:|
| B-PG | 0.49492101 | [0.49016759, 0.49951897] | 0.51161922 | 0.49454470 | 0.56630786 |
| B-SEQ | 0.49573826 | [0.49099055, 0.50034236] | 0.51224178 | 0.49535875 | 0.56725673 |
| L-PG | 0.50002402 | [0.49537782, 0.50451637] | 0.51743298 | 0.49963906 | 0.56892939 |
| L-SEQ | 0.49764496 | [0.49296760, 0.50212773] | 0.51506806 | 0.49725654 | 0.56620725 |
| R0 | 0.53140298 | [0.52867670, 0.53408313] | 0.54299858 | 0.53134556 | 0.55296548 |
| TRAIN-MEAN | 0.50398477 | [0.50053975, 0.50734945] | 0.52056242 | 0.50367709 | 0.56482452 |
| TRAIN-NEAREST | 0.49975747 | [0.49625030, 0.50317447] | 0.50419020 | 0.49952716 | 0.54927052 |

**The unchanged pretrained CELL-Diff reference R0 has the highest overall protein mean and pooled score.** L-PG is the strongest of the four locally adapted ProtiCelli models, but it remains below R0 and below TRAIN-MEAN on the primary protein mean. This comparison does not establish that local adaptation improved upon the unchanged pretrained reference.

## Paired protein-level comparisons

| Comparison (left minus right) | Paired protein-mean difference | 95% component-bootstrap interval | Protein wins / losses / ties | Role |
|---|---:|---|---|---|
| B-PG minus B-SEQ | -0.00081725 | [-0.00104719, -0.00058470] | 386 / 663 / 0 | Primary |
| L-PG minus L-SEQ | +0.00237907 | [+0.00204034, +0.00272288] | 732 / 317 / 0 | Secondary |
| L-PG minus B-PG | +0.00510302 | [+0.00440738, +0.00577498] | 708 / 341 / 0 | Secondary |
| L-SEQ minus B-SEQ | +0.00190670 | [+0.00124346, +0.00255589] | 572 / 477 / 0 | Secondary |
| B-PG minus R0 | -0.03648197 | [-0.03955789, -0.03341786] | 223 / 826 / 0 | Secondary |
| B-SEQ minus R0 | -0.03566472 | [-0.03872740, -0.03261089] | 226 / 823 / 0 | Secondary |
| L-PG minus R0 | -0.03137896 | [-0.03429017, -0.02851183] | 247 / 802 / 0 | Secondary |
| L-SEQ minus R0 | -0.03375802 | [-0.03666962, -0.03086455] | 223 / 826 / 0 | Secondary |
| B-PG minus TRAIN-MEAN | -0.00906376 | [-0.01140511, -0.00675770] | 436 / 613 / 0 | Secondary |
| B-PG minus TRAIN-NEAREST | -0.00483647 | [-0.00782794, -0.00189752] | 522 / 527 / 0 | Secondary |

The prespecified primary comparison **B-PG minus B-SEQ is negative**: −0.00081725. In the matched LoRA family, **L-PG minus L-SEQ is positive**: +0.00237907. The modified-PEGASUS increment is therefore family-dependent in this frozen run; it is not a universal improvement. These are local single-training-seed results, not a deployment or official challenge claim.

## Pooled metric components

| Model | MAE score | RMSE score | Maximum-error score | Cosine-similarity score |
|---|---:|---:|---:|---:|
| B-PG | 0.64355407 | 0.50914371 | 0.10802623 | 0.78575289 |
| B-SEQ | 0.64461270 | 0.51079228 | 0.10786893 | 0.78569319 |
| L-PG | 0.65301402 | 0.51663714 | 0.10860695 | 0.79147382 |
| L-SEQ | 0.64932284 | 0.51304150 | 0.10792191 | 0.78998599 |
| R0 | 0.70565245 | 0.54819964 | 0.13175671 | 0.78638551 |
| TRAIN-MEAN | 0.63748872 | 0.54092743 | 0.13935626 | 0.76447725 |
| TRAIN-NEAREST | 0.62718238 | 0.52562360 | 0.13177465 | 0.73218016 |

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
| [model_scores.csv](model_scores.csv) | All seven model scores, intervals, pooled metric components, raw error statistics and HPA/KOLF summaries |
| [paired_comparisons.csv](paired_comparisons.csv) | All ten registered paired contrasts, component-bootstrap intervals and protein win/loss counts |
| [protein_scores.csv](protein_scores.csv) | 7,343 model–protein-group rows, including every score component |
| [domain_protein_scores.csv](domain_protein_scores.csv) | 7,441 model–source–protein-group rows for HPA/KOLF inspection |
| [summary.json](summary.json) | Compact machine-readable completion, model and contrast results |
| [provenance.json](provenance.json) | Exact source-report and exported CSV SHA256 hashes; CSVs are byte-identical copies |

Historical PEGASUS head-training preprocessing compatibility and upstream pretraining overlap remain unresolved. The features are described as **modified-PEGASUS-informed conditioning**. Training and normalization are frozen; this export introduces no training, feature changes or rescoring.

A later full TEST evaluates the remaining images of the same frozen cohort and reuses the existing predictions. Its group scores, pooled sufficient statistics/maxima and uncertainty must be recomputed over the full cohort; capped scores must not simply be averaged into a new score. That extension is **not an independent confirmation**. The original uncapped roster contains 116,082 images and remains separately gated.

No graphs, galleries or image files are included in this result export.
