# SECONDARY: broader capped generalization and quality

This is the completed original 12-image-per-protein capped TEST: **12,588 images, 1,049 protein groups, 875 independent components**, with all seven frozen models/controls. Source CPU job **2176593 completed successfully**, reopening/verifying **88,116 saved predictions** without generating images or recomputing the historical public pixel score. This is a secondary generalization check from the same public training release, not a new external validation dataset.

| Model | Masked RMSE ↓ | Masked SSIM ↑ | Gradient RMSE ↓ | Sharpness ratio (descriptive) |
|---|---:|---:|---:|---:|
| B-PG | 0.157877 | 0.219670 | 0.053373 | 0.815848 |
| B-SEQ | 0.156573 | 0.220075 | 0.053148 | 0.802248 |
| L-PG | 0.154456 | 0.221934 | 0.054555 | 0.867654 |
| L-SEQ | 0.156449 | 0.221145 | 0.054474 | 0.861680 |
| R0 | 0.129092 | 0.291528 | 0.048117 | 0.521736 |
| TRAIN-MEAN | 0.130593 | 0.252597 | 0.043731 | 0.009580 |
| TRAIN-NEAREST | 0.138782 | 0.256889 | 0.044167 | 0.156476 |

R0 remains stronger overall on public pixel score, masked RMSE and masked SSIM. Adapted images have more gradient energy, but this does not establish better structure or realism. TRAIN controls and all unfavorable model outcomes remain visible. [Original pixel context](model_scores.csv) is byte-identical to the preserved [capped report](../capped_test_12/README.md).

- [model_quality_summary.csv](model_quality_summary.csv): every frozen quality metric across ALL, HPA and KOLF domains.
- [quality_paired_comparisons.csv](quality_paired_comparisons.csv): all paired intervals and complete/partial/undefined coverage.
- [protein_quality_key_metrics.csv](protein_quality_key_metrics.csv): all 7×1,049 protein outcomes for selected key metrics, including each metric's defined-image count. This is a layout-only pivot of saved values; no metrics were recalculated. The 206 MB full long table and image-level rows remain in the private archive linked in provenance.
- [summary.json](summary.json) and [provenance.json](provenance.json): exact completion, source/context hashes, CPU resources, normalizer/checkpoints and pivot policy.

Intervals use 10,000 whole-component bootstrap draws, seed 17, retaining linked proteins. Cells and seeds are not independent proteins. HPA has 12,545 images/1,049 groups/875 components; the capped KOLF subset has 43 images/14 groups/14 components. It is not the 3,486-image main KOLF evaluation.

The CPU process-tree PSS peak was approximately 2.74 GiB, while whole-job memory reached the 64 GiB cgroup limit, predominantly file cache (~62.11 GiB sampled); no OOM or swap was recorded. These are CPU analysis resources, not under 32 GB generator-inference or L4 qualification. See exact recorded fields in provenance.

No SubCell features are included. No new fitting, training, images, graphs or publication occurred. The full 116,082-image uncapped expansion remains stopped and incomplete.
