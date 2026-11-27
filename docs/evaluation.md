# Evaluation and interpretation

## Frozen cohorts

| Role | Images | Coverage in this snapshot |
|---|---:|---|
| TRAIN | 1,029,569 | All four adapted models complete one committed pass |
| VAL | 114,405 | Four adapted models; 1,040 protein groups; 457,620 predictions rescored |
| Capped TEST | 12,588 | Seven models; 1,049 protein groups; 88,116 predictions rescored |
| Full TEST roster | 116,082 | Not evaluated in full; includes the capped subset |

Protein groups differ from split/uncertainty components. Joint gene/exact-sequence/FOV/content ancestry and the frozen homology rule keep related data together. Homology receipts use30% identity with80% coverage of both sequences; heuristic searches do not prove absence of all remote homology. Existing examined components were excluded from fresh TEST. Upstream pretraining overlap is unknown.

The capped subset has12,545 HPA and43 KOLF images across1,049 total protein groups;14 groups have KOLF exposure. The full validation set has111,383 HPA and3,022 KOLF images, with14 KOLF-exposed groups. These domain sample sizes are uneven. HPA and KOLF group intersections can overlap; do not add domain group counts as disjoint totals. Per-domain point scores are saved where available.

## Scores

All scores use the pinned research scorer, original512 full-grid pixel units and the same frozen prediction arrays. Protein scores pool the images within each protein using the unchanged scorer, then the primary mean weights protein groups equally. The pooled score aggregates pixel sufficient statistics over the complete cohort. It is not an average of the protein scores. Higher scores are better; raw errors and transformed score components are labeled separately in the CSV columns.

The release is a local public-training holdout evaluation, not an organizer-private challenge result. Frozen research scoring is not a claim of final competition submission compatibility; earlier audit found inconsistent official output-format/masking descriptions that remain a deployment concern.

## Pairing and uncertainty

The primary contrast is B-PG minus B-SEQ. The within-LoRA contrast is L-PG minus L-SEQ. Sequence and PEGASUS arms share reference images and compatible actual initial-noise/reference-latent captures. R0 uses a different pretrained generator; no same-noise or same-backbone causal claim is made across R0 and ProtiCelli.

Intervals resample875 complete homology/image-ancestry components with10,000 draws and seed17. All linked proteins/images stay together. Pooled replicates recompute sufficient-statistic sums and maxima. Cells, images and proteins within a component are not treated as independent replicates. One training seed cannot establish training-seed uncertainty or optimization replication.

## Result scope

Unchanged CELL-Diff R0 has the highest capped protein mean and pooled score. Aligned modified-PEGASUS adds a small positive increment within LoRA and a small negative increment in the primary bridge-only comparison. These observations are reported together. Historical head-training compatibility remains unresolved, so the name is modified-PEGASUS-informed conditioning.

The subsequent full TEST, if separately authorized, must reuse exact capped predictions and recompute full-cohort scores/uncertainty. It extends this evaluated cohort and is not independent confirmation. No tuning or retraining is performed by this export.
