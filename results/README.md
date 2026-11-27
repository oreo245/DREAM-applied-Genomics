# Results

Latest completed full-data study, frozen on **27 November 2026**. Tables and machine-readable numeric exports only.

| Evaluation | Completion | Images per model | Protein groups | Models | Saved predictions reopened/scored | Results |
|---|---|---:|---:|---:|---:|---|
| Full validation | Complete; development cohort | 114,405 | 1,040 | 4 adapted models | 457,620 | [Validation tables](validation/README.md) |
| Capped local TEST | Complete; up to 12 images/group | 12,588 | 1,049 | 7 models including controls | 88,116 | [Capped TEST tables](capped_test_12/README.md) |
| Full uncapped local TEST | **Not run** | 116,082 in frozen roster | Not evaluated here | — | — | Separately gated extension |

All four adapted models completed one committed training pass over **1,029,569 TRAIN images**, **205,914 updates per model**, with seed 17. Original optimizer checkpoints, external backbone weights, data and full prediction arrays remain in the research archive. Compact tensor-identical inference-adapter exports and the frozen normalizer are provided in [model_weights](../model_weights/README.md). [completion.json](completion.json) records the completed stages and independent observer status.

## Main findings

- **R0, unchanged pretrained CELL-Diff, is the strongest overall capped TEST model**: protein mean 0.53140298 and pooled score 0.54299858.
- L-PG is the strongest locally adapted ProtiCelli model: capped TEST protein mean 0.50002402. It remains below R0 and below TRAIN-MEAN on the primary protein mean.
- The primary matched bridge-family comparison B-PG minus B-SEQ is **−0.00081725** on capped TEST; the matched LoRA-family increment L-PG minus L-SEQ is **+0.00237907**. All reference models, metric components, contrasts and per-protein results are retained; the export does not select only favorable comparisons.

## Interpretation and scope

The primary statistic is an equally weighted protein-group score mean. Confidence intervals resample **875 homology/image-ancestry components** with 10,000 draws, retaining related proteins and their images together. A protein-group count is not a count of independent components. There is one training seed and sampling seed 17, so no training-seed replication or formal significance claim is made.

These are frozen **local public-training holdout evaluations**, not organizer-private DREAM scores. Full-grid 512 × 512 scoring, original pixel units and the pinned scorer are unchanged. The feature system uses **modified-PEGASUS-informed conditioning**; historical head-training preprocessing compatibility and upstream pretraining overlap remain unresolved. R0 uses a different pretrained backbone from the locally adapted ProtiCelli systems.

The later full TEST, if authorized, will extend the same frozen cohort and reuse capped predictions. It will not provide an independent confirmation. No remaining TEST jobs were launched by this packaging work.

## Included and archived artifacts

Each completed evaluation directory contains an explanatory README, exact model/paired/protein CSVs, a compact summary JSON and a source-hash provenance record. Domain–protein CSVs are included where they already exist. The latest source CSVs were copied byte-for-byte and checked against the completed report hashes; no scientific scores were recomputed for this repository.

Graphs, image galleries, raw images, per-image prediction arrays, large per-image statistics, redundant historical pilots and optimizer checkpoints are not copied into these results folders. Original research artifacts remain preserved in the study archive.
