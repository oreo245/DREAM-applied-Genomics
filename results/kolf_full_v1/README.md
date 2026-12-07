# MAIN: KOLF and image-quality results

All five frozen models cover **3,486 KOLF images / 14 protein groups / 14 split components**, with seed 17. The completed report reopened and rescored **17,430 saved predictions**. These are local public-training holdouts from previously examined groups, not organizer-private DREAM results or an independent confirmation. L-PG remains the nominee selected previously using full **VAL**; TEST does not select a new model.

| Model | Public pixel protein mean ↑ | 95% component interval |
|---|---:|---|
| B-PG | 0.560452 | [0.547808, 0.573736] |
| B-SEQ | 0.561030 | [0.548018, 0.574706] |
| L-PG | 0.564585 | [0.550134, 0.580306] |
| L-SEQ | 0.562375 | [0.547553, 0.578302] |
| R0 | 0.545877 | [0.533109, 0.558667] |

L-PG minus R0 is **+0.018707** (95% component interval [0.010393, 0.027796]); L-PG minus L-SEQ is **+0.002209** ([0.000697, 0.003674]). These are descriptive paired results from 14 groups and one seed; no formal significance claim is made. B-PG remains below B-SEQ on the public pixel score. R0 uses a different pretrained generator; its comparison with L-PG measures the full systems rather than the isolated PEGASUS contribution. The matched feature comparisons are L-PG/L-SEQ and B-PG/B-SEQ.

| Model | Masked RMSE ↓ | Masked SSIM ↑ | Gradient RMSE ↓ | Sharpness ratio (descriptive) |
|---|---:|---:|---:|---:|
| B-PG | 0.146744 | 0.151580 | 0.093241 | 0.423902 |
| B-SEQ | 0.146255 | 0.152512 | 0.093097 | 0.417739 |
| L-PG | 0.143555 | 0.152937 | 0.094149 | 0.461629 |
| L-SEQ | 0.145472 | 0.149939 | 0.094498 | 0.473001 |
| R0 | 0.158179 | 0.145890 | 0.089679 | 0.248837 |

The quality evidence is mixed. L-PG has lower masked RMSE and a higher point estimate of masked SSIM than R0, but its masked SSIM difference interval **[-0.005109, 0.020014]** crosses zero. Adapted predictions have more gradient energy, while gradient error and high-frequency residuals are worse than R0. Greater sharpness therefore does not establish a universal image-quality improvement. Full metric components, coverage, paired intervals and every protein/model outcome are preserved.

## Coverage, resources and reproducibility

Report job 2183905 completed the 17,430-prediction comparison; finalizer 2183906 produced a verified completion receipt. Five retained A100 workers processed the cohort. This is cached-feature research inference, not L4 or cold-feature deployment certification. [resource_summary.json](resource_summary.json) records actual whole-job memory evidence. No new model training, checkpoint selection, normalization fitting or post-processing was introduced.

The paired intervals resample whole protein/homology-image-ancestry components 10,000 times with seed 17. The original 43 capped KOLF images are part of these same14 groups. Full and masked metrics have different estimands. Undefined metrics retain explicit coverage and are never silently imputed. Shared reference-channel association is a proxy rather than compartment classification; brightness mean/std are moments rather than full distribution calibration.

| Files | Content |
|---|---|
| [model_scores.csv](model_scores.csv) | Every public pixel metric component, pooled and protein means, intervals |
| [protein_scores.csv](protein_scores.csv), [protein_metadata.csv](protein_metadata.csv) | All 70 model/protein outcomes; supplied IDs, counts, sequence lengths and fields for 14 groups |
| [pixel_paired_comparisons.csv](pixel_paired_comparisons.csv) | Eight paired pixel-score contrasts |
| [quality_model_summary.csv](quality_model_summary.csv) | Every frozen quality metric and defined coverage |
| [quality_paired_comparisons.csv](quality_paired_comparisons.csv) | All paired quality intervals and coverage |
| [protein_quality.csv](protein_quality.csv), [common coverage](protein_quality_common_coverage.csv) | Per-protein quality and exact common-image estimands |
| [summary.json](summary.json), [provenance.json](provenance.json) | Completion, source hashes, checkpoints, cache/normalizer and runtime |
| [optional_subcell_status.json](optional_subcell_status.json) | Failed range-support contract, successful VAL gates and retained partial coverage; no feature scores |

Saved images, complete per-image rows and failed diagnostics remain in the private artifact root recorded in provenance. No graphs or image galleries are exported. L-PG remains the full-VAL nominee; the observed TEST table does not reselect a checkpoint.
