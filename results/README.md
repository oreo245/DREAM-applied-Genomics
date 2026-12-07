# Results

Completed snapshot: **28 November 2026**. KOLF-domain performance and complementary image-quality diagnostics are the main focus. The broader capped cohort is secondary evidence about generalization; it is not an independent external dataset.

| Priority | Evaluation | Coverage | Completion |
|---|---|---|---|
| **MAIN** | [KOLF pixel and quality](kolf_full_v1/README.md) | 3,486 images/model;14 groups/components;5 models | Complete;17,430 saved predictions reopened/scored; report 2183905,finalizer 2183906 |
| **SECONDARY** | [Broader capped quality/generalization](broad_cap_quality_v1/README.md) | 12,588 images/model;1,049 groups/875 components;7 models/controls | Complete;88,116 saved predictions verified; CPU 2176593 |
| Development | [Full validation](validation/README.md) | 114,405 images/model;1,040 groups;4adaptedmodels | Preserved complete |
| Historical score context | [Original capped pixel benchmark](capped_test_12/README.md) | 12,588 images/model;1,049 groups;7 models | Preserved byte-for-byte |
| Incomplete extension | Full uncapped TEST | 116,082 images in frozen roster | Stopped; no full-cohort result claimed |
| Optional diagnostic | SubCell biological features | Successful VAL numerical gates; incomplete TEST extraction | **Blocked input range**, no completed feature comparison published |

The main KOLF result favors L-PG on the public pixel score and masked RMSE; SSIM point estimates improve but its paired L-PG/R0 interval crosses zero. Sharper adapted outputs also have larger gradient errors than R0. Broader performance continues to favor R0 overall. All models and outcomes are retained, and L-PG remains the previous full-VAL nominee without TEST-based reselection.

The groups were previously examined, and each evaluation uses one sampling seed 17. Intervals describe whole protein/homology-image-ancestry components, never independent cells or replicated training seeds. No formal significance, upstream pretraining exclusion, official challenge ranking, complete four-dimension biological scoring or L4/cold-feature deployment certification is claimed.

The new directories contain compact saved tables, source-bound completion summaries and provenance. Main per-protein tables are complete. The large secondary per-protein long CSV is reduced only by a declared column/layout extraction retaining all proteins/models for key metrics; full source rows remain archived. Original validation/capped tables, model weights, normalizer, datasets, checkpoints, predictions and failed diagnostics remain unchanged. No graphs, raw images, full per-image tables, large feature caches or optimizer checkpoints are copied here.

Use `python dream_results.py --quality --verify` for the main KOLF view; `--scope broad-cap-quality --quality` for secondary diagnostics. Legacy `--scope capped-test-12` and `--scope validation` commands remain available.
