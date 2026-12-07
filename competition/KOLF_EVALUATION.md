# Frozen KOLF-only evaluation: completed core results

The five-model KOLF evaluation completed: **3,486 images/model, 14 groups/components, 17,430 verified predictions**. Report 2183905 and finalizer 2183906 completed successfully; all five producers completed. The broader capped CPU quality analysis2176593 also completed on 88,116 saved predictions.

**Main:** [KOLF results](../results/kolf_full_v1/README.md). **Secondary:** [broader capped generalization](../results/broad_cap_quality_v1/README.md). The separate SubCell VAL gates passed, but TEST extraction failed its locked input-range contract; no feature score is published. [Exact blocked status](../results/kolf_full_v1/optional_subcell_status.json). Earlier launch estimates below are archived observations, not current job status.

## Census and exclusions

The current [public release](https://huggingface.co/datasets/LundbergLab/CM4AI-DREAM)
at revision `b5b90b3131430a8458ff5f87b3dfbc859c245f76` contains **104,352 KOLF
cell crops**, 495 antibody TARs, 494 supplied genes and 990 fields of view. The
matching archive set is already acquired. This is coverage of that release,
not a claim that every possible public KOLF image has been acquired.

| Frozen split | Eligible images | Joint protein groups | Independent split components | FOVs |
|---|---:|---:|---:|---:|
| TRAIN | 92,278 | 437 | 389 | 876 |
| VAL | 3,022 | 14 | 14 | 28 |
| TEST | 3,486 | 14 | 14 | 28 |

Of 104,352 crops, **98,786 are eligible** for the frozen sequence interface.
The other **5,566** remain excluded: 5,492 from sequences of 2,073–5,553
residues, beyond the supported 2,048, and 74 from a supplied sequence containing
`X`. No truncation or residue replacement is introduced. See the
[census receipt](kolf_census.json) and [29 excluded nodes](kolf_exclusions.csv).

The new scope extends the already examined **43 capped TEST images to 3,486**,
an additional 3,443 cells within the **same 14 protein groups**. Saved qualified
predictions are reusable, so this difference is not a count of predictions
still needing generation. It adds within-protein coverage, not independent
proteins. No further independent, frozen-model-compatible KOLF groups or images
were verified by the targeted external-source audit. The
[candidate-source ledger](kolf_candidate_sources.csv) preserves unqualified
leads and their blockers; none is admitted to this cohort.

## Frozen comparison and safeguards

- Evaluate `B-PG`, `B-SEQ`, `L-PG`, `L-SEQ` and unchanged CELL-Diff `R0` on the
  exact same KOLF roster. L-PG remains the nominee selected previously from full
  **VAL**, and R0 remains the fixed reference; do not choose from this TEST.
- Keep existing checkpoints, TRAIN-only normalization, preprocessing A,
  original reference/mask/target alignment, FP32, 512×512 output, and seed 17.
  R0 retains native CELL-Diff DDIM50; the four ProtiCelli adaptations retain
  their qualified native Euler EDM50 interface. The latter are not DDIM runs.
- Reuse byte- and provenance-qualified saved predictions. Qualify actual
  execution hardware, runtime, caches and research resource profiles. Bound all
  user GPU jobs to at most five in aggregate. Research A100 execution is not
  L4 or under-32-GB cold-inference certification.
- Freeze the source/protocol before new diagnostic scores. Require successful
  terminal accounting for all registered five-worker producer rounds, all
  17,430 prediction entries, and complete provenance certificates before
  scoring. Reopen saved arrays; verify target, sequence, group/component,
  model, seed, receipt, execution and prediction-byte identities.
- For the four compatible adapted arms, verify identical actual reference
  latents and initial noise for each cell. R0 is a different generator;
  an identical integer seed does not establish identical latent noise.


## Archived launch snapshot and artifact locations

| Stage | Observed status |
|---|---|
| Main CPU qualification/preflight | `2175852`: COMPLETED, exit 0; 50 tests passed |
| KOLF generation | `2175899_0` through `2175899_4`: RUNNING, one A100 each |
| CPU continuation/report coordinator | `2175900`: RUNNING; final scoring remains gated on complete producers |

The preflight imported **1,065 existing qualified predictions**: 893 for B-PG
and 43 each for B-SEQ, L-PG, L-SEQ and R0. Thus **16,365 additional predictions
were required at launch**, for a final total of 17,430 (five models ×3,486
cells). This is a launch census, not the current remaining count. No new KOLF
scores or completion are claimed in this snapshot.

The inference-only compute estimate is **approximately 6–9 hours**, provisional
from previous 43-image KOLF runtime metadata. It excludes final CPU reopening,
quality/pixel scoring and any later recovery or queue delays. It is not a
completion guarantee.

Research source: `md-cell-diff-kolf-focus-v1`, commit
`fcacadb253a8a93568b95af6a26524a2882de53a`. Private filesystem artifact root:

```text
/weka/projects/jgray21/csu26/Genetics/resources/proticelli_full_data_v1_20261116/kolf_focus_v1_20261127
/weka/home/jhu/csu26/DREAM_kolf_focus_20261127/slurm_logs
```

Under that artifact root, `preflight.json`, `preflight_tests.xml`, `jobs.json`,
`plan.json`, `source_lock.json`, `evaluation/`, `profiles/` and completed
`reports/` hold exact provenance, progress and results. These are private
research paths, not public download links; large image arrays are not copied
into this repository. The compact [readiness status](readiness_status.json)
records current completion, archived launch receipt hashes and the optional diagnostic state.

### Optional SubCell feature diagnostic — current status blocked

GPU VAL qualification passed with unchanged numerical tolerances. GPU 2184524 failed during TEST extraction on a finite L-PG prediction whose maximum 1.035966 exceeded the pre-registered [0,1] support guard. Partial feature caches remain archived, and no incomplete model comparison is published. The following preparation/launch details are historical.

### Archived SubCell preparation

The original optional preprocessing specification remains preserved and
**unqualified**: preliminary float32 pre-scaling did not reproduce source-native
uint8 preprocessing bit-for-bit for low-dynamic-range inputs. A separate native
v2 protocol/preparation preserves the original tolerance requirements; it does
not change the generator, checkpoints, datasets or existing pixel/quality
definitions. It is not an official biological score or a gate on main KOLF
generation.

Recovery CPU job `2176005` completed successfully: 17 native-v2 synthetic tests passed in 2.95 seconds, and its separate protocol was locked before any VAL/TEST features. The first attempt, `2175967`, remains preserved as FAILED (missing `cv2`; arithmetic qualification was not reached). OpenCV is isolated under `subcell_dependencies_v1`; the pinned main environment is unchanged. Watcher CPU job `2176012` was submitted with `afterok:2176005`. It may request one A100 only after the complete 17,430-prediction main report and an empty global GPU queue. At that archived pre-launch observation, native-v2 GPU/VAL qualification and feature extraction had not run. Subsequently, all registered VAL gates passed; TEST extraction stopped at the unchanged input-range guard, as recorded above. The optional controller separately passed 17 synthetic scheduling/gate tests; these are distinct from the native-v2 17, main-source 50, historical source 27 and package 70 receipts, and overlap must not be summed.

## Scoring and diagnostic quality

Preserve the unchanged released public pixel benchmark (MAE, RMSE, maximum
absolute error and cosine). Report image metrics, protein-group means, pooled
scores and paired component-bootstrap differences separately. Its final
competition status remains unresolved; see [metric availability](metric_availability.csv)
and [conflicting contracts](CONTRACTS.md).

The fixed [secondary quality specification](kolf_metric_spec.json) also records:

- Full-grid and correctly masked MAE, RMSE, cosine and fixed Gaussian SSIM.
- Target-gradient MAE/RMSE/cosine; prediction and target edge energy, total
  variation and Laplacian energy; high-frequency residuals; intensity moments
  and out-of-range fractions. Sharper or noisier is not automatically better.
- Optional continuous nucleus/ER/microtubule association errors, explicitly
  localization proxies rather than official compartment or realism metrics.

Predictions are not clipped, rescaled or fitted for these diagnostics. Masked
metrics use actual selected-pixel counts; gradients require both endpoints in
the mask, and SSIM requires an entire 11×11 valid window. Undefined cosines,
empty stencils and zero-target-gradient ratios are `null`, without imputation.
Per metric, paired comparisons use the same defined images for all five models,
retain every group, and disclose common coverage. A group with no defined
common images leaves that aggregate contrast undefined.

Average image diagnostics within each protein, then weight all 14 proteins
equally. Use 10,000 paired bootstrap draws, RNG seed 17, resampling the 14 whole
independent split components. Do not count cells or seeds as proteins or claim
formal significance. Report aligned versus sequence-only within each family
and each adapter versus R0. Single sampling seed 17 cannot establish
within-cell variability, calibration or training-seed uncertainty.

The data are already examined TEST groups: these results are **exploratory**,
not independent confirmation or organizer-private leaderboard results.
Historical PEGASUS head-training compatibility and upstream pretraining overlap
remain unresolved. Describe the conditioning as modified-PEGASUS-informed.

## Completed broader capped CPU quality follow-up

**Job2176593 completed successfully** in one CPU segment, with 88,116 saved predictions verified and zero failed outputs. The source retains all seven models/controls across 12,588 images/1,049 groups/875 components. The 62 new-source tests and live CPU preflight passed. Original pixel-score tables remain unchanged; no SubCell or new image generation is included. [Secondary results](../results/broad_cap_quality_v1/README.md) contain all metrics and coverage, including 264 partially defined paired contrasts rather than treating missing metric support as failed images.


## Qualification evidence and current limits

The previous public-package suite passed **70 CPU tests**. The refreshed package adds result-table and command-line checks; its exact current test receipt is recorded in [verification metadata](../provenance/verification.json). The source diagnostic/report checkpoint passed **27 synthetic tests**, the deployed main source passed **50 tests inside Slurm CPU job 2175852**, and the broader capped source passed **62 tests** and its live CPU preflight. These are separate, potentially overlapping receipts and are not summed. Synthetic fixtures do not establish GPU image quality. Both core reports completed and their saved results, source hashes, producer accounting and coverage were independently audited. The optional SubCell failure remains explicit.

Official output/scoring authority, biological formulas/calibration/weights,
frozen upstream head-training fidelity, hidden-sequence cold-feature behavior,
and actual L4 deployment qualification remain unresolved. Extra-source leads
require original image/mask provenance, exact antibody/sequence identity and
gene/sequence/homology/FOV ancestry audits before admission. No graphs or raw
upstream source documents are added to this package.
