# Competition readiness and completed results

**28 November 2026:** core KOLF and broader capped quality analyses completed cleanly. [Main KOLF results](../results/kolf_full_v1/README.md) lead this repository; [broader capped generalization](../results/broad_cap_quality_v1/README.md) is secondary. The optional SubCell comparison is blocked by its fixed input-range guard after passing VAL numerical checks. No complete feature result or official ranking is claimed.

The former launch/readiness snapshot below is preserved as context; current completion and limitations are in the linked result directories and readiness_status.json.

# Archived readiness audit

The user stopped the uncapped all-model expansion on 27November2026. All five
GPU workers saved their current chunks and exited0; the coordinator was canceled
first, preventing automatic continuation. No predictions were deleted. The full
116,082-image evaluation is **incomplete**, and no full-cohort score is claimed.
See [scope change](scope_change.json). The user has now separately authorized
**all five frozen models on all 3,486 eligible KOLF TEST images**, within the
same 14 groups. Main CPU preflight **2175852 passed** (50 new-source tests), and the five
A100 tasks **2175899_0–4 were running at the archived snapshot**, coordinated by **2175900**. This package
snapshot reports launch state, not completed new KOLF scores. The inference
compute estimate is approximately **6–9 hours**, excluding final CPU scoring
and later queue/recovery delays. The full HPA/all-model sweep remains stopped.
[KOLF protocol, census and gates](KOLF_EVALUATION.md).

## Focused models and evidence

- **R0**: unchanged CELL-Diff, retained as the fixed reference.
- **L-PG**: adapted candidate nominated by its highest **full-VAL** protein mean
  among the four fixed adapted endpoints. TEST was not used to nominate it.
- **L-SEQ**: within-family control for the PEGASUS contribution.
- **B-PG and B-SEQ**: both frozen bridge-only endpoints, included in the newly
  authorized KOLF-only comparison so all four adapted variants are reported.

Keep the existing broad capped results for transparency; spend further validation
effort on the competition domain and deployment interface rather than completing
every HPA image for all variants. The official [data page](https://www.synapse.org/Synapse:syn77349038/wiki/643943)
states that grading targets KOLF2.1J cells.

| Model | Saved capped KOLF protein mean |
|---|---:|
| L-PG | 0.56892939 |
| L-SEQ | 0.56620725 |
| R0 | 0.55296548 |
| TRAIN-MEAN | 0.56482452 |

These point scores cover **43 images /14 protein groups /14 components**, use
the existing full-grid pixel benchmark and one sampling seed 17, and were exported
without rescoring. They are **not official competition scores** or proof of broad
KOLF generalization. All seven saved domain results are in [kolf_scores.csv](kolf_scores.csv).
The 14 KOLF VAL groups and14 KOLF TEST groups are disjoint; the cap covers the
TEST groups. More cells of those groups do not create more independent proteins.
[Split check](kolf_split_check.json).

## What matters next

| Priority | Current evidence and limit |
|---|---|
| Biological evaluation | Official descriptions emphasize Location, Arrangement, Realism and Variability. Exact final formulas/calibration/weights are not established by the inspected public release. |
| Output contract | Synapse specifies uint8PNG with masked scoring; the current public GitHub contract specifies float32TIFF and full-grid scoring. Authority remains unresolved. |
| Repeated sampling | Current capped results use one draw/seed per cell; this cannot measure within-cell stochastic variability. |
| Deployment | Target is8CPUs, 32 GB host RAM, oneL4 with 24 GB VRAM and75 GB SSD, offline. No actual L4 was advertised in the checked Skipjack inventory. |
| Hidden sequences | Known-cache inference does not qualify on-demand unseen-sequence H/D generation. Single-record canonical sequences through2048 are the currently qualified model scope; no hidden-input guarantee establishes that all requests fit it. |

All eight public benchmark Python files match the research-pinned scorer byte
for byte. Its MAE/RMSE/maximum-error/cosine combination does not implement the
announced four biological dimensions. [Metric availability](metric_availability.csv),
[metric evidence](metrics_readiness.json), [benchmark hashes](public_benchmark_comparison.json).
Descriptions cover inspected public artifacts; private organizer implementations
remain unknown.

Masked validation diagnostics are feasible, but must use the **actual mask pixel
count**. Zeroing pixels outside a mask and retaining the public scorer's fixed
512x512 denominator would distort results. Such a diagnostic must retain its
own label rather than be presented as the final official score. The authorized KOLF TEST follow-up is a fixed exploratory report of all five
models, with a locked diagnostic specification and no tuning or TEST-based
model selection. Future method development should use frozen **VAL**.

## Implemented local tools

[contract_check.py](contract_check.py) checks localized inputs/outputs and encodes
predictions under two explicitly named source profiles. It has **no default
profile**, no predictor, no target scoring and no submission client.

```bash
python competition/contract_check.py check-inputs --inputs-manifest inputs.json --profile synapse_png
python competition/contract_check.py check-outputs --inputs-manifest inputs.json --output-dir predictions --profile synapse_png
python -m pytest -q tests/test_competition_contract.py
```

Use `github_tiff` explicitly to check the conflicting GitHub profile. See
[contract details](CONTRACTS.md). These tools were verified on synthetic fixtures;
they do not resolve which source the organizer will enforce.

## Deployment evidence

Inventoried numeric assets alone occupy approximately **6.860 GB forR0**,
**32.550 GB forL-PG**, and **8.718 GB forL-SEQ**. These are lower bounds from
existing verified hashes/file sizes, not a measured container footprint. They
exclude operating-system/packages, temporary cold-feature storage and prediction
outputs. [Deployment inventory](deployment_readiness.json),
[asset list](asset_inventory.json).

Cached A100 inference peaks are useful evidence, but do not certify L4 runtime,
cold-feature host memory, 75 GB deployment storage or output/scoring compatibility.
[A100 evidence](a100_memory_evidence.json), [hardware availability](hardware_availability.json).
No paid cloud resources were launched. Historical PEGASUS head-training fidelity,
upstream overlap and any unresolved weight-eligibility issues remain unchanged.

## Remaining external questions

[Organizer clarification draft](ORGANIZER_CLARIFICATIONS.md) records the concrete
documentation gaps. It has **not been sent**. Raw official documents are retained
in the private audit; [official_sources.json](official_sources.json) records URLs,
timestamps and hashes. No plots, model retraining, publication or DREAM submission
were performed by this readiness work.
