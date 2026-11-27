# Reproduction and archive

## What runs from this checkout

`dream_results.py` displays the exact saved CSV tables. `helper_scripts/verify_snapshot.py` verifies packaged hashes and coverage/paired-score consistency. It does not rescore images. Core modules and small CPU tests cover protein conditioning, preprocessing, selective LoRA and bounded sampler/RNG contracts. Inference-only adapter exports can be inspected on CPU.

The actual completed GPU evaluation was executed in the preserved source trees listed below. Full guarded entrypoints depend on original data manifests, external backbones, feature caches, signed source locks and hardware/runtime receipts. Copying them without those dependencies would not reproduce the experiment. This compact checkout does not claim a standalone end-to-end GPU/DREAM deployment runner.

## Preserved Skipjack locations

The following resources remain unchanged outside this GitHub folder:

```text
/weka/projects/jgray21/csu26/Genetics/
  md-cell-diff-full-data-v1/             Canonical trainer and scorer
  md-cell-diff-retained-inference-v1/    Memory-repaired retained inference
  md-cell-diff-capped-test12-v1/         Capped cohort contracts/reporting
  resources/proticelli_full_data_v1_20261116/
    training/                          Original checkpoints and exposure journals
    evaluation/val/                    Full validation predictions
    capped_test12_v1/evaluation/        Exact reusable capped predictions
    cache/                             Qualified residue/descriptor features
    normalization.json                 Original full-TRAIN normalizer
    execution/retained_inference_v1/    Jobs, producing profiles and completion receipts
```

On Skipjack, inspecting completed receipts is read-only:

```bash
python -m json.tool /weka/projects/jgray21/csu26/Genetics/resources/proticelli_full_data_v1_20261116/execution/retained_inference_v1/completion_receipt.json
```

No command in the examples submits Slurm jobs or releases uncapped TEST.

## Required external assets for image generation

- Pinned ProtiCelli source, original DiT/VAE weights, and installed diffusers dependencies.
- Pinned CELL-Diff source/backbones and R0 weights.
- The exact qualified sequence and modified-PEGASUS residue caches, all four ensemble members, and unchanged training-only normalizer.
- Organizer DREAM reference-channel images and the original512 output mapping; evaluation additionally requires the correct target/mask and frozen sample/group/component identities.
- Original signed model/runtime/hardware/scoring provenance. Research64GiB allocations do not certify L4 or under32GB deployment inference.

The model components are original code copied from retained source commit `f38a77ac9db4e17127b8e6e0f63551dcc3b31bfe`. Training/canonical-scoring commit is `5c0eaa2ce7e672582fe823e7acd0e411782ad39b`; capped evaluation source commit is `ff9ee175cab8bcf92e91761e57ef74256ebb5bd0`. [Pinned upstream sources](../provenance/upstream_sources.json) and [model source hashes](../provenance/model_source.json) identify exact dependencies.

CPU contract tests and bitwise adapter export checks are package verification. They do not establish GPU numerical parity on new hardware, whole-image parity for newly exported containers, historical head-training compatibility, or competition deployment qualification.

## Python/CUDA environment

See [environment and installation](../environments/README.md) for recorded versions, setup recipes, package inventory and hardware/provenance limits.
