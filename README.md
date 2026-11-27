# DREAM Applied Genomics

Protein-conditioned fluorescence image prediction using frozen **ProtiCelli**, a learned sequence/modified-PEGASUS bridge, and selective image self-attention LoRA. Unchanged pretrained **CELL-Diff** and TRAIN-only image templates provide reference models.

**Latest snapshot: 27 November 2026. Full training, full validation and capped local TEST are complete. Full uncapped TEST is not run.**

## Results

The capped TEST contains **12,588 images across 1,049 protein groups**, with up to 12 images per group. All seven models cover the same images. The completed scorer reopened **88,116 saved predictions**. Higher scores are better.

| Model | Description | Protein mean | 95% interval | Pooled score |
|---|---|---:|---|---:|
| B-PG | ProtiCelli + bridge + aligned modified-PEGASUS | 0.494921 | [0.490168, 0.499519] | 0.511619 |
| B-SEQ | ProtiCelli + sequence-only bridge | 0.495738 | [0.490991, 0.500342] | 0.512242 |
| L-PG | ProtiCelli + bridge + LoRA + aligned modified-PEGASUS | 0.500024 | [0.495378, 0.504516] | 0.517433 |
| L-SEQ | ProtiCelli + sequence-only bridge + LoRA | 0.497645 | [0.492968, 0.502128] | 0.515068 |
| R0 | Unchanged pretrained CELL-Diff | **0.531403** | [0.528677, 0.534083] | **0.542999** |
| TRAIN-MEAN | Image-weighted global TRAIN template | 0.503985 | [0.500540, 0.507349] | 0.520562 |
| TRAIN-NEAREST | Frozen sequence-nearest TRAIN protein template | 0.499757 | [0.496250, 0.503174] | 0.504190 |

**R0 is strongest overall.** L-PG is strongest among the locally adapted ProtiCelli models, but remains below R0 and TRAIN-MEAN on protein mean. The prespecified B-PG minus B-SEQ difference is **−0.000817**; L-PG minus L-SEQ is **+0.002379**. PEGASUS effects therefore differ by adaptation family. R0 uses a different pretrained generator, so its comparison does not isolate the effect of local adaptation alone.

| Completed evaluation | Coverage | Tables and details |
|---|---|---|
| Full validation, development cohort | 114,405 images/model; 1,040 protein groups; four adapted models | [Validation results](results/validation/README.md) |
| Capped local TEST | 12,588 images/model; 1,049 protein groups; seven models | [Capped TEST results](results/capped_test_12/README.md) |
| Full uncapped local TEST | 116,082 images in the frozen roster; **not evaluated in full** | [Current status](results/README.md) |

All metric components, paired differences, intervals and per-protein scores are linked from the results folders. Intervals resample **875 whole homology/image-ancestry components**, retaining related proteins and images together, with 10,000 bootstrap draws. This study has one training seed, 17; these intervals do not quantify training-seed variability. These are local public-data holdouts, not organizer-private DREAM leaderboard scores. [Evaluation details](docs/evaluation.md).

## Environment

The recorded GPU runtime uses **Python3.10.22, PyTorch2.5.1+cu121 (CUDA12.1), Diffusers0.33.1, Transformers4.46.3 and NumPy1.26.4**. The saved-results viewer needs only Python3.10+.

See [environment and setup](environments/README.md) for hardware/resource details, [environment.yml](environment.yml), [pinned GPU requirements](requirements-gpu.txt), and the distinction between archived runtime evidence and the current full installed-package inventory.

## Quick start

Read and verify the saved results with Python 3.10 or newer; no GPU or extra packages are required:

```bash
git clone https://github.com/oreo245/DREAM-applied-Genomics.git
cd DREAM-applied-Genomics
python dream_results.py --scope capped-test-12 --verify
python dream_results.py --scope validation
python dream_results.py --model L-PG --model L-SEQ --format json
```

The results command displays completed tables; it performs no model inference, target scoring, training or job submission.

For the model components and CPU examples:

```bash
python -m pip install -e '.[model,test]'
python examples/inspect_adapter.py --model L-PG
python examples/inspect_bridge.py
python -m pytest -q
```

The model examples inspect an adapter or use synthetic conditioning tensors. They produce text only. CUDA image generation still requires separately acquired upstream source/weights and the original qualified pipeline; see [reproduction](docs/reproduction.md).

## Code organization

```text
dream_results.py          Display the completed tables
md_cell_diff/             Current conditioning, LoRA, preprocessing and batching code
helper_scripts/           Package verification and inference-adapter loading
examples/                 Small CPU and saved-result examples
inputs/                   Reference-channel and protein-feature contract
outputs/                  Description of example outputs
model_weights/            Four inference-only adapters and frozen TRAIN normalizer
training/                 Completed training protocol and source locations
configs/                  Frozen numeric settings for this study
results/validation/       Completed full validation tables
results/capped_test_12/   Completed capped TEST tables
provenance/               Source, artifact and package hashes
tests/                    Model-contract and package checks
```

The layout follows the simple code/examples/inputs/outputs/weights organization of [ProteinMPNN](https://github.com/dauparas/ProteinMPNN). ProteinMPNN is an organization reference; it is not a model dependency here. Figures, plots and image galleries are omitted.

## Models and training

All four adapted models start from matched fresh local modules on the same pretrained ProtiCelli weights. Each completes one committed pass over **1,029,569 TRAIN images**, with **205,914 optimizer updates**, effective batch five, and seed 17. The bridge has **576,896 parameters**. L variants add **196,608 rank-8 LoRA parameters** on image self-attention Q/V projections in DiT blocks 18–23. Original DiT parameters, VAE, sequence encoder and all four PEGASUS members stay frozen.

TRAIN augmentation is a shared D4 rotation/flip of all image channels and masks before physical preprocessing/VAE encoding. No brightness, hue or contrast augmentation is used. The native objective is weighted clean-latent EDM; adapted sampling is FP32 native Euler EDM50. R0 uses FP32 CELL-Diff DDIM50. [Training details](training/README.md), [weights](model_weights/README.md), [numeric configuration](configs/latest_study.json).

## Scope and remaining work

- The conditioning system is **modified-PEGASUS-informed**. Historical released-head training-preprocessing compatibility remains unresolved; upstream pretraining overlap is unknown.
- Preprocessing A is preserved. Original released ProtiCelli training-normalization provenance remains unresolved; this repository does not claim that evidence gap is solved.
- Research used qualified A100 hardware. L4 and under-32-GB deployment qualification remain separate work.
- A later full TEST extends this capped cohort and reuses its exact predictions. It is not an independent confirmation. Full-cohort pooled statistics and uncertainty must be recomputed together.

No remaining evaluation is launched by this package. Historical datasets, checkpoints, prediction arrays and failed diagnostics remain intact in the research archive. This folder contains the latest useful code, compact inference adapters and numeric results.

## Sources and licenses

Original local code retains its [MIT license](LICENSE). Upstream software, model weights and data retain their own terms; see [third-party notices](THIRD_PARTY_NOTICES.md) and [pinned sources](provenance/upstream_sources.json).

Source projects: [ProtiCelli](https://github.com/CellProfiling/ProtiCelli), [CELL-Diff](https://github.com/BoHuangLab/CELL-Diff), [PEGASUS](https://github.com/DSIMB/PEGASUS), and the [DREAM participant/scoring implementation](https://github.com/cm4ai-anvil-dream-challenge/anvil-dream-participant). The exact code and result identities are recorded under [provenance](provenance/README.md).
