# DREAM Applied Genomics

Protein-conditioned fluorescence image prediction using frozen **ProtiCelli**, a learned sequence/modified-PEGASUS bridge, and selective image self-attention LoRA. Unchanged pretrained **CELL-Diff** and TRAIN-only templates provide reference models.

**Latest completed results: 28 November 2026.** The main focus is **KOLF-domain prediction and complementary image-quality diagnostics**. The broader capped benchmark is a secondary generalization check. Both requested core analyses completed with zero failed outputs; the separate optional SubCell comparison is **blocked**, and no completed SubCell score is presented.

## Main results: KOLF and image quality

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

[Main KOLF tables, interpretation and provenance](results/kolf_full_v1/README.md) · [Completed evaluation protocol](competition/KOLF_EVALUATION.md)

## Secondary objective: broader generalization

The completed **12-image-per-protein capped TEST** covers **12,588 images / 1,049 protein groups / 875 independent components** and all seven models/controls. CPU job `2176593` verified **88,116 saved predictions** and added the same full-grid/masked quality formulas. Original pixel-score tables remain unchanged. R0 remains stronger overall on capped public pixel score, masked RMSE and masked SSIM; the adapted-model advantage on KOLF does not establish the same advantage across HPA-dominated data.

[Broader capped quality tables](results/broad_cap_quality_v1/README.md) · [Preserved original capped pixel report](results/capped_test_12/README.md) · [Full validation](results/validation/README.md)

The two evaluations come from the same frozen public challenge training release. The broader benchmark is a generalization check, not a newly independent external validation dataset. The 116,082-image uncapped expansion remains **incomplete and stopped**; no full-uncapped result is claimed.

## Completion and remaining limits

- KOLF producers `2175899_0–4`, report `2183905` and finalizer `2183906`: completed successfully.
- Broad capped quality job `2176593`: completed successfully in one CPU segment.
- Optional SubCell job `2184524`: its source/weight/numerical VAL gates passed, but extraction stopped when an unchanged finite L-PG prediction contained values above the locked [0,1] support range (first observed maximum 1.035966). Finalizer `2184525` reported failure. Partial feature caches are preserved; no partial model comparison is published. No clipping or tolerance relaxation was used.
- Pixel/SSIM/gradient/reference-association diagnostics are not the confirmed official four-dimension DREAM score. One seed does not measure within-cell stochastic variability. Within-image standard deviation measures intensity contrast, not learned stochastic or cell-to-cell variability. Authoritative output/scoring contract, L4/offline/cold-input qualification, upstream overlap and historical head-training compatibility remain unresolved.

No graphs, figures or image galleries are included. [Result index](results/README.md) · [Completion audit and resource notes](results/kolf_full_v1/README.md) · [Competition readiness](competition/README.md)

## Environment

The recorded GPU runtime uses **Python 3.10.22, PyTorch 2.5.1+cu121 (CUDA 12.1), Diffusers 0.33.1, Transformers 4.46.3 and NumPy 1.26.4**. The saved-results viewer needs only Python 3.10+.

See [environment and setup](environments/README.md) for hardware/resource details, [environment.yml](environment.yml), [pinned GPU requirements](requirements-gpu.txt), and the distinction between archived runtime evidence and the current full installed-package inventory.

## Quick start

Read and verify the saved results with Python 3.10 or newer; no GPU or extra packages are required:

```bash
git clone https://github.com/oreo245/DREAM-applied-Genomics.git
cd DREAM-applied-Genomics
python dream_results.py --scope kolf-main --quality --verify
python dream_results.py --scope kolf-main
python dream_results.py --scope broad-cap-quality --quality
python dream_results.py --scope capped-test-12
python dream_results.py --scope validation
python dream_results.py --quality --model L-PG --model L-SEQ --format json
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
results/kolf_full_v1/      MAIN KOLF pixel and image-quality results
results/broad_cap_quality_v1/ SECONDARY broader quality/generalization
results/validation/       Preserved full validation tables
results/capped_test_12/   Preserved capped pixel-score tables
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

Upstream software, model weights and data retain their own terms. Exact pinned sources are recorded in [provenance/upstream_sources.json](provenance/upstream_sources.json).

Source projects: [ProtiCelli](https://github.com/CellProfiling/ProtiCelli), [CELL-Diff](https://github.com/BoHuangLab/CELL-Diff), [PEGASUS](https://github.com/DSIMB/PEGASUS), and the [DREAM participant/scoring implementation](https://github.com/cm4ai-anvil-dream-challenge/anvil-dream-participant). The exact code and result identities are recorded under [provenance](provenance/README.md).
