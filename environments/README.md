# Environment and installation

## Saved-results viewer

`dream_results.py` and the package verifier use the Python standard library only. Python3.10 or newer is sufficient. They do not require PyTorch, CUDA or a GPU.

```bash
python dream_results.py --scope capped-test-12 --verify
```

## Recorded research runtime

The archived qualification receipts for all five neural models record the same core runtime:

| Component | Recorded version |
|---|---|
| Python | 3.10.22, CPython, x86_64 |
| PyTorch | 2.5.1+cu121 |
| PyTorch CUDA build | 12.1 |
| Diffusers | 0.33.1 |
| Transformers | 4.46.3 |
| NumPy | 1.26.4 |
| Pillow | 11.0.0 |
| fair-esm | 2.0.0 |
| tifffile | 2024.9.20 |

[recorded_runtime.json](recorded_runtime.json) preserves those fields and source hashes. Qualification used NVIDIA A100-SXM4-80GB GPUs and AMD EPYC7443 CPUs. Actual capped-TEST production platform strings and worker memory limits are also exported from the producing profiles; qualification hardware must not be assumed to describe every production host. The CUDA build number does not identify the NVIDIA driver. These particular archived runtime fields do not establish an exact driver version.

Research training used five GPUs,50 CPUs and240G host RAM per training allocation. Retained inference used up to five concurrent one-GPU workers, each with12 CPUs and64GiB host RAM. Model arithmetic was FP32. A100 research results do not certify L4 or under32GB deployment inference.

## CPU component examples

At the repository root, using a separate Python3.10 environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[model,test]'
python examples/inspect_adapter.py --model L-PG
python examples/inspect_bridge.py
python -m pytest -q
```

The examples inspect saved adapters or synthetic conditioning and produce text only. Tests involving optional upstream ProtiCelli source may skip when it is absent. Running component tests on another platform does not establish image-generation numerical qualification there.

## GPU research reconstruction

The recipe pins the research Python version and the directly used package versions. From the repository root:

```bash
conda env create -f environment.yml
conda activate dream-genomics-research
```

Alternatively, inside an existing Python3.10.22 environment:

```bash
python -m pip install -r requirements-gpu.txt
python -m pip install -e . --no-deps
```

The NVIDIA host driver must support the CUDA12.1 PyTorch build; driver installation is external to these files. Upstream ProtiCelli/CELL-Diff source, weights, qualified feature caches and scientific manifests are also separate dependencies. Use the exact revisions in [upstream_sources.json](../provenance/upstream_sources.json), including ProtiCelli `a3575c6addb0ef2ef1a9b6067d77ea3f5f59a65e`. A generic package with the same version string is not proof of matching source. See [reproduction](../docs/reproduction.md) for the preserved guarded pipeline. This recipe alone is not a standalone image-inference runner.

## Provenance limits

[installed_packages_snapshot.json](installed_packages_snapshot.json) inventories all distributions in the existing research interpreter when this documentation was prepared. The direct requirements match that installed environment, and their historical core subset matches archived runtime receipts. The complete transitive historical environment was not recorded by those receipts, so this inventory is not presented as a full historical lockfile. The YAML/requirements files are reconstruction recipes, not a container image, driver lock or proof of a fresh successful installation on new hardware.

No packages were installed into or upgraded in the scientific environment by this documentation change. No training, image scoring, GPU jobs, plots or graphs were run.
