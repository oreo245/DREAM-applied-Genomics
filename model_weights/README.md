# Inference-only adapter weights

These four files export the completed full-data endpoints. They contain only learned FP32 bridge tensors and, for L variants, rank-8 LoRA factors. They do not include optimizer, scheduler, scaler, RNG state, upstream DiT/VAE weights or sequence/PEGASUS backbones.

| File | Bridge parameters | LoRA parameters | Required features |
|---|---:|---:|---|
| [B-PG.pt](B-PG.pt) | 576,896 | 0 | Sequence + normalized aligned modified-PEGASUS |
| [B-SEQ.pt](B-SEQ.pt) | 576,896 | 0 | Sequence |
| [L-PG.pt](L-PG.pt) | 576,896 | 196,608 | Sequence + normalized aligned modified-PEGASUS |
| [L-SEQ.pt](L-SEQ.pt) | 576,896 | 196,608 | Sequence |

[normalization.json](normalization.json) is copied byte-for-byte from the unchanged normalizer fit on 9,818 TRAIN sequences. Its hash is recorded in [checkpoints.json](checkpoints.json), alongside exported-file hashes, original checkpoint hashes and individual tensor hashes. No normalization was refitted.

Every exported tensor was reloaded and checked bitwise against its original checkpoint, and CPU bridge outputs were bitwise equal. Load an adapter without loading any upstream model:

```bash
python examples/inspect_adapter.py --model L-PG
```

From Python at the repository root:

```python
from helper_scripts.adapter_weights import load_adapter
bridge, bundle = load_adapter('L-PG')
# bundle['lora'] contains the factors for the matching pinned ProtiCelli DiT.
```

Format: `dream-inference-adapter-v1`. This is a separately identified export, not a replacement for the original registered training checkpoint. The original research guard still requires its original checkpoint hash. GPU/image parity and deployment qualification were not rerun for these new containers. End-to-end archival reproduction continues to use the preserved original checkpoint files and guarded source.

Frozen parent tensor identities are included in each bundle. Acquire upstream weights under their own terms. Adapter-export availability does not resolve upstream checkpoint-license or deployment questions.
