# Explicit local contract profiles

`synapse_png` checks the current Synapse PNG-input/uint8PNG-output description.
`github_tiff` checks the current GitHub description, including supported float32
TIFF inputs/output. Both operate on aligned single-channel512x512 fields.
Neither profile is silently selected as authoritative.

The checker validates unique opaque prediction IDs, exact output coverage,
localized reference channels, optional binary masks and delivered FASTA structure.
Model-scope support (single canonical sequence, length1–2048) is reported separately
from valid delivery. Unsupported cases are explicit; no truncation or isoform
substitution occurs. IDs are used only for safe output naming, never protein or
cell-line inference. There are no network calls in the checker.

Input fields are `prediction_id`, `microtubules_image`, `nucleus_image`, `er_image`,
`fasta_file`, and optional `mask_image`. Unknown target-channel fields are rejected.

Encoding accepts an original-grid finite FP32 prediction in the research's unit
scale. PNG uses fixed clipping to[0,1], multiplication by255 and nearest ties-to-even
rounding; clipping/quantization diagnostics are returned. It does not fit gains
from target/reference/prediction maxima. TIFF preserves original FP32 values,
including values outside[0,1]. Neither encoder masks the predicted image or
overwrites existing files. Input arrays are unchanged.

```bash
python competition/contract_check.py encode --array prediction.npy --prediction-id sample-001 --output-dir predictions --profile github_tiff
```

PNG quantization/clipping is an explicit output representation change. These
synthetic interface tests do not establish end-to-end image parity, official
scoring equivalence or GPU/container qualification. Original scientific arrays
and scores remain unchanged.

Sources: [Synapse submission format](https://www.synapse.org/Synapse:syn77349038/wiki/643946)
and [versioned GitHub contract](https://github.com/cm4ai-anvil-dream-challenge/anvil-dream-participant/blob/90c8baf6cabd7bcacade0adb20e5c51a9b77901e/docs/contract.md).
