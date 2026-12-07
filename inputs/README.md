# Inputs

The protein-conditioned predictor uses three observed reference channels in this order: **microtubules, nucleus, ER**. Each input starts on the original512x512 DREAM grid. Unknown protein-target pixels never determine inference normalization gains or conditioning.

| Feature | Shape | Meaning |
|---|---|---|
| H | `[B,L,1280]` FP32 | Frozen residue-aligned CELL-Diff sequence features; special tokens removed |
| D | `[B,L,4]` FP32 | Original TRAIN-normalized modified-PEGASUS descriptors |
| Availability | `[B,L,4]` Boolean | Per-residue available descriptor channels |
| Residue mask | `[B,L]` Boolean | Valid amino-acid positions, excluding padding |
| Noise level | Actual EDM sigma/c_noise | Stage-aware bridge input at every native denoiser call |

Descriptor order: mean_RMSF, mean_STD_PHI, mean_STD_PSI, mean_MEAN_LDDT. All four ensemble members and the original descriptor semantics are retained. Supported sequences have1–2048 residues; no silent truncation is allowed. SEQ arms ignore descriptor inputs while retaining the matched bridge graph.

Preprocessing A maps DREAM's documented0.0941867um/pixel to the ProtiCelli0.1067um/pixel working grid, resizes512 to452, pads30pixels per edge to512 and uses the fixed native range transform. Predictions return through the corresponding crop/resize to the original512 grid; interpolation is not lossless. This preserves the executed pipeline, rather than asserting that original checkpoint training normalization has been historically established.

The examples use synthetic feature tensors only. Raw images, cached feature arrays, external backbones and unknown TEST targets are not bundled.
