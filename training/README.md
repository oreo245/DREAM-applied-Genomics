# Completed full-data training

All four fixed endpoints—B-PG, B-SEQ, L-PG and L-SEQ—completed one committed pass over 1,029,569 TRAIN crops. Each has 205,914 updates, seed17, global batch5 (one crop per rank on five GPUs), and identical image exposure/D4/noise schedules. No endpoint was selected on TEST.

| Setting | Frozen value |
|---|---|
| Precision | FP32 |
| Objective | Native weighted clean-latent EDM |
| Optimizer | AdamW, betas0.9/0.999, epsilon1e-8, weight decay0.01 |
| Bridge learning rate | 1e-4 |
| LoRA learning rate | 1e-5 |
| Schedule | Linear exposure warmup for20 valid images, then constant |
| Gradient clipping | 1.0 |
| Bridge | H width1280; hidden128; four descriptor channels + availability; output512; stage-aware |
| LoRA in L variants | Rank8, alpha8, blocks18–23 image self-attention Q and V; 196,608 parameters |
| Frozen networks | Original DiT weights, VAE, sequence encoder and all four PEGASUS members |
| Augmentation | One deterministic uniformD4 rotation/flip per crop, shared by references, target and mask |
| Validation | Full fixed cohort, seed17, original512 grid, no random augmentation |

Gradients pass through the frozen denoiser to the trainable bridge; frozen does not mean detached. LoRA updates only its declared factors. Augmentation occurs before physical resampling and VAE encoding, not by rotating latents. Image intensities are not augmented.

Checkpoints persist optimizer/RNG state and committed sample cursors. A node failure replayed94 uncommitted L-SEQ updates; the restored committed trajectory still contains exactly one positive-weight contribution per TRAIN image. Historical failures and recovery evidence remain in the archive.

[configs/latest_study.json](../configs/latest_study.json) records the numeric protocol. [model_weights](../model_weights/README.md) contains the compact inference exports; original optimizer checkpoints stay archived.

The actual frozen DDP trainer is `helper_scripts/full_ddp_train.py` at source commit `5c0eaa2ce7e672582fe823e7acd0e411782ad39b`. It depends on the audited manifests, cache/normalizer, source locks, Slurm controller and original resource tree. It has not been copied here as a misleading standalone training script. [Reproduction and archive paths](../docs/reproduction.md).
