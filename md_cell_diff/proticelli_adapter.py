"""Minimal native-label override for pinned CellProfiling/ProtiCelli.

The upstream ProtiCelli DiT source is GPL-3.0-only. This module adapts its public
conditioning interface without copying its transformer implementation. Its
CombinedTimestepLabelEmbeddings calculation follows the installed, pinned
diffusers implementation: timestep_embedder(time_proj(t)) + label_component.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
import json
from types import SimpleNamespace

import torch
from torch import nn


class UnsupportedConditioningContract(ValueError):
    pass


class _PureLabelOverride(nn.Module):
    """Preserve registered state keys and native computations; bypass ID lookup."""

    def __init__(self, native):
        super().__init__()
        for name in ("time_proj", "timestep_embedder", "class_embedder"):
            if not hasattr(native, name):
                raise UnsupportedConditioningContract("Unknown diffusers combined embedding layout: " + name)
            setattr(self, name, getattr(native, name))
        object.__setattr__(self, "_native", native)
        object.__setattr__(self, "_condition", ContextVar("proticelli_protein_override", default=None))
        self.train(native.training)

    @contextmanager
    def use(self, embedding):
        token = self._condition.set(embedding)
        try:
            yield
        finally:
            self._condition.reset(token)

    def forward(self, timestep, class_labels, hidden_dtype=None):
        override = self._condition.get()
        if override is None:
            return self._native(timestep, class_labels, hidden_dtype=hidden_dtype)
        # Preserve the order and casts of diffusers' native implementation.
        timesteps_proj = self.time_proj(timestep)
        timesteps_emb = self.timestep_embedder(timesteps_proj.to(dtype=hidden_dtype))
        if override.shape != timesteps_emb.shape:
            raise ValueError("Protein embedding override shape does not match native label component")
        return timesteps_emb + override.to(device=timesteps_emb.device, dtype=timesteps_emb.dtype)


class ProtiCelliAdapter:
    """A frozen DiT whose pure protein term can be replaced at every call.

    Cell-line IDs are always valid upstream null row zero. The complete
    pretrained cell-line/noise branch is retained. Sequence-mode protein IDs
    are ignored before any lookup, including arbitrary unfamiliar identifiers.
    """

    def __init__(self, dit):
        config = dit.config
        norm_type = config.get("norm_type") if isinstance(config, dict) else config.norm_type
        if norm_type != "ada_norm_zero_continuous":
            raise UnsupportedConditioningContract(
                "Sequence transplant requires verified continuous AdaLN; checkpoint is " + str(norm_type))
        blocks = list(dit.transformer_blocks)
        if not blocks or any(getattr(block, "norm_type", None) != norm_type for block in blocks):
            raise UnsupportedConditioningContract("Every block must consume continuous conditioning")
        self.dit = dit
        if isinstance(dit.emb_protein_labels, _PureLabelOverride):
            self.embedding = dit.emb_protein_labels
        else:
            self.embedding = _PureLabelOverride(dit.emb_protein_labels)
            dit.emb_protein_labels = self.embedding
        table = self.embedding.class_embedder.embedding_table
        self.output_dim = table.embedding_dim
        self.dit.eval().requires_grad_(False)

    def label_component(self, protein_labels):
        labels = torch.as_tensor(protein_labels, device=self.embedding.class_embedder.embedding_table.weight.device,
                                 dtype=torch.long).reshape(-1)
        with torch.no_grad():
            # Eval bypasses diffusers' separate CFG dropout row. Upstream
            # ProtiCelli's explicit null is row zero, retained below.
            return self.embedding.class_embedder(labels).detach()

    def null_component(self, batch_size):
        return self.label_component(torch.zeros(batch_size, dtype=torch.long))

    def raw_forward(self, model_input, c_noise, protein_embedding_override=None, *,
                    protein_labels=None, mode="sequence", dropout_mask=None,
                    cell_line_labels=None):
        if mode not in ("sequence", "identity", "null"):
            raise ValueError("Unknown protein-conditioning mode")
        batch = model_input.shape[0]
        null_ids = torch.zeros(batch, dtype=torch.long, device=model_input.device)
        if cell_line_labels is not None and torch.any(torch.as_tensor(cell_line_labels) != 0):
            raise ValueError("Primary comparison requires null cell-line conditioning")
        labels = null_ids
        if mode == "identity":
            if protein_embedding_override is not None or protein_labels is None:
                raise ValueError("Identity mode requires audited IDs and no override")
            labels = torch.as_tensor(protein_labels, device=model_input.device, dtype=torch.long).reshape(-1)
            if labels.shape != null_ids.shape:
                raise ValueError("Identity labels must match batch")
        elif mode == "null":
            if protein_embedding_override is not None:
                raise ValueError("Null mode does not accept a sequence override")
        else:
            if protein_embedding_override is None:
                raise ValueError("Sequence mode requires a protein embedding override")
            if dropout_mask is not None:
                # True = keep the sequence component, matching prepare_model_inputs.
                keep = torch.as_tensor(dropout_mask, device=model_input.device, dtype=torch.bool).reshape(batch, 1)
                protein_embedding_override = torch.where(keep, protein_embedding_override,
                                                         self.null_component(batch))
        # Frozen parameters remain frozen; autograd through the generator to
        # the bridge condition is deliberately enabled during bridge training.
        self.dit.eval()
        with self.embedding.use(protein_embedding_override):
            output = self.dit(model_input, c_noise, protein_labels=labels,
                              cell_line_labels=null_ids, encoder_hidden_states=None)
        return output.sample if hasattr(output, "sample") else output[0]

    def sampling_model(self, provider=None, *, mode="sequence", protein_labels=None):
        adapter = self

        class SamplingModel:
            def __call__(self, model_input, timestep, **kwargs):
                # Upstream passes c_noise for actual sigma_hat, including
                # every corrector call. Never cache a stage-aware vector.
                override = provider(timestep) if provider is not None else None
                ids = protein_labels if protein_labels is not None else kwargs.get("protein_labels")
                result = adapter.raw_forward(model_input, timestep, override,
                    protein_labels=ids, mode=mode,
                    cell_line_labels=kwargs.get("cell_line_labels"))
                return SimpleNamespace(sample=result)

        return SamplingModel()


def load_official_backend(checkpoint_dir, vae_dir, device="cuda", *, restore_vae=True):
    """Restore exactly unet lineage; no silent raw/EMA fallback or random rows."""
    from proticelli.model import Model
    import safetensors.torch  # Explicit submodule import for diffusers' file loader.
    checkpoint_dir = Path(checkpoint_dir)
    config_path = checkpoint_dir / "unet" / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError("Pinned inference unet checkpoint is required: " + str(config_path))
    metadata = checkpoint_dir / "proticelli_checkpoint.json"
    if metadata.exists() and json.loads(metadata.read_text()).get("inference_subfolder", "unet") != "unet":
        raise UnsupportedConditioningContract("Metadata selects a different lineage; explicit source lock required")
    actual = json.loads(config_path.read_text())
    if actual.get("norm_type") != "ada_norm_zero_continuous":
        raise UnsupportedConditioningContract("Downloaded checkpoint is not continuous; reproduce native baseline separately")
    native = Model(checkpoint_dir=str(checkpoint_dir), vae_dir=str(vae_dir), device=device, dtype="float32")
    from proticelli.models.dit import DiTTransformer2DModel
    # One checkpoint/model allocation; capture and reject silent random/missing
    # initialization rather than inferring restoration from a successful load.
    dit, loading = DiTTransformer2DModel.from_pretrained(str(checkpoint_dir),
        subfolder="unet", output_loading_info=True, low_cpu_mem_usage=True,
        torch_dtype=torch.float32)
    for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        if loading.get(key):
            raise UnsupportedConditioningContract("Checkpoint restoration is incomplete: " + str(loading))
    native._model = dit.to(device=native.device, dtype=torch.float32).eval().requires_grad_(False)
    native._proticelli_loading_information = loading
    adapter = ProtiCelliAdapter(native.model)
    if restore_vae:
        from diffusers import AutoencoderKL
        vae, vae_loading = AutoencoderKL.from_pretrained(str(vae_dir),
            output_loading_info=True, low_cpu_mem_usage=True, torch_dtype=torch.float32)
        for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
            if vae_loading.get(key):
                raise UnsupportedConditioningContract("VAE restoration is incomplete: " + str(vae_loading))
        native._vae = vae.to(device=native.device, dtype=torch.float32).eval().requires_grad_(False)
        native._proticelli_vae_loading_information = vae_loading
    return native, adapter


def qualify_native_override(native, adapter, reference_latents, protein_labels, *,
                            seed=17, forward_sigmas=(.002, .5, 80.), steps=50,
                            atol=1e-6, rtol=1e-5):
    """Real native-label/override parity on raw outputs and decoded EDM images.

    TRAIN/VAL sentinels only. The caller supplies the SAME already-encoded
    reference latents for both paths, isolating the conditioning interface.
    Fixed tolerances must be locked before invocation and never relaxed after
    a failure. This helper performs real inference; synthetic tests alone do
    not authorize training. Metadata such as names is deliberately not used.
    """
    from proticelli._sampling import sample_edm
    from proticelli.utils.edm_utils import edm_clean_image_to_model_input
    if steps != 50:
        raise ValueError("The first fixed study requires native EDM50")
    device = reference_latents.device
    if reference_latents.dtype != torch.float32:
        raise ValueError("Qualification requires FP32 reference latents")
    labels = torch.as_tensor(protein_labels, device=device, dtype=torch.long).reshape(-1)
    batch = reference_latents.shape[0]
    if labels.numel() != batch:
        raise ValueError("Qualification identity labels must match reference batch")
    override = adapter.label_component(labels)
    report = {"status": "RUNNING", "atol": atol, "rtol": rtol, "steps": steps,
              "precision": "float32", "sample_seed": seed, "raw_forward_checks": [],
              "native_reference": "same unet weights; explicit null cell-line; same reference latents",
              "historical_head_training_compatibility": "unresolved"}

    def check(a, b, name):
        ok = bool(torch.allclose(a, b, atol=atol, rtol=rtol))
        result = {"name": name, "pass": ok, "max_abs": float((a-b).abs().max()),
                  "bitexact": bool(torch.equal(a, b)), "shape": list(a.shape),
                  "finite": bool(torch.isfinite(a).all() and torch.isfinite(b).all())}
        if not result["finite"] or not ok:
            raise RuntimeError("Native conditioning override parity failed: " + str(result))
        return result

    with torch.no_grad():
        for sigma_value in forward_sigmas:
            generator = torch.Generator(device=device).manual_seed(seed)
            noisy = torch.randn((batch, 16, *reference_latents.shape[-2:]),
                                 generator=generator, device=device, dtype=torch.float32)
            sigma = torch.full((batch, 1, 1, 1), float(sigma_value), device=device)
            x, t = edm_clean_image_to_model_input(noisy, sigma)
            x = torch.cat((x, reference_latents), dim=1)
            t = t.flatten()
            original = adapter.raw_forward(x, t, protein_labels=labels, mode="identity")
            candidate = adapter.raw_forward(x, t, override)
            result = check(original, candidate, "raw_sigma_" + str(sigma_value))
            result["sigma"] = sigma_value
            report["raw_forward_checks"].append(result)
        kwargs = dict(scheduler=native.scheduler, batch_size=batch,
                      image_size=reference_latents.shape[-1], num_inference_steps=steps,
                      protein_labels=labels, cell_line_labels=torch.zeros_like(labels),
                      device=device, weight_dtype=torch.float32,
                      reference_channels=reference_latents, s_churn=0.)
        original = sample_edm(adapter.dit, generator=torch.Generator(device=device).manual_seed(seed), **kwargs)
        candidate = sample_edm(adapter.sampling_model(lambda t: override),
            generator=torch.Generator(device=device).manual_seed(seed), **kwargs)
        report["latent_image_parity"] = check(original, candidate, "EDM50_latents")
        # Use the actual native VAE decoder/range policy, never uint8 display
        # export or normalization by target-image statistics.
        original_image = native._decode_latents(original)
        candidate_image = native._decode_latents(candidate)
        report["decoded_image_parity"] = check(original_image, candidate_image, "EDM50_decoded_images")
        if tuple(original_image.shape[-2:]) != (512, 512):
            raise ValueError("Native parity sentinel did not produce required 512-pixel output")
    report["status"] = "PASS_NATIVE_LABEL_OVERRIDE_PARITY"
    return report
