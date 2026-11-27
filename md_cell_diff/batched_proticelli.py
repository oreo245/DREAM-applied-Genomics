"""Bounded FP32 ProtiCelli batching with the original per-image random draws.

Only the denoiser receives a batch. Reference VAE posteriors, protein reduction
operations and decoding stay per-image, retaining the batch-one RNG and
conditioning contracts. The native Euler EDM50 function runs unchanged code;
a private globals dictionary injects the previously drawn initial noise.
"""
from __future__ import annotations

import hashlib
import inspect
import random
import types
from pathlib import Path

import numpy as np
import torch

from .protein_conditioning import ProteinConditioningBridge, masked_pool

MAX_BATCH = 8
NATIVE_STEPS = 50
LATENT_CHANNELS = 16


def canonical_device(value):
    """Resolve CUDA's implicit current index before comparing tensor devices."""
    device = torch.device(value)
    if device.type == 'cuda' and device.index is None:
        return torch.device('cuda', torch.cuda.current_device())
    if device.type == 'cpu':
        return torch.device('cpu')
    return device


def tensor_sha256(value):
    array = np.ascontiguousarray(value.detach().cpu().numpy())
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode())
    digest.update(str(array.shape).encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


def sampler_binding(sampler):
    path = Path(inspect.getsourcefile(sampler)).resolve()
    return {'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'function': sampler.__name__, 'native_code_object_reused': True}


def sample_with_initial_noise(sampler, initial_noise, *args, **kwargs):
    """Call the exact native function with one private initial-noise injection.

    No module/global monkeypatch is used, so a concurrent independent sampler
    cannot accidentally consume this batch's prepared noise.
    """
    if kwargs.get('s_churn') != 0.0:
        raise ValueError('The qualified native route requires s_churn=0')
    count = 0

    def supplied_noise(shape, *, generator=None, device=None, dtype=None):
        nonlocal count
        count += 1
        if count != 1:
            raise RuntimeError('Native sampler requested extra noise; RNG contract changed')
        if tuple(shape) != tuple(initial_noise.shape):
            raise ValueError('Prepared initial-noise shape differs from native request')
        if dtype != torch.float32 or initial_noise.dtype != torch.float32:
            raise ValueError('FP32 initial-noise contract required')
        if canonical_device(device) != canonical_device(initial_noise.device):
            raise ValueError('Prepared initial-noise device differs from native request')
        return initial_noise

    private = dict(sampler.__globals__)
    if 'random_noise' not in private:
        raise RuntimeError('Unknown sampler globals: native random_noise is absent')
    private['random_noise'] = supplied_noise
    native = types.FunctionType(sampler.__code__, private, sampler.__name__,
                                sampler.__defaults__, sampler.__closure__)
    native.__kwdefaults__ = sampler.__kwdefaults__
    result = native(*args, **kwargs)
    if count != 1:
        raise RuntimeError('Native sampler did not consume exactly one initial draw')
    return result


class PreparedConditioning:
    """Invariant bridge work at each original unpadded single-image shape.

    The noise-dependent gate and residual are recomputed at every native
    denoiser call. This is inference-only and never changes bridge weights or
    substitutes a static vector for stage-aware conditioning.
    """
    def __init__(self, bridge, features):
        if type(bridge) is not ProteinConditioningBridge:
            raise TypeError('Prepared conditioning supports the audited bridge only')
        if torch.is_grad_enabled():
            raise RuntimeError('Prepared conditioning is inference-only; use torch.no_grad')
        if bridge.training:
            raise RuntimeError('Bridge must be in eval mode')
        h, dynamics, available, mask = features
        if h.dtype != torch.float32 or h.shape[0] != 1:
            raise ValueError('Original per-image FP32 sequence features required')
        mask = bridge._validate(h, mask)
        shape = (*h.shape[:2], bridge.dynamics_dim)
        if bridge.use_dynamics:
            if dynamics is None or available is None or dynamics.shape != shape or available.shape != shape:
                raise ValueError('Aligned dynamics and availability must match every residue/descriptor')
            availability = available.to(device=h.device, dtype=torch.bool)
            valid = availability & mask[..., None]
            if not torch.isfinite(dynamics[valid]).all():
                raise ValueError('Nonfinite available dynamics')
            d = torch.where(valid, dynamics.to(h), torch.zeros(shape, device=h.device, dtype=h.dtype))
            a = availability.to(h.dtype)
        else:
            d = torch.zeros(shape, device=h.device, dtype=h.dtype)
            a = torch.zeros_like(d)
        clean_h = torch.where(mask[..., None], h, torch.zeros_like(h))
        self.bridge = bridge
        self.u = masked_pool(bridge.fusion(torch.cat((clean_h, d, a), dim=-1)), mask)
        self.base = bridge.base(masked_pool(clean_h, mask))
        self.dtype, self.device = h.dtype, h.device

    def __call__(self, c_noise):
        if torch.is_grad_enabled():
            raise RuntimeError('Prepared conditioning cannot be used for training')
        if self.bridge.stage_aware:
            noise = torch.as_tensor(c_noise, device=self.device, dtype=self.dtype).reshape(-1)
            if noise.numel() != 1 or not torch.isfinite(noise).all():
                raise ValueError('One finite actual EDM noise encoding per image required')
            noise = noise[:, None]
        else:
            noise = torch.zeros((1, 1), device=self.device, dtype=self.dtype)
        joint = torch.cat((self.u, noise), dim=-1)
        gate = torch.sigmoid(self.bridge.gate(joint))
        residual = self.bridge.residual(joint)
        return self.base + gate * residual


def _seed_all(seed):
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def predict_batch(official, adapter, bridge, features_list, records, seeds, *,
                  cache_conditioning=True, capture_conditioning=False):
    """Return ``(images, proofs)`` in original order for one through eight images.

    Every feature tuple contains the original batch-one ``H,D,available,mask``.
    Records contain reference channels and permitted sequence metadata only.
    Repeated proteins and variable sequence lengths are supported without
    cross-image padding/reduction. No target channel is consulted.
    """
    from .proticelli_preprocessing import references_to_native, prediction_to_dream
    from proticelli._sampling import sample_edm, random_noise

    records, features_list, seeds = list(records), list(features_list), list(seeds)
    count = len(records)
    if not 1 <= count <= MAX_BATCH or len(features_list) != count or len(seeds) != count:
        raise ValueError('Matching nonempty input lists with batch size1..8 required')
    if any(isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or not 0 <= int(seed) < 2**64 for seed in seeds):
        raise ValueError('Each image requires an explicit valid integer seed')
    forbidden = {'target_path', 'protein_path', 'target', 'protein'}
    if any(forbidden.intersection(record) for record in records):
        raise ValueError('Target fields are forbidden in batched inference')
    bridge.eval()
    official.model.eval()
    official.vae.eval()
    if any(parameter.dtype != torch.float32 for module in (bridge, official.model, official.vae)
           for parameter in module.parameters() if parameter.is_floating_point()):
        raise ValueError('All predictor weights must remain FP32')
    device = canonical_device(official.device)
    references, noises, spatials, proofs, prepared = [], [], [], [], []
    binding = sampler_binding(sample_edm)
    with torch.no_grad(), torch.autocast(device_type=device.type, enabled=False):
        for features, record, seed in zip(features_list, records, seeds):
            reference, spatial = references_to_native(record)
            # Match original seed_all and posterior/noise generator consumption.
            _seed_all(int(seed))
            generator = torch.Generator(device=device).manual_seed(int(seed))
            refs = torch.from_numpy(reference)[None].to(device)
            latent = official.vae.encode(refs).latent_dist.sample(generator=generator) * official.vae.config.scaling_factor / 4
            noise = random_noise((1, LATENT_CHANNELS, latent.shape[-1], latent.shape[-1]),
                                 generator=generator, device=device, dtype=torch.float32)
            if latent.dtype != torch.float32 or tuple(latent.shape[:2]) != (1, LATENT_CHANNELS):
                raise ValueError('Audited native FP32/16-channel VAE contract changed')
            if references and latent.shape != references[0].shape:
                raise ValueError('Images in a batch must share the native spatial contract')
            references.append(latent)
            noises.append(noise)
            spatials.append(spatial)
            prepared.append(PreparedConditioning(bridge, features) if cache_conditioning else None)
            proofs.append({'actual_reference_latents_sha256': tensor_sha256(latent),
                           'actual_initial_noise_sha256': tensor_sha256(noise),
                           'image_seed': int(seed), 'native_sampler': binding,
                           'batch_size': count, 'conditioning_unpadded_per_image': True,
                           'reference_VAE_encoding_per_image': True,
                           'decoder_per_image': True,
                           'cached_invariant_conditioning': bool(cache_conditioning),
                           'bridge_statistics_omitted': bool(cache_conditioning),
                           'target_images_read': False,
                           'capture_does_not_redraw_or_modify_tensors': True,
                           'conditioning_sha256': [] if capture_conditioning else None})
        calls = 0

        def provider(c_noise):
            nonlocal calls
            calls += 1
            values = c_noise.reshape(-1)
            if values.numel() != count:
                raise ValueError('Native sampler noise encoding batch mismatch')
            conditioning = []
            for i, features in enumerate(features_list):
                noise = values[i:i+1]
                value = prepared[i](noise) if cache_conditioning else bridge(*features, c_noise=noise)
                conditioning.append(value)
                if capture_conditioning:
                    proofs[i]['conditioning_sha256'].append(tensor_sha256(value))
            return torch.cat(conditioning, dim=0)

        generated = sample_with_initial_noise(sample_edm, torch.cat(noises, dim=0),
            adapter.sampling_model(provider, mode='sequence'), official.scheduler,
            batch_size=count, image_size=references[0].shape[-1], num_inference_steps=NATIVE_STEPS,
            generator=None, device=device, weight_dtype=torch.float32,
            reference_channels=torch.cat(references, dim=0), s_churn=0.)
        if calls != NATIVE_STEPS:
            raise RuntimeError('Native50 denoiser-call contract changed')
        images = []
        for i, spatial in enumerate(spatials):
            native = official._decode_latents(generated[i:i+1])[0, 0].cpu().numpy().astype(np.float32)
            image = prediction_to_dream(native, spatial)
            if image.dtype != np.float32 or image.shape != (512, 512) or not np.isfinite(image).all():
                raise RuntimeError('Finite original512FP32 output required')
            proofs[i]['native_denoiser_calls'] = calls
            images.append(image)
    return images, proofs
