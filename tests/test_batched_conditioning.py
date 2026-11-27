from pathlib import Path
from types import SimpleNamespace
import sys
import numpy as np
import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from md_cell_diff.batched_proticelli import (PreparedConditioning, predict_batch,
    sample_with_initial_noise, tensor_sha256, canonical_device)
from md_cell_diff.protein_conditioning import ProteinConditioningBridge


@pytest.fixture(scope='module', autouse=True)
def bounded_cpu_test_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def bridge_and_features(length=7, dynamics=True, stage=True):
    torch.manual_seed(701)
    bridge = ProteinConditioningBridge(5, 4, hidden_dim=7, stage_aware=stage,
                                      use_dynamics=dynamics)
    # Nonzero trained-style residuals make this a real conditioning test.
    for p in bridge.parameters():
        nn.init.normal_(p, mean=.03, std=.1)
    bridge.eval()
    h = torch.randn(1, length, 5)
    d = torch.randn(1, length, 4)
    a = torch.rand(1, length, 4) > .25
    mask = torch.ones(1, length, dtype=torch.bool)
    return bridge, (h, d, a, mask)


@pytest.mark.parametrize('dynamics,stage', [(False, False), (True, False), (False, True), (True, True)])
@pytest.mark.parametrize('length', [1, 17, 2048])
def test_cached_conditioning_is_bitexact_at_original_shape(dynamics, stage, length):
    bridge, features = bridge_and_features(length, dynamics, stage)
    before = {k: v.clone() for k, v in bridge.state_dict().items()}
    with torch.no_grad():
        cache = PreparedConditioning(bridge, features)
        for encoded in [-2., -.1, 0., 1., 2.]:
            noise = torch.tensor([encoded])
            expected = bridge(*features, c_noise=noise)
            actual = cache(noise)
            assert torch.equal(expected, actual)
        if stage:
            assert not torch.equal(cache(torch.tensor([-2.])), cache(torch.tensor([2.])))
    assert all(torch.equal(before[k], v) for k, v in bridge.state_dict().items())


def test_cache_is_inference_only_and_validates_nonfinite_available_inputs():
    bridge, features = bridge_and_features()
    with pytest.raises(RuntimeError, match='inference-only'):
        PreparedConditioning(bridge, features)
    with torch.no_grad():
        cache = PreparedConditioning(bridge, features)
    with pytest.raises(RuntimeError, match='training'):
        cache(torch.tensor([1.]))
    h, d, a, mask = features
    d = d.clone(); d[0, 0, 0] = float('nan'); a = a.clone(); a[0, 0, 0] = True
    with torch.no_grad(), pytest.raises(ValueError, match='Nonfinite available'):
        PreparedConditioning(bridge, (h, d, a, mask))


def test_masked_padding_nan_and_unavailable_dynamics_preserve_original():
    bridge, (h, d, a, mask) = bridge_and_features()
    h = torch.cat([h, torch.full((1, 3, 5), float('nan'))], dim=1)
    d = torch.cat([d, torch.full((1, 3, 4), float('nan'))], dim=1)
    a = torch.cat([a, torch.zeros(1, 3, 4, dtype=torch.bool)], dim=1)
    mask = torch.cat([mask, torch.zeros(1, 3, dtype=torch.bool)], dim=1)
    with torch.no_grad():
        prepared = PreparedConditioning(bridge, (h, d, a, mask))
        expected = bridge(h, d, a, mask, c_noise=torch.tensor([.2]))
        assert torch.equal(prepared(torch.tensor([.2])), expected)


def random_noise(shape, *, generator=None, device=None, dtype=None):
    return torch.randn(shape, generator=generator, device=device, dtype=dtype)


def toy_sampler(model, scheduler, *, batch_size, image_size, num_inference_steps,
                generator, device, weight_dtype, reference_channels, s_churn):
    latent = random_noise((batch_size, 16, image_size, image_size),
                          generator=generator, device=device, dtype=weight_dtype)
    for i in range(num_inference_steps):
        noise = torch.full((batch_size,), float(i) / 13, device=device)
        value = model(torch.cat([latent, reference_channels], dim=1), noise).sample
        latent = latent + value * .01
    return latent


def extra_noise_sampler(*args, **kwargs):
    random_noise((1, 16, 2, 2), device='cpu', dtype=torch.float32)
    return random_noise((1, 16, 2, 2), device='cpu', dtype=torch.float32)


def test_noise_injection_is_private_and_rejects_extra_draws():
    original = toy_sampler.__globals__['random_noise']
    noise = torch.ones((1, 16, 2, 2))
    result = sample_with_initial_noise(toy_sampler, noise,
        lambda x, t: SimpleNamespace(sample=torch.zeros_like(x[:, :16])), None,
        batch_size=1, image_size=2, num_inference_steps=50, generator=None,
        device=torch.device('cpu'), weight_dtype=torch.float32,
        reference_channels=torch.zeros_like(noise), s_churn=0.)
    assert torch.equal(result, noise)
    assert toy_sampler.__globals__['random_noise'] is original
    with pytest.raises(RuntimeError, match='extra noise'):
        sample_with_initial_noise(extra_noise_sampler, noise, s_churn=0.)
    with pytest.raises(ValueError, match='s_churn'):
        sample_with_initial_noise(toy_sampler, noise, s_churn=1.)


def test_implicit_cuda_device_resolves_to_current_index_without_gpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 3)
    assert canonical_device('cuda') == torch.device('cuda:3')
    assert canonical_device(torch.device('cuda')) == canonical_device('cuda:3')
    assert canonical_device('cuda:0') == torch.device('cuda:0')
    assert canonical_device('cpu:0') == torch.device('cpu')


def injected_device_sampler(*args, device=None, **kwargs):
    return random_noise((1, 16, 2, 2), device=device, dtype=torch.float32)


def test_sampler_device_comparison_accepts_equivalent_implicit_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 2)
    prepared = SimpleNamespace(shape=(1, 16, 2, 2), dtype=torch.float32, device=torch.device('cuda:2'))
    assert sample_with_initial_noise(injected_device_sampler, prepared, device='cuda', s_churn=0.) is prepared
    with pytest.raises(ValueError, match='device differs'):
        sample_with_initial_noise(injected_device_sampler, prepared, device='cuda:1', s_churn=0.)
