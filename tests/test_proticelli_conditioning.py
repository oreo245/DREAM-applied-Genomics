"""CPU-safe contract tests. These are not pretrained model qualification."""
import copy
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from md_cell_diff.protein_conditioning import ProteinConditioningBridge, masked_pool
from md_cell_diff.proticelli_adapter import ProtiCelliAdapter, UnsupportedConditioningContract


class TimeProject(nn.Module):
    def forward(self, t):
        return t.reshape(-1, 1)


class Labels(nn.Module):
    def __init__(self, count=8, dim=4):
        super().__init__()
        self.embedding_table = nn.Embedding(count, dim)

    def forward(self, labels):
        return self.embedding_table(labels)


class Combined(nn.Module):
    def __init__(self):
        super().__init__()
        self.time_proj = TimeProject()
        self.timestep_embedder = nn.Linear(1, 4)
        self.class_embedder = Labels()

    def forward(self, timestep, class_labels, hidden_dtype=None):
        return self.timestep_embedder(self.time_proj(timestep).to(hidden_dtype)) + self.class_embedder(class_labels)


class FakeDiT(nn.Module):
    def __init__(self, norm_type="ada_norm_zero_continuous"):
        super().__init__()
        self.config = SimpleNamespace(norm_type=norm_type)
        self.emb_protein_labels = Combined()
        self.emb_cell_line_labels = Combined()
        block = nn.Linear(8, 8)
        block.norm_type = norm_type
        self.transformer_blocks = nn.ModuleList([block])
        self.proj_out = nn.Linear(8, 2)

    def forward(self, hidden_states, timestep, protein_labels, cell_line_labels, encoder_hidden_states=None):
        emb = torch.cat((self.emb_protein_labels(timestep, protein_labels, hidden_dtype=hidden_states.dtype),
                         self.emb_cell_line_labels(timestep, cell_line_labels, hidden_dtype=hidden_states.dtype)), dim=1)
        z = torch.tanh(self.transformer_blocks[0](emb))
        # Both transformer and final output consume the condition.
        return SimpleNamespace(sample=hidden_states + self.proj_out(z + emb))


def features(length=7, batch=2):
    torch.manual_seed(32)
    return (torch.randn(batch, length, 6), torch.randn(batch, length, 4),
            torch.ones(batch, length, 4, dtype=torch.bool), torch.ones(batch, length, dtype=torch.bool))


def test_native_label_override_bitexact_and_state_keys_unchanged():
    torch.manual_seed(2)
    dit = FakeDiT().eval()
    inputs, t, ids = torch.randn(2, 2), torch.tensor([-1., 2.]), torch.tensor([1, 3])
    native = dit(inputs, t, ids, torch.zeros_like(ids)).sample
    keys = {k: v.clone() for k, v in dit.state_dict().items()}
    adapter = ProtiCelliAdapter(dit)
    override = adapter.label_component(ids)
    candidate = adapter.raw_forward(inputs, t, override, mode="sequence")
    assert torch.equal(native, candidate)
    assert keys.keys() == dit.state_dict().keys()
    assert all(torch.equal(value, dit.state_dict()[key]) for key, value in keys.items())


def test_sequence_mode_ignores_invalid_identity_and_preserves_noise():
    adapter = ProtiCelliAdapter(FakeDiT())
    x, e, t = torch.randn(2, 2), torch.randn(2, 4), torch.tensor([1., 2.])
    a = adapter.raw_forward(x, t, e, protein_labels=torch.tensor([1, 2]))
    b = adapter.raw_forward(x, t, e, protein_labels=["unfamiliar", "protein"])
    assert torch.equal(a, b)
    assert not torch.equal(a, adapter.raw_forward(x, t + .5, e))
    with pytest.raises(ValueError, match="null cell"):
        adapter.raw_forward(x, t, e, cell_line_labels=torch.tensor([1, 0]))


def test_null_dropout_is_actual_null_label_component():
    adapter = ProtiCelliAdapter(FakeDiT())
    x, t = torch.randn(2, 2), torch.tensor([.1, .2])
    null = adapter.raw_forward(x, t, mode="null")
    dropped = adapter.raw_forward(x, t, torch.randn(2, 4), dropout_mask=torch.zeros(2, dtype=torch.bool))
    assert torch.equal(null, dropped)


def test_discrete_and_mixed_block_contracts_rejected():
    with pytest.raises(UnsupportedConditioningContract):
        ProtiCelliAdapter(FakeDiT("ada_norm_zero"))
    dit = FakeDiT()
    dit.transformer_blocks[0].norm_type = "ada_norm_zero"
    with pytest.raises(UnsupportedConditioningContract):
        ProtiCelliAdapter(dit)


def test_stage_callback_uses_each_actual_denoiser_noise():
    adapter = ProtiCelliAdapter(FakeDiT())
    calls = []
    def condition(t):
        calls.append(t.detach().clone())
        return t[:, None].expand(-1, adapter.output_dim)
    model = adapter.sampling_model(condition)
    x = torch.randn(1, 2)
    for t in (-1., .4, .41, -2.):
        model(x, torch.tensor([t]), protein_labels=torch.tensor([9000000]), cell_line_labels=torch.tensor([0]))
    assert len(calls) == 4
    assert [round(float(t), 3) for t in calls] == [-1., .4, .41, -2.]


def test_zero_residual_nonzero_gate_initialization_and_matched_graphs():
    h, d, a, mask = features()
    aligned = ProteinConditioningBridge(6, 4, hidden_dim=8)
    seq = ProteinConditioningBridge(6, 4, hidden_dim=8, use_dynamics=False, stage_aware=True)
    seq.load_state_dict(aligned.state_dict())
    assert torch.equal(aligned(h, d, a, mask), aligned.base_embedding(h, mask))
    assert torch.equal(seq(h, d, a, mask, sigma=2.), aligned(h, d, a, mask))
    assert aligned.last_statistics["gate_mean"] > 0
    assert sum(p.numel() for p in aligned.parameters()) == sum(p.numel() for p in seq.parameters())


def test_padding_special_tokens_and_length_limits():
    h, d, a, mask = features(length=4)
    bridge = ProteinConditioningBridge(6, 4, hidden_dim=8)
    expected = bridge(h, d, a, mask)
    hp = torch.cat((h, torch.full((2, 3, 6), float("nan"))), dim=1)
    dp = torch.cat((d, torch.full((2, 3, 4), float("nan"))), dim=1)
    ap = torch.cat((a, torch.zeros(2, 3, 4, dtype=torch.bool)), dim=1)
    mp = torch.cat((mask, torch.zeros(2, 3, dtype=torch.bool)), dim=1)
    assert torch.equal(expected, bridge(hp, dp, ap, mp))
    with pytest.raises(ValueError, match="at least one"):
        bridge(h, d, a, torch.zeros_like(mask))
    with pytest.raises(ValueError, match="truncation"):
        bridge(*features(length=2049))
    for length in (1, 1319, 2023, 2048):
        assert bridge(*features(length=length)).shape == (2, 4)


def test_sigma_encoding_static_and_stage_behavior_save_reload():
    h, d, a, mask = features()
    stage = ProteinConditioningBridge(6, 4, hidden_dim=8, stage_aware=True)
    torch.nn.init.normal_(stage.residual[-1].weight, std=.2)
    assert torch.equal(stage(h, d, a, mask, sigma=2.), stage(h, d, a, mask, c_noise=torch.tensor(2.).log()/4))
    assert not torch.equal(stage(h, d, a, mask, sigma=2.), stage(h, d, a, mask, sigma=.01))
    clone = ProteinConditioningBridge(**stage.configuration())
    clone.load_state_dict(copy.deepcopy(stage.state_dict()))
    assert torch.equal(stage(h, d, a, mask, sigma=2.), clone(h, d, a, mask, sigma=2.))
    with pytest.raises(ValueError, match="positive"):
        stage(h, d, a, mask, sigma=0.)
    with pytest.raises(ValueError, match="requires actual"):
        stage(h, d, a, mask)


def test_nonlinear_fusion_is_sensitive_to_residue_alignment():
    h, d, a, mask = features()
    bridge = ProteinConditioningBridge(6, 4, hidden_dim=8)
    torch.nn.init.normal_(bridge.residual[-1].weight, std=.2)
    assert not torch.allclose(bridge(h, d, a, mask), bridge(h, d.flip(1), a.flip(1), mask), atol=1e-7)


def test_actual_upstream_continuous_blocks_and_final_modulation():
    """Tiny random upstream model verifies code paths, not pretrained accuracy."""
    upstream = pytest.importorskip("proticelli.models.dit")
    torch.manual_seed(40)
    dit = upstream.DiTTransformer2DModel(num_attention_heads=2, attention_head_dim=8,
        in_channels=4, out_channels=2, num_layers=2, sample_size=4, patch_size=2,
        num_embeds_ada_norm=8, num_protein_labels=8, num_cell_labels=3,
        norm_type="ada_norm_zero_continuous").eval()
    inputs, noise, labels = torch.randn(1, 4, 4, 4), torch.tensor([-.7]), torch.tensor([2])
    with torch.no_grad():
        original = dit(inputs, noise, protein_labels=labels,
                       cell_line_labels=torch.zeros_like(labels)).sample
    adapter = ProtiCelliAdapter(dit)
    condition = adapter.label_component(labels).clone().requires_grad_(True)
    candidate = adapter.raw_forward(inputs, noise, condition)
    assert torch.equal(original, candidate)
    candidate.square().mean().backward()
    assert torch.isfinite(condition.grad).all() and torch.count_nonzero(condition.grad)
    assert all(p.grad is None for p in dit.parameters())


def test_single_checkpoint_restore_does_not_initialize_missing_parameters(tmp_path):
    upstream = pytest.importorskip("proticelli.models.dit")
    import safetensors.torch
    from md_cell_diff.proticelli_adapter import load_official_backend
    dit = upstream.DiTTransformer2DModel(num_attention_heads=2, attention_head_dim=8,
        in_channels=4, out_channels=2, num_layers=1, sample_size=4, patch_size=2,
        num_embeds_ada_norm=8, num_protein_labels=8, num_cell_labels=3,
        norm_type="ada_norm_zero_continuous").eval()
    dit.save_pretrained(tmp_path / "unet")
    from diffusers import AutoencoderKL
    vae = AutoencoderKL(in_channels=3, out_channels=3,
        down_block_types=("DownEncoderBlock2D",), up_block_types=("UpDecoderBlock2D",),
        block_out_channels=(8,), layers_per_block=1, latent_channels=2,
        norm_num_groups=4, sample_size=8)
    vae.save_pretrained(tmp_path / "vae")
    native, adapter = load_official_backend(tmp_path, tmp_path / "vae", device="cpu")
    assert all(not values for values in native._proticelli_loading_information.values())
    assert all(not values for values in native._proticelli_vae_loading_information.values())
    assert native.model is adapter.dit
    assert all(torch.equal(value, native.model.state_dict()[key]) for key, value in dit.state_dict().items())
    assert all(torch.equal(value, native.vae.state_dict()[key]) for key, value in vae.state_dict().items())
