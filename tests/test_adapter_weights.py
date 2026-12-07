"""The exported adapters retain their actual configurations and frozen weights."""
from pathlib import Path
import sys
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch = pytest.importorskip('torch')
from helper_scripts.adapter_weights import load_adapter


@pytest.mark.parametrize('arm', ['B-PG', 'B-SEQ', 'L-PG', 'L-SEQ'])
def test_packaged_adapter_contract(arm):
    torch.set_num_threads(1)
    bridge, bundle = load_adapter(arm)
    assert bridge.configuration()['stage_aware'] is True
    assert bridge.configuration()['use_dynamics'] is arm.endswith('-PG')
    assert bridge.configuration()['output_dim'] == 512
    assert sum(p.numel() for p in bridge.parameters()) == 576896
    assert sum(t.numel() for t in bundle['lora'].values()) == (196608 if arm.startswith('L-') else 0)
    assert all(not p.requires_grad for p in bridge.parameters())
    h = torch.zeros(1, 3, 1280)
    dynamics = torch.zeros(1, 3, 4)
    with torch.no_grad():
        output = bridge(h, dynamics, torch.ones_like(dynamics, dtype=torch.bool), sigma=0.5)
    assert output.shape == (1, 512) and torch.isfinite(output).all()


def test_unknown_adapter_is_not_silently_substituted():
    with pytest.raises(ValueError, match='Adapter must be'):
        load_adapter('R0')
