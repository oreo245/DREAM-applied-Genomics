"""Load the small inference-only exports; no upstream model or GPU is loaded."""
from pathlib import Path
import json

from helper_scripts.verify_snapshot import sha256

ROOT = Path(__file__).resolve().parents[1]


def load_adapter(arm: str, root: Path = ROOT):
    import torch
    from md_cell_diff.protein_conditioning import ProteinConditioningBridge

    registry = json.loads((root / 'model_weights/checkpoints.json').read_text())
    if arm not in registry['models']:
        raise ValueError('Adapter must be one of B-PG, B-SEQ, L-PG, L-SEQ')
    metadata = registry['models'][arm]
    path = root / metadata['file']
    if sha256(path) != metadata['sha256']:
        raise ValueError('Inference adapter file hash differs from packaged metadata')
    if sha256(root / 'model_weights/normalization.json') != registry['normalizer_sha256']:
        raise ValueError('The unchanged training-only normalizer is required')
    bundle = torch.load(path, map_location='cpu', weights_only=True)
    if bundle.get('format') != 'dream-inference-adapter-v1' or bundle['binding']['arm'] != arm:
        raise ValueError('Unexpected inference adapter format or model identity')
    if bundle['source_checkpoint_sha256'] != metadata['source_checkpoint_sha256']:
        raise ValueError('Original checkpoint provenance differs')
    for name in ('bridge', 'lora'):
        if not isinstance(bundle[name], dict) or any(not isinstance(t, torch.Tensor) or t.dtype != torch.float32 or not torch.isfinite(t).all() for t in bundle[name].values()):
            raise ValueError('Expected only finite FP32 inference tensors')
    if bool(bundle['lora']) != arm.startswith('L-'):
        raise ValueError('LoRA presence differs from the selected family')
    bridge = ProteinConditioningBridge(**bundle['bridge_configuration'])
    bridge.load_state_dict(bundle['bridge'], strict=True)
    bridge.eval().requires_grad_(False)
    return bridge, bundle
