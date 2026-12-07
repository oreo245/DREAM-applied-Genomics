#!/usr/bin/env python3
"""Tiny synthetic conditioning example; no images, pretrained weights or scores."""
from pathlib import Path
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from md_cell_diff.protein_conditioning import ProteinConditioningBridge

torch.set_num_threads(1)
torch.manual_seed(17)
bridge = ProteinConditioningBridge(sequence_dim=1280, output_dim=512,
                                    stage_aware=True, use_dynamics=True).eval()
h = torch.zeros(1, 8, 1280)
d = torch.zeros(1, 8, 4)  # Already normalized, synthetic values.
available = torch.ones_like(d, dtype=torch.bool)
mask = torch.ones(1, 8, dtype=torch.bool)
with torch.no_grad():
    output = bridge(h, d, available, mask, sigma=0.5)
print(json.dumps({'synthetic_example': True, 'output_shape': list(output.shape),
                  'finite': bool(torch.isfinite(output).all()),
                  'trainable_parameters': bridge.parameter_counts()['nominal_trainable']}, indent=2))
