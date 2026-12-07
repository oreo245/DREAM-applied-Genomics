#!/usr/bin/env python3
"""Inspect a saved adapter on CPU; does not run image inference."""
from pathlib import Path
import argparse
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from helper_scripts.adapter_weights import load_adapter

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--model', choices=('B-PG', 'B-SEQ', 'L-PG', 'L-SEQ'), default='L-PG')
args = parser.parse_args()
bridge, bundle = load_adapter(args.model)
print(json.dumps({'model': args.model, 'format': bundle['format'],
                  'bridge_parameters': sum(p.numel() for p in bridge.parameters()),
                  'lora_parameters': sum(t.numel() for t in bundle['lora'].values()),
                  'source_checkpoint_sha256': bundle['source_checkpoint_sha256'],
                  'image_inference_run': False}, indent=2))
