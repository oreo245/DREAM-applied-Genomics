#!/usr/bin/env python3
"""Offline input/output checks for two conflicting published DREAM profiles.

This utility is not a predictor, official scorer, submission client or hardware
qualification. A profile must always be selected explicitly.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image

PROFILES = ('synapse_png', 'github_tiff')
REFERENCES = ('microtubules_image', 'nucleus_image', 'er_image')
REQUIRED = {'prediction_id', *REFERENCES, 'fasta_file'}
OPTIONAL = {'mask_image'}
CANONICAL_AA = frozenset('ACDEFGHIKLMNPQRSTVWY')
SHAPE = (512, 512)


def profile_name(profile):
    if profile not in PROFILES:
        raise ValueError('Choose an explicit profile: ' + ', '.join(PROFILES))
    return profile


def suffix(profile):
    return '.png' if profile_name(profile) == 'synapse_png' else '.tiff'


def check_id(value, profile):
    profile_name(profile)
    if not isinstance(value, str) or not value.strip() or value in ('.', '..'):
        raise ValueError('prediction_id must be a nonempty opaque string')
    if any(c in value for c in ('/', '\\', '\0')):
        raise ValueError('prediction_id cannot escape its output directory')
    if len((value + suffix(profile)).encode('utf-8')) > 255:
        raise ValueError('prediction_id exceeds the output filename byte limit')
    return value


def input_path(value, base_dir):
    if not isinstance(value, str) or not value:
        raise ValueError('Input File fields must be nonempty local paths')
    if '://' in value:
        raise ValueError('Input must already be localized; no network fetch is allowed')
    path = Path(value)
    if not path.is_absolute():
        path = Path(base_dir) / path
    if not path.is_file():
        raise ValueError('Missing localized input file: ' + str(path))
    return path


def read_image(path, profile, *, mask=False):
    """Decode a channel without deriving normalization from image statistics."""
    profile_name(profile)
    path = Path(path)
    if path.suffix.lower() == '.png':
        with Image.open(path) as image:
            if image.format != 'PNG' or image.mode != 'L':
                raise ValueError('PNG inputs must be 8-bit grayscale, not RGB/palette/16-bit')
            array = np.asarray(image).copy()
        if array.dtype != np.uint8:
            raise ValueError('PNG inputs must have uint8 samples')
    elif profile == 'github_tiff' and path.suffix.lower() in ('.tif', '.tiff'):
        import tifffile
        array = tifffile.imread(path)
        if array.dtype != np.float32:
            raise ValueError('GitHub TIFF inputs must be float32')
    else:
        raise ValueError('Unsupported input encoding for selected profile')
    if array.shape != SHAPE or not np.isfinite(array).all():
        raise ValueError('Inputs must be finite single-channel 512x512 fields')
    if mask:
        values = set(np.unique(array).tolist())
        sets = ({0, 255},) if profile == 'synapse_png' else ({0, 255}, {0, 1})
        if not any(values <= allowed for allowed in sets):
            raise ValueError('Cell mask must be binary in the selected profile')
    return array


def inspect_fasta(path):
    """Separate valid FASTA delivery from the current model's narrower scope."""
    records = []
    current = None
    for raw in Path(path).read_text(encoding='ascii').splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith('>'):
            if not line[1:].strip():
                raise ValueError('FASTA header cannot be empty')
            if current is not None:
                if not current:
                    raise ValueError('FASTA record cannot be empty')
                records.append(current)
            current = ''
        else:
            if current is None or any(c.isspace() for c in line):
                raise ValueError('Invalid FASTA record structure')
            current += line
    if current is None or not current:
        raise ValueError('FASTA must contain a nonempty sequence record')
    records.append(current)
    reasons = []
    if len(records) != 1:
        reasons.append('Current model requires exactly one sequence; no isoform is selected automatically')
    if any(not 1 <= len(sequence) <= 2048 for sequence in records):
        reasons.append('Current qualified model supports lengths 1..2048; no truncation')
    unsupported = sorted(set(''.join(records)) - CANONICAL_AA)
    if unsupported:
        reasons.append('Current qualified model has unsupported residue characters: ' + ''.join(unsupported))
    return {'records': len(records), 'lengths': [len(s) for s in records],
            'sequence_sha256': [hashlib.sha256(s.encode('ascii')).hexdigest() for s in records],
            'model_scope_supported': not reasons, 'model_scope_reasons': reasons}


def validate_records(records, profile, *, base_dir='.'):
    profile_name(profile)
    if not isinstance(records, list) or not records:
        raise ValueError('Inputs manifest must be a nonempty JSON array')
    seen = set()
    inspected = []
    for record in records:
        if not isinstance(record, dict) or not REQUIRED <= set(record) or set(record) - REQUIRED - OPTIONAL:
            raise ValueError('Record must have only the five required fields and optional mask_image')
        prediction_id = check_id(record['prediction_id'], profile)
        if prediction_id in seen:
            raise ValueError('Duplicate prediction_id')
        seen.add(prediction_id)
        for channel in REFERENCES:
            read_image(input_path(record[channel], base_dir), profile)
        if record.get('mask_image') is not None:
            read_image(input_path(record['mask_image'], base_dir), profile, mask=True)
        fasta = inspect_fasta(input_path(record['fasta_file'], base_dir))
        inspected.append({'prediction_id': prediction_id, **fasta,
                          'mask_supplied': record.get('mask_image') is not None})
    return {'status': 'PASS_LOCAL_INPUT_PROFILE_CHECK', 'profile': profile,
            'records': len(records), 'model_scope_supported': all(r['model_scope_supported'] for r in inspected),
            'record_checks': inspected, 'normalization_gains_fitted': False,
            'official_contract_authority_resolved': False}


def validate_manifest(path, profile):
    path = Path(path)
    return validate_records(json.loads(path.read_text()), profile, base_dir=path.parent)


def encode_prediction(prediction, prediction_id, output_dir, profile):
    """Encode original-grid FP32 predictions; no per-image rescaling or mask.

    synapse_png uses fixed clipping to [0,1], multiplication by255 and np.rint
    (ties-to-even). github_tiff preserves original float32 values byte-for-byte
    at the array level. Neither mode establishes scoring or deployment parity.
    """
    profile_name(profile)
    check_id(prediction_id, profile)
    array = np.asarray(prediction)
    if array.shape != SHAPE or array.dtype != np.float32 or not np.isfinite(array).all():
        raise ValueError('Prediction must be finite FP32 on the original512x512 grid')
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / (prediction_id + suffix(profile))
    if destination.exists() or destination.is_symlink():
        raise FileExistsError('Refusing to overwrite an existing prediction: ' + str(destination))
    report = {'profile': profile, 'prediction_id': prediction_id,
              'output': str(destination), 'normalization_gain_fitted': False,
              'mask_applied': False, 'official_contract_authority_resolved': False}
    fd, temporary = tempfile.mkstemp(prefix='.encode_', suffix='.tmp', dir=output_dir)
    os.close(fd)
    temporary = Path(temporary)
    try:
        if profile == 'synapse_png':
            clipped = np.clip(array.astype(np.float64), 0., 1.)
            encoded = np.rint(clipped * 255.).astype(np.uint8)
            Image.fromarray(encoded).save(temporary, format='PNG')
            report.update(dtype='uint8', pixels_below_zero=int(np.count_nonzero(array < 0)),
                          pixels_above_one=int(np.count_nonzero(array > 1)),
                          maximum_clipping_delta=float(np.max(np.abs(array.astype(np.float64) - clipped))),
                          quantization_MAE_relative_to_clipped=float(np.mean(np.abs(encoded.astype(np.float64) / 255. - clipped))),
                          rounding='numpy.rint:nearest_ties_to_even', clipped_to_unit_range=True)
        else:
            import tifffile
            tifffile.imwrite(temporary, array, photometric='minisblack', metadata=None)
            report.update(dtype='float32', clipped_to_unit_range=False,
                          pixels_below_zero=int(np.count_nonzero(array < 0)),
                          pixels_above_one=int(np.count_nonzero(array > 1)))
        # Atomic no-overwrite publication on the same filesystem.
        os.link(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    report['status'] = 'ENCODED_EXPLICIT_PROFILE'
    return report


def validate_outputs(manifest, output_dir, profile):
    """Check exact output identities and encoding; no target or score is read."""
    manifest = Path(manifest)
    inputs = validate_manifest(manifest, profile)
    expected = {r['prediction_id'] + suffix(profile) for r in inputs['record_checks']}
    directory = Path(output_dir)
    actual = {p.name for p in directory.iterdir()}
    if actual != expected:
        raise ValueError('Output filename set differs from the exact manifest identities')
    for name in sorted(expected):
        path = directory / name
        if not path.is_file() or path.is_symlink():
            raise ValueError('Outputs must be regular files')
        array = read_image(path, profile)
        if profile == 'github_tiff' and array.dtype != np.float32:
            raise ValueError('GitHub output TIFF must be float32')
    return {'status': 'PASS_LOCAL_OUTPUT_PROFILE_CHECK', 'profile': profile,
            'outputs': len(expected), 'targets_or_scores_read': False,
            'official_contract_authority_resolved': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    for action in ('check-inputs', 'check-outputs'):
        p = commands.add_parser(action)
        p.add_argument('--inputs-manifest', required=True, type=Path)
        p.add_argument('--profile', required=True, choices=PROFILES)
        if action == 'check-outputs':
            p.add_argument('--output-dir', required=True, type=Path)
    p = commands.add_parser('encode')
    p.add_argument('--array', type=Path, required=True)
    p.add_argument('--prediction-id', required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--profile', required=True, choices=PROFILES)
    args = parser.parse_args()
    if args.action == 'check-inputs':
        result = validate_manifest(args.inputs_manifest, args.profile)
    elif args.action == 'check-outputs':
        result = validate_outputs(args.inputs_manifest, args.output_dir, args.profile)
    else:
        result = encode_prediction(np.load(args.array, allow_pickle=False), args.prediction_id, args.output_dir, args.profile)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
