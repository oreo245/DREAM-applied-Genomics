"""Synthetic local contract checks; no biological images or targets are used."""
from pathlib import Path
import json
import subprocess
import sys

import numpy as np
from PIL import Image
import pytest
import tifffile

from competition.contract_check import (encode_prediction, inspect_fasta, read_image,
                            validate_manifest, validate_outputs, validate_records)


@pytest.fixture
def example(tmp_path):
    channel = tmp_path / 'reference.png'
    Image.fromarray(np.zeros((512, 512), np.uint8)).save(channel)
    mask = tmp_path / 'mask.png'
    Image.fromarray(np.full((512, 512), 255, np.uint8)).save(mask)
    fasta = tmp_path / 'arbitrary_filename.fasta'
    fasta.write_text('>header_not_used_for_identity\nACDEFGHIKLMNPQRSTVWY\n')
    record = {'prediction_id': 'opaque id 001', 'microtubules_image': str(channel),
              'nucleus_image': str(channel), 'er_image': str(channel),
              'mask_image': str(mask), 'fasta_file': str(fasta)}
    manifest = tmp_path / 'inputs.json'
    manifest.write_text(json.dumps([record]))
    return record, manifest


@pytest.mark.parametrize('profile', ['synapse_png', 'github_tiff'])
def test_valid_local_input(profile, example):
    _, path = example
    result = validate_manifest(path, profile)
    assert result['records'] == 1 and result['model_scope_supported']
    assert result['normalization_gains_fitted'] is False
    assert result['official_contract_authority_resolved'] is False


def test_optional_mask_may_be_absent_or_null(example):
    record, _ = example
    record.pop('mask_image')
    assert validate_records([record], 'synapse_png')['records'] == 1
    record['mask_image'] = None
    assert validate_records([record], 'synapse_png')['records'] == 1


def test_duplicate_and_unsafe_ids(example):
    record, _ = example
    with pytest.raises(ValueError, match='Duplicate'):
        validate_records([record, record], 'synapse_png')
    for value in ('../escape', 'a/b', 'a\\b', '', '  ', '.', '..'):
        with pytest.raises(ValueError):
            validate_records([{**record, 'prediction_id': value}], 'synapse_png')


def test_no_unknown_target_input_field(example):
    record, _ = example
    with pytest.raises(ValueError, match='only the five'):
        validate_records([{**record, 'target_image': '/DO_NOT_READ/private_target.png'}], 'synapse_png')


def test_rgb_input_rejected(example, tmp_path):
    record, _ = example
    path = tmp_path / 'rgb.png'
    Image.fromarray(np.zeros((512, 512, 3), np.uint8)).save(path)
    with pytest.raises(ValueError, match='grayscale'):
        validate_records([{**record, 'er_image': str(path)}], 'synapse_png')


def test_bad_shape_and_mask_values(example, tmp_path):
    record, _ = example
    path = tmp_path / 'bad.png'
    Image.fromarray(np.zeros((511, 512), np.uint8)).save(path)
    with pytest.raises(ValueError, match='512x512'):
        validate_records([{**record, 'er_image': str(path)}], 'synapse_png')
    Image.fromarray(np.full((512, 512), 127, np.uint8)).save(path)
    with pytest.raises(ValueError, match='binary'):
        validate_records([{**record, 'mask_image': str(path)}], 'synapse_png')


def test_github_tiff_input_is_not_synapse_png_input(example, tmp_path):
    record, _ = example
    path = tmp_path / 'float.tiff'
    tifffile.imwrite(path, np.zeros((512, 512), np.float32))
    row = {**record, 'er_image': str(path)}
    assert validate_records([row], 'github_tiff')['records'] == 1
    with pytest.raises(ValueError, match='encoding'):
        validate_records([row], 'synapse_png')
    tifffile.imwrite(path, np.zeros((512, 512), np.float64))
    with pytest.raises(ValueError, match='float32'):
        validate_records([row], 'github_tiff')


@pytest.mark.parametrize('sequence', ['A' * 2049, 'AXX', 'acdefg'])
def test_valid_delivery_but_model_scope_unsupported(sequence, example):
    record, path = example
    Path(record['fasta_file']).write_text('>header\n' + sequence + '\n')
    result = validate_manifest(path, 'synapse_png')
    assert result['status'] == 'PASS_LOCAL_INPUT_PROFILE_CHECK'
    assert result['model_scope_supported'] is False
    assert result['record_checks'][0]['model_scope_reasons']


def test_multi_record_does_not_silently_select_isoform(example):
    record, path = example
    Path(record['fasta_file']).write_text('>one\nACDE\n>two\nFGHI\n')
    result = validate_manifest(path, 'synapse_png')
    assert result['model_scope_supported'] is False
    assert result['record_checks'][0]['records'] == 2


def test_malformed_fasta_and_unlocalized_paths(example):
    record, path = example
    Path(record['fasta_file']).write_text('ACDE\n')
    with pytest.raises(ValueError, match='structure'):
        validate_manifest(path, 'synapse_png')
    with pytest.raises(ValueError, match='localized'):
        validate_records([{**record, 'er_image': 'gs://private/file.png'}], 'synapse_png')


def test_png_fixed_scale_clipping_and_quantization(tmp_path):
    array = np.zeros((512, 512), np.float32)
    array[0, :4] = [-.05, .5, 1., 1.3]
    before = array.copy()
    result = encode_prediction(array, 'safe id', tmp_path, 'synapse_png')
    got = read_image(tmp_path / 'safe id.png', 'synapse_png')
    assert got[0, :4].tolist() == [0, 128, 255, 255]
    assert result['pixels_below_zero'] == result['pixels_above_one'] == 1
    assert result['normalization_gain_fitted'] is False and result['mask_applied'] is False
    assert result['quantization_MAE_relative_to_clipped'] > 0
    assert np.array_equal(array, before)


def test_tiff_preserves_original_fp32_values(tmp_path):
    array = np.linspace(-.1, 1.3, 512*512, dtype=np.float32).reshape(512, 512)
    result = encode_prediction(array, 'opaque', tmp_path, 'github_tiff')
    assert np.array_equal(tifffile.imread(tmp_path / 'opaque.tiff'), array)
    assert result['clipped_to_unit_range'] is False


@pytest.mark.parametrize('profile', ['synapse_png', 'github_tiff'])
def test_exact_output_coverage_no_overwrite(profile, example, tmp_path):
    record, manifest = example
    out = tmp_path / 'predictions'
    array = np.zeros((512, 512), np.float32)
    encode_prediction(array, record['prediction_id'], out, profile)
    assert validate_outputs(manifest, out, profile)['outputs'] == 1
    with pytest.raises(FileExistsError):
        encode_prediction(array + .25, record['prediction_id'], out, profile)
    (out / 'unexpected.png').write_bytes(b'not a prediction')
    with pytest.raises(ValueError, match='filename set'):
        validate_outputs(manifest, out, profile)


def test_no_default_or_invalid_profile_and_nonfinite_array(tmp_path):
    array = np.zeros((512, 512), np.float32)
    with pytest.raises(TypeError):
        encode_prediction(array, 'id', tmp_path)
    with pytest.raises(ValueError, match='explicit profile'):
        encode_prediction(array, 'id', tmp_path, 'automatic')
    with pytest.raises(ValueError, match='FP32'):
        encode_prediction(array.astype(np.float64), 'id', tmp_path, 'synapse_png')
    array[0, 0] = np.nan
    with pytest.raises(ValueError, match='finite'):
        encode_prediction(array, 'id', tmp_path, 'synapse_png')


def test_cli_profile_is_required(example):
    _, path = example
    result = subprocess.run([sys.executable, str(Path(__file__).resolve().parents[1] / 'competition' / 'contract_check.py'),
                             'check-inputs', '--inputs-manifest', str(path)],
                            capture_output=True, text=True)
    assert result.returncode != 0 and '--profile' in result.stderr
