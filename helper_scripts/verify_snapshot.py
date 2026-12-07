#!/usr/bin/env python3
"""Verify packaged bytes and result coverage without rerunning inference/scoring."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
MODELS = ('B-PG', 'B-SEQ', 'L-PG', 'L-SEQ', 'R0', 'TRAIN-MEAN', 'TRAIN-NEAREST')


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def verify_tables(root: Path) -> None:
    for name, models, images, groups in [('capped_test_12', MODELS, 12588, 1049), ('validation', MODELS[:4], 114405, 1040)]:
        directory = root / 'results' / name
        rows = read_csv(directory / 'model_scores.csv')
        if len(rows) != len(models) or {row['model'] for row in rows} != set(models):
            raise ValueError('Incomplete or duplicate model roster: ' + name)
        by_model = {row['model']: row for row in rows}
        for row in rows:
            if row['status'] != 'COMPLETE' or int(row['images']) != images or int(row['protein_groups']) != groups:
                raise ValueError('Incomplete model coverage: ' + name + '/' + row['model'])
            for field in ('protein_mean', 'pooled_score'):
                value = float(row[field])
                low, high = map(float, json.loads(row[field + '_ci95']))
                if not all(math.isfinite(x) for x in (value, low, high)) or not low <= value <= high:
                    raise ValueError('Invalid score or confidence interval')
            if int(row['bootstrap_seed']) != 17 or int(row['bootstrap_replicates']) != 10000 or int(row['independent_components']) != 875:
                raise ValueError('Frozen uncertainty settings changed')
        contrasts = read_csv(directory / 'paired_comparisons.csv')
        if sum(row['primary'] == 'True' for row in contrasts) != 1:
            raise ValueError('Expected one prespecified primary contrast')
        for row in contrasts:
            left, right = row['contrast'].split(' minus ')
            delta = float(by_model[left]['protein_mean']) - float(by_model[right]['protein_mean'])
            if not math.isclose(delta, float(row['mean_difference']), abs_tol=1e-12, rel_tol=0):
                raise ValueError('Paired difference inconsistent with saved model scores')
        proteins = read_csv(directory / 'protein_scores.csv')
        expected_pairs = {(model, group) for model in models for group in {row['group_id'] for row in proteins}}
        actual_pairs = {(row['model'], row['group_id']) for row in proteins}
        if len(proteins) != len(models) * groups or actual_pairs != expected_pairs or len(actual_pairs) != len(proteins):
            raise ValueError('Missing or duplicated per-protein coverage')


def verify(root: Path = ROOT) -> dict:
    root = root.resolve()
    manifest = json.loads((root / 'provenance/package_manifest.json').read_text())
    for relative, expected in manifest['files'].items():
        name = PurePosixPath(relative)
        if name.is_absolute() or '..' in name.parts:
            raise ValueError('Unsafe manifest path')
        path = root / name
        if not path.is_file() or path.is_symlink() or sha256(path) != expected['sha256'] or path.stat().st_size != expected['bytes']:
            raise ValueError('Packaged file is missing or changed: ' + relative)
    verify_tables(root)
    return {'status': 'PASS_PACKAGED_BYTES_AND_TABLE_CONSISTENCY', 'files_verified': len(manifest['files']), 'inference_or_scoring_rerun': False}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    args = parser.parse_args()
    print(json.dumps(verify(args.root), indent=2))


if __name__ == '__main__':
    main()
