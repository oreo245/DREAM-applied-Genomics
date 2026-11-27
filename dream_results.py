#!/usr/bin/env python3
"""Display the completed, frozen validation or capped-TEST tables (no inference)."""
from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
SCOPES = {'capped-test-12': 'capped_test_12', 'validation': 'validation'}


def read_scores(scope: str, root: Path = ROOT) -> list[dict[str, str]]:
    with (root / 'results' / SCOPES[scope] / 'model_scores.csv').open(newline='') as stream:
        return list(csv.DictReader(stream))


def render(rows: list[dict[str, str]], scope: str, output_format: str) -> str:
    if output_format == 'json':
        return json.dumps({'scope': scope, 'models': rows}, indent=2) + '\n'
    if output_format == 'csv':
        stream = io.StringIO(newline='')
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        return stream.getvalue()
    title = 'Completed capped TEST: up to 12 images per protein group' if scope == 'capped-test-12' else 'Completed full validation: development cohort'
    lines = [f'# {title}', '', '| Model | Protein mean | 95% component-bootstrap interval | Pooled score | Images |', '|---|---:|---|---:|---:|']
    for row in rows:
        low, high = json.loads(row['protein_mean_ci95'])
        lines.append(f"| {row['model']} | {float(row['protein_mean']):.6f} | [{low:.6f}, {high:.6f}] | {float(row['pooled_score']):.6f} | {int(row['images']):,} |")
    lines += ['', 'Higher scores are better. These are saved local-holdout results, not an official DREAM score.']
    if scope == 'capped-test-12':
        lines.append('The full uncapped TEST is not evaluated by this command.')
    return '\n'.join(lines) + '\n'


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scope', choices=SCOPES, default='capped-test-12')
    parser.add_argument('--model', action='append', help='Select a model; repeat to compare models.')
    parser.add_argument('--format', choices=('markdown', 'csv', 'json'), default='markdown')
    parser.add_argument('--verify', action='store_true', help='Verify the frozen package hashes before displaying scores.')
    args = parser.parse_args(argv)
    if args.verify:
        from helper_scripts.verify_snapshot import verify
        checked = verify(ROOT)
        print(f"Verified {checked['files_verified']} packaged files.", file=sys.stderr)
    rows = read_scores(args.scope)
    if args.model:
        missing = set(args.model) - {row['model'] for row in rows}
        if missing:
            parser.error('Models absent from this cohort: ' + ', '.join(sorted(missing)))
        rows = [row for row in rows if row['model'] in args.model]
    sys.stdout.write(render(rows, args.scope, args.format))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
