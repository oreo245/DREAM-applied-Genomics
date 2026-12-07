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



def verify_new_results(root: Path) -> None:
    main = root/'results/kolf_full_v1'
    broad = root/'results/broad_cap_quality_v1'
    model_rows = read_csv(main/'model_scores.csv')
    five=set(MODELS[:5]); seven=set(MODELS)
    adapted=('B-PG','B-SEQ','L-PG','L-SEQ')
    main_quality_contrasts={'B-PG minus B-SEQ','L-PG minus L-SEQ',*[m+' minus R0' for m in adapted]}
    pixel_contrasts=main_quality_contrasts|{'L-PG minus B-PG','L-SEQ minus B-SEQ'}
    pixel_pairs=read_csv(main/'pixel_paired_comparisons.csv')
    if len(pixel_pairs)!=8 or {r['contrast'] for r in pixel_pairs}!=pixel_contrasts:
        raise ValueError('Incomplete KOLF pixel contrast matrix')
    if len(model_rows)!=5 or {r['model'] for r in model_rows}!=five:
        raise ValueError('Incomplete main KOLF model roster')
    means={r['model']:float(r['protein_mean']) for r in model_rows}
    for row in model_rows:
        if (int(row['images'])!=3486 or int(row['protein_groups'])!=14
            or int(row['independent_components'])!=14 or int(row['bootstrap_seed'])!=17
            or int(row['bootstrap_replicates'])!=10000):
            raise ValueError('Main KOLF scope or uncertainty settings changed')
        for field in ('protein_mean','pooled_score'):
            low,high=map(float,json.loads(row[field+'_ci95']))
            if not all(math.isfinite(x) for x in (float(row[field]),low,high)) or low>high:
                raise ValueError('Invalid KOLF score/interval')
    proteins=read_csv(main/'protein_scores.csv')
    groups={r['group_id'] for r in proteins}
    if len(proteins)!=70 or len(groups)!=14 or len({(r['model'],r['group_id']) for r in proteins})!=70:
        raise ValueError('Incomplete KOLF per-protein coverage')
    for model in five:
        rows=[r for r in proteins if r['model']==model]
        if len(rows)!=14 or sum(int(r['images']) for r in rows)!=3486:
            raise ValueError('KOLF per-protein image count changed')
        if not math.isclose(math.fsum(float(r['score']) for r in rows)/14,means[model],abs_tol=1e-12,rel_tol=0):
            raise ValueError('KOLF protein aggregation mismatch')
    for row in read_csv(main/'pixel_paired_comparisons.csv'):
        a,b=row['contrast'].split(' minus ')
        if not math.isclose(means[a]-means[b],float(row['mean_difference']),abs_tol=1e-12,rel_tol=0):
            raise ValueError('KOLF pixel contrast mismatch')
    raw_quality=read_csv(main/'protein_quality.csv')
    raw_lookup={(r['model'],r['metric'],r['group_id']):r for r in raw_quality}
    if len(raw_lookup)!=len(raw_quality):raise ValueError('Duplicate main raw per-protein quality')
    qs=read_csv(main/'quality_model_summary.csv')
    qkeys={(r['model'],r['metric']) for r in qs};qmetrics={r['metric'] for r in qs}
    if len(qmetrics)!=76 or len(qs)!=380 or len(qkeys)!=len(qs) or qkeys!={(m,k) for m in five for k in qmetrics}:raise ValueError('Incomplete main quality summary matrix')
    main_quality_pairs=read_csv(main/'quality_paired_comparisons.csv')
    if (len(main_quality_pairs)!=456
        or {(r['metric'],r['contrast']) for r in main_quality_pairs}!={(metric,pair) for metric in qmetrics for pair in main_quality_contrasts}):
        raise ValueError('Incomplete KOLF quality contrast matrix')
    for row in qs:
        items=[raw_lookup[row['model'],row['metric'],g] for g in groups]
        defined=[x for x in items if x['mean'] not in ('','null','None')]
        if (int(row['expected_images'])!=3486 or int(row['protein_groups'])!=14 or int(row['defined_groups'])!=len(defined)
            or int(row['defined_images'])!=sum(int(x['defined_images']) for x in items)
            or sum(int(x['images']) for x in items)!=3486):raise ValueError('Main quality summary coverage mismatch')
        if len(defined)==14:
            mean=math.fsum(float(x['mean']) for x in defined)/14
            if not math.isclose(mean,float(row['protein_mean']),abs_tol=1e-12,rel_tol=0):raise ValueError('Main quality summary scalar mismatch')
        elif row['protein_mean'] not in ('','null','None'):raise ValueError('Main missing group was imputed')
    common=read_csv(main/'protein_quality_common_coverage.csv')
    lookup={(r['model'],r['metric'],r['group_id']):r for r in common}
    if len(lookup)!=len(common):raise ValueError('Duplicate KOLF common-quality row')
    for row in read_csv(main/'quality_paired_comparisons.csv'):
        if (int(row['protein_groups'])!=14 or int(row['independent_components'])!=14
            or int(row['bootstrap_seed'])!=17 or int(row['bootstrap_replicates'])!=10000
            or row['formal_significance_claim']!='False'):
            raise ValueError('KOLF quality comparison scope changed')
        a,b=row['contrast'].split(' minus ');pairs=[(lookup[a,row['metric'],g],lookup[b,row['metric'],g]) for g in groups]
        if any(x['defined_images']!=y['defined_images'] for x,y in pairs):raise ValueError('Unpaired KOLF quality coverage')
        defined=all(x['mean'] not in ('','null','None') and y['mean'] not in ('','null','None') for x,y in pairs)
        if defined:
            delta=math.fsum(float(x['mean'])-float(y['mean']) for x,y in pairs)/14
            if not math.isclose(delta,float(row['mean_difference']),abs_tol=1e-12,rel_tol=0):
                raise ValueError('KOLF paired-quality aggregation mismatch')
        elif row['mean_difference'] not in ('','null','None'):
            raise ValueError('Undefined KOLF group metric was imputed')
    summaries=read_csv(broad/'model_quality_summary.csv')
    domain_scope={'ALL':(12588,1049,875),'HPA':(12545,1049,875),'KOLF':(43,14,14)}
    summary_lookup={}
    for row in summaries:
        if row['domain'] not in domain_scope or row['model'] not in seven:raise ValueError('Unexpected broad quality domain/model')
        images,ng,nc=domain_scope[row['domain']]
        if int(row['expected_images'])!=images or int(row['protein_groups'])!=ng or not 0<=int(row['defined_groups'])<=ng:
            raise ValueError('Broad quality scope/coverage mismatch')
        key=(row['domain'],row['model'],row['metric'])
        if key in summary_lookup:raise ValueError('Duplicate broad quality summary')
        summary_lookup[key]=row
    metrics={r['metric'] for r in summaries}
    if len(summaries)!=1596 or metrics!=qmetrics or set(summary_lookup)!={(domain,model,metric) for domain in domain_scope for model in seven for metric in metrics}:
        raise ValueError('Incomplete broad summary matrix')
    broad_contrasts=main_quality_contrasts|{model+' minus '+reference for model in adapted for reference in ('TRAIN-MEAN','TRAIN-NEAREST')}
    broad_contrasts|={'TRAIN-MEAN minus R0','TRAIN-NEAREST minus R0'}
    broad_contrasts|={model+' minus L-PG' for model in ('B-PG','B-SEQ','L-SEQ','R0','TRAIN-MEAN','TRAIN-NEAREST')}
    broad_pairs=read_csv(broad/'quality_paired_comparisons.csv')
    if (len(broad_contrasts)!=22 or len(broad_pairs)!=5016
        or {(r['domain'],r['metric'],r['contrast']) for r in broad_pairs}!={(d,m,p) for d in domain_scope for m in metrics for p in broad_contrasts}):
        raise ValueError('Incomplete broader quality contrast matrix')
    for row in broad_pairs:
        images,ng,nc=domain_scope[row['domain']]
        if (int(row['expected_images'])!=images or int(row['protein_groups'])!=ng
            or int(row['independent_components'])!=nc or int(row['bootstrap_replicates'])!=10000
            or int(row['bootstrap_seed'])!=17 or row['formal_significance_claim']!='False'):
            raise ValueError('Broad paired uncertainty scope mismatch')
        a,b=row['contrast'].split(' minus ')
        if a not in seven or b not in seven:raise ValueError('Unexpected broad paired model')
        # Raw means and paired means have the same estimand only for full common coverage.
        if int(row['common_defined_images'])==images:
            left=summary_lookup[row['domain'],a,row['metric']];right=summary_lookup[row['domain'],b,row['metric']]
            if left['protein_mean'] not in ('','null','None') and right['protein_mean'] not in ('','null','None'):
                if not math.isclose(float(left['protein_mean'])-float(right['protein_mean']),float(row['mean_difference']),abs_tol=1e-12,rel_tol=0):
                    raise ValueError('Broad paired-quality mean mismatch')
    wide=read_csv(broad/'protein_quality_key_metrics.csv')
    if len(wide)!=1049*7 or len({(r['model'],r['group_id']) for r in wide})!=1049*7:
        raise ValueError('Incomplete broad key-metric protein coverage')
    historical_proteins=read_csv(root/'results/capped_test_12/protein_scores.csv')
    historical_lookup={(r['model'],r['group_id']):r for r in historical_proteins}
    for row in wide:
        original=historical_lookup[row['model'],row['group_id']]
        if row['component_id']!=original['component_id'] or int(row['images'])!=12 or row['images']!=original['images']:
            raise ValueError('Broad key-metric identity/component/image mismatch')
    for model in seven:
        model_wide=[r for r in wide if r['model']==model]
        keys=[key for key in model_wide[0] if key.startswith('cell_mask.') and not key.endswith('.defined_images')]
        for metric in keys:
            defined=[r for r in model_wide if r[metric] not in ('','null','None')]
            expected=summary_lookup['ALL',model,metric]
            if len(defined)!=int(expected['defined_groups']):raise ValueError('Broad per-protein defined group count mismatch')
            if len(defined)==1049:
                value=math.fsum(float(r[metric]) for r in defined)/1049
                if not math.isclose(value,float(expected['protein_mean']),abs_tol=1e-12,rel_tol=0):
                    raise ValueError('Broad per-protein key-metric export changed values')
            if sum(int(r[metric+'.defined_images']) for r in model_wide)!=int(expected['defined_images']):
                raise ValueError('Broad per-protein key-metric coverage mismatch')
    metadata=read_csv(main/'protein_metadata.csv')
    if len(metadata)!=14 or {r['group_id'] for r in metadata}!=groups or sum(int(r['KOLF_images']) for r in metadata)!=3486:
        raise ValueError('Main protein metadata scope mismatch')
    old=read_csv(root/'results/capped_test_12/model_scores.csv')
    if read_csv(broad/'model_scores.csv')!=old:raise ValueError('Original broad pixel context changed')
    for directory,status,images,ng,models in [(main,'COMPLETE_KOLF_FOCUS_REPORT',3486,14,five),(broad,'COMPLETE_BROAD_CAP_QUALITY_REPORT',12588,1049,seven)]:
        summary=json.loads((directory/'summary.json').read_text())
        expected_predictions=17430 if directory==main else 88116
        if summary['status']!=status or summary['images_per_model']!=images or summary['protein_groups']!=ng or set(summary['models'])!=models or summary.get('failures')!=0 or summary.get('predictions_reopened')!=expected_predictions:
            raise ValueError('Curated result completion summary mismatch')
        if summary.get('official_competition_score') is not False or summary.get('independent_confirmation') is not False:
            raise ValueError('Curated result provenance claims changed')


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
    verify_new_results(root)
    return {'status': 'PASS_PACKAGED_BYTES_AND_TABLE_CONSISTENCY', 'files_verified': len(manifest['files']), 'inference_or_scoring_rerun': False}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    args = parser.parse_args()
    print(json.dumps(verify(args.root), indent=2))


if __name__ == '__main__':
    main()
