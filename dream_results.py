#!/usr/bin/env python3
"""Display verified, saved KOLF/generalization tables; no inference or scoring."""
from __future__ import annotations
import argparse,csv,io,json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
SCOPES={'kolf-main':'kolf_full_v1','broad-cap-quality':'broad_cap_quality_v1','capped-test-12':'capped_test_12','validation':'validation'}
QUALITY_COLUMNS=(('cell_mask.mae','Masked MAE ↓'),('cell_mask.rmse','Masked RMSE ↓'),('cell_mask.ssim','Masked SSIM ↑'),('cell_mask.cosine','Masked cosine ↑'),('cell_mask.gradient_rmse','Gradient RMSE ↓'),('cell_mask.sharpness_ratio','Sharpness ratio (descriptive)'))

def read_scores(scope: str, root: Path=ROOT)->list[dict[str,str]]:
 with (root/'results'/SCOPES[scope]/'model_scores.csv').open(newline='') as stream:return list(csv.DictReader(stream))

def read_quality(scope: str, root: Path=ROOT, domain: str='ALL')->list[dict[str,str]]:
 if scope not in ('kolf-main','broad-cap-quality'):raise ValueError('Quality diagnostics are not available for scope '+scope)
 if scope=='kolf-main' and domain not in ('ALL','KOLF'):raise ValueError('KOLF-main contains only the KOLF domain')
 name='quality_model_summary.csv' if scope=='kolf-main' else 'model_quality_summary.csv'
 with (root/'results'/SCOPES[scope]/name).open(newline='') as stream:
  rows=[r for r in csv.DictReader(stream) if scope=='kolf-main' or r['domain']==domain]
 if not rows:raise ValueError('No diagnostic rows for selected domain')
 grouped={}
 for row in rows:
  if row['metric'] not in dict(QUALITY_COLUMNS):continue
  value=grouped.setdefault(row['model'],{'model':row['model'],'images':row['expected_images'],'protein_groups':row['protein_groups']})
  value[row['metric']]=row['protein_mean'];value[row['metric']+'.defined_images']=row['defined_images']
  value[row['metric']+'.defined_groups']=row['defined_groups']
 for row in grouped.values():
  if any(k not in row for k,_ in QUALITY_COLUMNS):raise ValueError('Incomplete quality metric roster')
 return list(grouped.values())

def render(rows:list[dict[str,str]],scope:str,output_format:str)->str:
 if output_format=='json':return json.dumps({'scope':scope,'models':rows},indent=2)+'\n'
 if output_format=='csv':
  stream=io.StringIO(newline='');writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows);return stream.getvalue()
 titles={'kolf-main':'Completed KOLF TEST: main competition-domain evaluation','broad-cap-quality':'Completed broader capped TEST: secondary generalization','capped-test-12':'Completed capped TEST: up to 12 images per protein group','validation':'Completed full validation: development cohort'}
 lines=['# '+titles[scope],'','| Model | Protein mean | 95% component-bootstrap interval | Pooled score | Images |','|---|---:|---|---:|---:|']
 for row in rows:
  low,high=json.loads(row['protein_mean_ci95']);lines.append(f"| {row['model']} | {float(row['protein_mean']):.6f} | [{low:.6f}, {high:.6f}] | {float(row['pooled_score']):.6f} | {int(row['images']):,} |")
 lines+=['','Higher public pixel scores are better. Saved local-holdout results are not an official DREAM score.']
 if scope=='kolf-main':lines.append('3,486 KOLF images, 14 protein groups/components, seed 17; previously examined groups. Use --quality for complementary image diagnostics.')
 if scope in ('capped-test-12','broad-cap-quality'):lines.append('The full uncapped TEST is not evaluated by this command.')
 return '\n'.join(lines)+'\n'

def render_quality(rows:list[dict[str,str]],scope:str,output_format:str,domain:str='ALL')->str:
 if output_format=='json':return json.dumps({'scope':scope,'domain':'KOLF' if scope=='kolf-main' else domain,'kind':'research_image_quality_diagnostics','result_role':'main' if scope=='kolf-main' else 'secondary','models':rows},indent=2)+'\n'
 if output_format=='csv':
  stream=io.StringIO(newline='');writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows);return stream.getvalue()
 title='Main KOLF image-quality diagnostics' if scope=='kolf-main' else 'Secondary broader capped image-quality diagnostics: '+domain
 lines=['# '+title,'','| Model | '+' | '.join(label for _,label in QUALITY_COLUMNS)+' |','|---|'+'|'.join('---:' for _ in QUALITY_COLUMNS)+'|']
 for row in rows:
  values=['undefined' if row[key] in ('','null','None') else f'{float(row[key]):.6f}' for key,_ in QUALITY_COLUMNS]
  lines.append('| '+row['model']+' | '+' | '.join(values)+' |')
 lines+=['','Protein-weighted means of per-image diagnostics; coverage counts remain in JSON/CSV exports.','Sharpness ratios are descriptive: larger values can reflect useful detail or artifacts. Read them with target fidelity.','Paired uncertainty is in quality_paired_comparisons.csv. These diagnostics are not the official four-dimension DREAM score.']
 return '\n'.join(lines)+'\n'

def main(argv:list[str]|None=None)->int:
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--scope',choices=SCOPES,default='kolf-main')
 parser.add_argument('--quality',action='store_true',help='Display masked quality metrics rather than the public pixel score.')
 parser.add_argument('--domain',choices=('ALL','HPA','KOLF'),default='ALL',help='Domain for broad-cap-quality diagnostics.')
 parser.add_argument('--model',action='append');parser.add_argument('--format',choices=('markdown','csv','json'),default='markdown')
 parser.add_argument('--verify',action='store_true');args=parser.parse_args(argv)
 if args.domain!='ALL' and not args.quality:parser.error('--domain requires --quality')
 if args.verify:
  from helper_scripts.verify_snapshot import verify
  checked=verify(ROOT);print(f"Verified {checked['files_verified']} packaged files.",file=sys.stderr)
 try:rows=read_quality(args.scope,domain=args.domain) if args.quality else read_scores(args.scope)
 except ValueError as e:parser.error(str(e))
 if args.model:
  missing=set(args.model)-{r['model'] for r in rows}
  if missing:parser.error('Models absent from this cohort: '+', '.join(sorted(missing)))
  rows=[r for r in rows if r['model'] in args.model]
 sys.stdout.write(render_quality(rows,args.scope,args.format,args.domain) if args.quality else render(rows,args.scope,args.format));return 0
if __name__=='__main__':raise SystemExit(main())
