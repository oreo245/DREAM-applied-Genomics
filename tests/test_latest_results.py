"""Dependency-free integrity checks for the latest KOLF/quality presentation."""
import csv,json,pathlib,subprocess,sys,unittest
from unittest.mock import patch
ROOT=pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from dream_results import read_scores,read_quality,render_quality
from helper_scripts.verify_snapshot import verify_new_results

class LatestResultsTests(unittest.TestCase):
 def test_all_completed_new_tables(self):verify_new_results(ROOT)
 def test_main_scope_covers_five_models(self):
  rows=read_scores('kolf-main');self.assertEqual(len(rows),5)
  self.assertTrue(all(int(r['images'])==3486 and int(r['protein_groups'])==14 for r in rows))
 def test_default_cli_is_kolf(self):
  p=subprocess.run([sys.executable,str(ROOT/'dream_results.py'),'--format','json'],capture_output=True,text=True,check=True)
  self.assertEqual(json.loads(p.stdout)['scope'],'kolf-main')
 def test_quality_cli_keeps_all_models_and_directions(self):
  rows=read_quality('kolf-main');self.assertEqual(len(rows),5)
  text=render_quality(rows,'kolf-main','markdown');self.assertIn('Masked RMSE ↓',text);self.assertIn('descriptive',text)
  p=subprocess.run([sys.executable,str(ROOT/'dream_results.py'),'--quality','--format','json'],capture_output=True,text=True,check=True)
  output=json.loads(p.stdout)
  self.assertEqual(len(output['models']),5)
  self.assertEqual(output['kind'],'research_image_quality_diagnostics')
  self.assertEqual(output['result_role'],'main')
 def test_missing_whole_quality_metric_is_rejected(self):
  from helper_scripts import verify_snapshot as v
  original=v.read_csv
  def without_metric(path):
   rows=original(path)
   if path.name=='quality_model_summary.csv':
    return [row for row in rows if row['metric']!='cell_mask.mae']
   return rows
  with patch.object(v,'read_csv',side_effect=without_metric):
   with self.assertRaisesRegex(ValueError,'quality summary matrix'):v.verify_new_results(ROOT)
 def test_broad_quality_seven_models_all_domains(self):
  for d,n in [('ALL',12588),('HPA',12545),('KOLF',43)]:
   rows=read_quality('broad-cap-quality',domain=d);self.assertEqual(len(rows),7)
   self.assertTrue(all(int(r['images'])==n for r in rows))
 def test_missing_quality_scope_and_domain_fail(self):
  with self.assertRaises(ValueError):read_quality('validation')
  with self.assertRaises(ValueError):read_quality('kolf-main',domain='HPA')
  p=subprocess.run([sys.executable,str(ROOT/'dream_results.py'),'--scope','validation','--quality'],capture_output=True,text=True)
  self.assertNotEqual(p.returncode,0);self.assertIn('not available',p.stderr)
 def test_domain_without_quality_is_rejected(self):
  p=subprocess.run([sys.executable,str(ROOT/'dream_results.py'),'--domain','HPA'],capture_output=True,text=True)
  self.assertNotEqual(p.returncode,0);self.assertIn('requires --quality',p.stderr)
 def test_old_scope_outputs_remain_available(self):
  self.assertEqual(len(read_scores('capped-test-12')),7);self.assertEqual(len(read_scores('validation')),4)
if __name__=='__main__':unittest.main()
