"""Deterministic full search rerun; compare all records and weights, excluding timings."""
import json, pathlib, shutil, subprocess, sys
import numpy as np
import evolve as e
ROOT=e.ROOT

def clean(x):
 if isinstance(x,dict):return {k:clean(v) for k,v in x.items() if k!='seconds'}
 if isinstance(x,list):return [clean(v) for v in x]
 return x

def run():
 dst=ROOT/'reproduction';dst.mkdir(exist_ok=True);shutil.copyfile(ROOT/'evolve.py',dst/'evolve.py')
 for stage in ('data','I1','I2','I3','I4'):
  subprocess.run([sys.executable,'evolve.py',stage],cwd=dst,check=True)
 for name in ('data.npz','heldout.npz','data_card.json'):
  assert e.sha(ROOT/name)==e.sha(dst/name),name
 assert clean(json.loads((ROOT/'I1.json').read_text()))==clean(json.loads((dst/'I1.json').read_text()))
 records=[]
 for p in sorted((ROOT/'runs').glob('*/result.json')):
  q=dst/'runs'/p.parent.name/'result.json';a=json.loads(p.read_text());b=json.loads(q.read_text());assert clean(a)==clean(b),p
  with np.load(p.parent/'weights.npz',allow_pickle=False) as x,np.load(q.parent/'weights.npz',allow_pickle=False) as y:
   assert x.files==y.files and all(np.array_equal(x[k],y[k]) for k in x.files);count=len(x.files)
  records.append({'run':p.parent.name,'weights':count,'exact_history':True,'exact_weight_vectors':True,'byte_identical_weights':a['weights_sha256']==b['weights_sha256'],'weight_sha256':b['weights_sha256']})
 result={'runs':records,'classical_objective_evaluations':6144,'classical_history_exact':True,'data_bytes_exact':True,'weight_vectors':sum(x['weights'] for x in records),'all_weight_bytes_exact':all(x['byte_identical_weights'] for x in records),'scope':'same implementation and environment, deterministic reproduction only; not independent seed trials'};e.save(ROOT/'I5_reproduction.json',result);print({k:v for k,v in result.items() if k!='runs'})
if __name__=='__main__':run()
