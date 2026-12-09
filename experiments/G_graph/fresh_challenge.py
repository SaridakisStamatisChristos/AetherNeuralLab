"""Frozen-model challenge: independently generated regular graphs with matched degree."""
import collections,json,statistics
import networkx as nx
import numpy as np
import torch
from graphlab import ROOT,load,save,sha,SPLITS
from qualify import oracle,ref,model_load

def run():
 rng=np.random.default_rng(69031);known=collections.defaultdict(list);strict=ROOT/'strict'
 for split in ('train',)+SPLITS:
  if split=='corrupt':continue
  for a in load(split)[0]:
   g=nx.from_numpy_array(a);known[nx.weisfeiler_lehman_graph_hash(g)].append(g)
 rows={};audit={}
 for n in (12,24):
  out=[];seen=set();accepted=collections.defaultdict(list);attempts=0
  for y in (0,1):
   k=0
   while k<24:
    attempts+=1;assert attempts<5000
    def regular(size):return nx.random_regular_graph(3,size,seed=int(rng.integers(2**31)))
    g=regular(n) if y else nx.disjoint_union(regular(n//2),regular(n//2))
    if int(nx.is_connected(g))!=y:continue
    h=nx.weisfeiler_lehman_graph_hash(g)
    if any(nx.is_isomorphic(g,g0) for g0 in known[h]):continue
    a=nx.to_numpy_array(g,dtype=np.uint8);p=rng.permutation(n);a=a[p][:,p];key=sha(a.tobytes())
    if key in seen:continue
    seen.add(key);r=int(rng.integers(n));q,d=oracle(a,r);assert q==y and np.all(a.sum(1)==3);out.append((a,r,q,d));accepted[h].append(g);k+=1
  a,r,g,d=(np.stack([v[i] for v in out]) for i in range(4));np.savez_compressed(ROOT/f'fresh_regular_{n}.npz',a=a,root=r,graph=g,node=d);rows[n]=(a,r,g,d);unique=[]
  for bucket in accepted.values():
   reps=[]
   for graph in bucket:
    if not any(nx.is_isomorphic(graph,old) for old in reps):reps.append(graph)
   unique.extend(reps)
  audit[n]={'graphs':len(a),'unique_unrooted_structures':len(unique),'attempts':attempts,'prior_isomorphism_matches':0,'class_counts':np.bincount(g).tolist()}
 result=[]
 # model_load checks source identity against original graphlab.py (same bytes).
 for p in sorted((strict/'runs').glob('*/result.json')):
  row,c,sd,m=model_load(p);scores={}
  for n,(a,r,g,d) in rows.items():
   y=g if c['task']=='graph' else d;z=ref(a,r,c,sd)
   with torch.no_grad():t=m(torch.tensor(a,dtype=torch.float32),torch.tensor(r)).numpy()
   err=float(np.max(np.abs(z-t)));assert err<2e-3;pred=z.argmax(-1);scores[n]={'accuracy':float((pred==y).mean()),'count':int(y.size),'max_logit_error':err}
   if c['task']=='graph':assert abs(scores[n]['accuracy']-.5)<1e-10
  result.append({'id':c['id'],'scores':scores})
 save(ROOT/'G5_fresh_regular.json',{'seed':69031,'generator':'NetworkX random_regular_graph, independently implemented from original generator','license':'original synthetic research data','partitions':audit,'models':result,'limitations':'post-audit falsification only; within-split graph isomorphs retained and quantified, not IID structural units; no tuning or retraining'})
 print('Fresh degree-matched challenge',audit,'all graph classifiers at 50%')
if __name__=='__main__':run()
