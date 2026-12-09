"""Preserve original data; remove cross-partition isomorphs before refitting."""
import collections,json,shutil
import numpy as np
import networkx as nx
from graphlab import ROOT,load,save,SPLITS,sha

def run():
 dst=ROOT/'strict';dst.mkdir(exist_ok=True);buckets=collections.defaultdict(list);records={}
 for split in ('train','val','test','large','path','dense'):
  a,r,g,d=load(split);keep=[];drop=[];new=[]
  for i,adj in enumerate(a):
   graph=nx.from_numpy_array(adj);h=nx.weisfeiler_lehman_graph_hash(graph);match=next(((s,j) for s,j,old in buckets[h] if nx.is_isomorphic(graph,old)),None)
   if match is not None and split!='train':drop.append({'index':i,'matches':match});continue
   keep.append(i);new.append((h,split,i,graph))
  for h,s,i,graph in new:buckets[h].append((s,i,graph))
  np.savez_compressed(dst/f'data_{split}.npz',a=a[keep],root=r[keep],graph=g[keep],node=d[keep]);records[split]={'keep':keep,'drop':drop,'class_counts':np.bincount(g[keep],minlength=2).tolist()}
 # Paired corruption retains the repaired held-out test indices; labels already recomputed.
 a,r,g,d=load('corrupt');k=records['test']['keep'];np.savez_compressed(dst/'data_corrupt.npz',a=a[k],root=r[k],graph=g[k],node=d[k]);records['corrupt']={'keep':k,'paired':True,'class_counts':np.bincount(g[k],minlength=2).tolist()}
 save(dst/'data_provenance.json',{'parent':'../data_provenance.json','policy':'exact unrooted graph isomorphism exclusion against all earlier noncorrupt partitions; same-partition isomorphs retained; corruption paired','records':records,'parent_data_sha256':{k:sha((ROOT/f'data_{k}.npz').read_bytes()) for k in ('train',)+SPLITS}})
 print({k:(len(v['keep']),v['class_counts']) for k,v in records.items()})
if __name__=='__main__':run()
