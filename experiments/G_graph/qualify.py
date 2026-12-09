"""Independent graph oracles, numerical replay, structural probes and sparse benchmark."""
import collections,inspect,itertools,json,math,statistics,time
import networkx as nx
import numpy as np
import torch
from scipy.special import softmax,logsumexp
from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from graphlab import ROOT,Net,load,save,sha,SPLITS,labels

def oracle(a,r):
 g=nx.from_numpy_array(a);d=nx.single_source_shortest_path_length(g,int(r));return int(nx.is_connected(g)),np.array([min(d[i],6) if i in d else 7 for i in g])
def ref(a,r,c,s):
 s={k:np.asarray(v,dtype=np.float64) for k,v in s.items()};a=a.astype(float);deg=a.sum(-1,keepdims=True);root=np.eye(a.shape[1])[r][...,None] if c['task']=='node' else np.zeros_like(deg);x=np.concatenate([np.ones_like(deg),deg/10,root],-1)
 def lin(x,k):return x@s[k+'.weight'].T+s[k+'.bias']
 x=np.maximum(lin(x,'enc'),0);b=a+np.eye(a.shape[1]);d=b.sum(-1,keepdims=True)
 for i in range(c['depth']):
  k=c['kind']
  if k=='gcn':z=(b/np.sqrt(d*d.transpose(0,2,1)))@x
  elif k=='sage':z=np.concatenate([x,(a@x)/np.maximum(deg,1)],-1)
  elif k=='mpnn':z=np.concatenate([x,a@x],-1)
  else:
   q=x@s[f'att.{i}.weight'].T;e=q[:,:,0,None]+q[:,None,:,1];e=np.where(e>=0,e,.2*e);z=softmax(np.where(b>0,e,-np.inf),axis=-1)@x
  x=np.maximum(lin(z,f'layers.{i}'),0)
 return lin(x.mean(1) if c['task']=='graph' else x,'out')
def model_load(p):
 row=json.loads(p.read_text());c=row['config'];sd=torch.load(p.parent/'weights.pt',weights_only=True);m=Net(c['kind'],c['width'],c['depth'],c['task']);m.load_state_dict(sd);m.eval();assert row['weights_sha256']==sha((p.parent/'weights.pt').read_bytes());assert row['source_sha256']==sha((ROOT/'graphlab.py').read_bytes());assert row['params']==sum(x.numel() for x in sd.values());assert row['best_epoch']==min(row['history'],key=lambda x:x['val']['nll'])['epoch'];return row,c,sd,m

def classical():
 def feat(a,r,task):
  d=a.sum(-1)
  if task=='graph':return np.stack([d.mean(1),d.std(1),d.min(1),d.max(1),(d==1).mean(1),np.trace(a.astype(float)@a@a,axis1=1,axis2=2)/6],1)
  return np.stack([d,np.eye(a.shape[1])[r],a[np.arange(len(a)),r],np.broadcast_to(d[np.arange(len(a)),r,None],d.shape)],-1).reshape(-1,4)
 out=[]
 for task in ('graph','node'):
  a,r,g,d=load('train');y=g if task=='graph' else d.ravel()
  for name,est in [('logistic',LogisticRegression(max_iter=1000)),('random_forest',RandomForestClassifier(n_estimators=50,max_depth=8,random_state=17,n_jobs=1))]:
   est.fit(feat(a,r,task),y);row={'task':task,'kind':name,'metrics':{}}
   for split in SPLITS:
    a,r,g,d=load(split);y=g if task=='graph' else d.ravel();p=est.predict(feat(a,r,task));row['metrics'][split]={'accuracy':float((p==y).mean()),'count':len(y)}
   out.append(row)
 save(ROOT/'baselines.json',out)

def structural():
 c6=nx.cycle_graph(6);tri=nx.disjoint_union(nx.complete_graph(3),nx.complete_graph(3));assert not nx.is_isomorphic(c6,tri);assert nx.weisfeiler_lehman_graph_hash(c6)==nx.weisfeiler_lehman_graph_hash(tri)
 a=np.stack([nx.to_numpy_array(g) for g in (c6,tri)]);x=torch.tensor(a,dtype=torch.float32);r=torch.zeros(2,dtype=torch.long);rows=[];smooth=[]
 for p in sorted((ROOT/'runs').glob('*/result.json')):
  row,c,sd,m=model_load(p)
  if c['task']=='graph':
   with torch.no_grad():z=m(x,r).numpy()
   err=float(np.max(np.abs(z[0]-z[1])));assert err<1e-5;rows.append({'id':c['id'],'logit_difference':err,'predictions':z.argmax(-1).tolist(),'true':[1,0]})
  if c['task']=='node' and c['kind']=='gcn':
   a1,r1,_,_=load('test');a1=torch.tensor(a1,dtype=torch.float32);r1=torch.tensor(r1)
   with torch.no_grad():_,states=m(a1,r1,True)
   smooth.append({'id':c['id'],'layer_mean_node_variance':[float(h.var(1,unbiased=False).mean()) for h in states],'layer_relative_variance':[float(h.var(1,unbiased=False).mean()/(h.square().mean()+1e-12)) for h in states]})
 # Exact linear diffusion sensitivity: full binary tree vs path, source at root, depth d, unit scalar features.
 squash=[]
 for depth in range(1,8):
  for name,g in [('tree',nx.balanced_tree(2,depth)),('path',nx.path_graph(depth+1))]:
   a=nx.to_numpy_array(g)+np.eye(len(g));P=a/a.sum(1,keepdims=True);w=np.linalg.matrix_power(P,depth)[0];far=[v for v,k in nx.single_source_shortest_path_length(g,0).items() if k==depth];squash.append({'depth':depth,'graph':name,'far_nodes':len(far),'per_far_node_sensitivity':float(w[far].mean()),'total_far_sensitivity':float(w[far].sum())})
 save(ROOT/'G3_structural.json',{'wl_witness':rows,'smoothing':smooth,'linear_diffusion_sensitivity':squash,'scope':'linear random-walk diffusion sensitivity, not learned-network oversquashing proof'})

def sparse_bench():
 rng=np.random.default_rng(42);rows=[]
 for n in (128,512,2048,4096):
  a=np.zeros((n,n),dtype=np.float32)
  for j in range(1,4):i=np.arange(n);a[i,(i+j)%n]=a[(i+j)%n,i]=1
  a+=np.eye(n,dtype=np.float32);a/=a.sum(1,keepdims=True);s=csr_matrix(a);x=rng.normal(size=(n,24)).astype(np.float32);err=float(np.max(np.abs(a@x-s@x)));assert err<1e-5
  timings={}
  for name,m in [('dense',a),('csr',s)]:
   for _ in range(3):m@x
   t=[]
   for _ in range(15):start=time.perf_counter_ns();m@x;t.append((time.perf_counter_ns()-start)/1e6)
   timings[name]={'median_ms':statistics.median(t),'samples_ms':t}
  rows.append({'nodes':n,'nnz':s.nnz,'dense_bytes':a.nbytes,'csr_bytes':s.data.nbytes+s.indices.nbytes+s.indptr.nbytes,'max_error':err,'timings':timings})
 save(ROOT/'G4_sparse.json',rows)

def audit():
 allrows={k:load(k) for k in ('train',)+SPLITS};seen=set();isobuckets=collections.defaultdict(list);iso_cross=[];checked=0
 for split,(aa,rr,gg,dd) in allrows.items():
  for i,(a,r,y,d) in enumerate(zip(aa,rr,gg,dd)):
   assert np.array_equal(a,a.T) and not a.diagonal().any();q,n=oracle(a,r);assert q==y and np.array_equal(n,d);checked+=1
   if split=='corrupt':continue
   key=(len(a),sha(a.tobytes()));assert key not in seen;seen.add(key);g=nx.from_numpy_array(a);h=nx.weisfeiler_lehman_graph_hash(g)
   for prev,j,g0 in isobuckets[h]:
    if prev!=split and nx.is_isomorphic(g,g0):iso_cross.append([prev,j,split,i]);break
   isobuckets[h].append((split,i,g))
 # External graph fixtures independently authored/packaged in NetworkX. Root sweep on each graph; no retraining.
 ext=[];extdata={}
 for name,fn in [('karate',nx.karate_club_graph),('davis',nx.davis_southern_women_graph),('florentine',nx.florentine_families_graph)]:
  g=fn();a=nx.to_numpy_array(g,weight=None,dtype=np.uint8);aa=np.repeat(a[None],len(a),axis=0);rr=np.arange(len(a));lab=[oracle(a,r) for r in rr];extdata[name]=(aa,rr,np.array([l[0] for l in lab]),np.stack([l[1] for l in lab]));np.savez_compressed(ROOT/f'external_{name}.npz',a=a,root=rr,graph=extdata[name][2],node=extdata[name][3]);ext.append({'name':name,'nodes':len(a),'edges':g.number_of_edges(),'adjacency_sha256':sha(a.tobytes()),'provider':'NetworkX '+nx.__version__,'generator_source_sha256':sha(inspect.getsource(fn).encode()),'source_doc':inspect.getdoc(fn),'weight_policy':'unweighted simple adjacency'})
 save(ROOT/'external_provenance.json',ext);runs=[];rng=np.random.default_rng(123)
 for p in sorted((ROOT/'runs').glob('*/result.json')):
  row,c,sd,m=model_load(p);replays={};perms=[]
  for split,data in {**{k:allrows[k] for k in SPLITS},**extdata}.items():
   a,r,g,d=data;y=g if c['task']=='graph' else d;z=ref(a,r,c,sd)
   with torch.no_grad():t=m(torch.tensor(a,dtype=torch.float32),torch.tensor(r)).numpy()
   err=float(np.max(np.abs(z-t)));nll=float(np.mean(logsumexp(z,axis=-1)-np.take_along_axis(z,y[...,None],-1)[...,0]));acc=float((z.argmax(-1)==y).mean());assert err<2e-3,(c,split,err)
   if split in SPLITS:
    v=row['metrics'][split];assert abs(nll-v['nll'])<2e-5 and abs(acc-v['accuracy'])<1e-9,(c,split,nll,v)
   replays[split]={'nll':nll,'accuracy':acc,'max_logit_error':err,'count':int(y.size)}
   perm=rng.permutation(a.shape[1]);rp=np.argsort(perm)[r];ap=a[:,perm][:,:,perm]
   with torch.no_grad():zp=m(torch.tensor(ap,dtype=torch.float32),torch.tensor(rp)).numpy()
   er=float(np.max(np.abs(zp-(t if c['task']=='graph' else t[:,perm]))));assert er<2e-3;perms.append(er)
  runs.append({'id':c['id'],'replays':replays,'permutation_max_error':max(perms)})
 save(ROOT/'G5_audit.json',{'oracle_graphs':checked,'exact_unique_noncorrupt':len(seen),'cross_split_isomorphism_witnesses':iso_cross,'runs':runs,'independence':'NumPy/SciPy numerical implementation, NetworkX graph oracles and packaged empirical graphs; same execution environment, no institutional replication'})
 print('G5',checked,'oracle graphs',len(runs),'models',len(iso_cross),'cross-split isomorphism witnesses', 'max error',max(v['max_logit_error'] for q in runs for v in q['replays'].values()))
if __name__=='__main__':
 classical();structural();sparse_bench();audit()
