"""Independent numerical replays, semantic checks and selected retraining."""
import collections,hashlib,importlib.util,io,itertools,json,math,pathlib,sys,zipfile
import numpy as np,torch,networkx as nx
from scipy.special import expit,logsumexp
import lab
ROOT=lab.ROOT
REFS={'g':('G_graph/qualify.py','graphlab','77d5c63e43d5cab46c667abb5630254c22fcc584'),'j':('J_memory/audit.py','memorylab','985c74d8049a7fb7049bf0c150321bab3feef623'),'k':('K_architectures/audit.py','k','c08bab880b0279fc6b97def737f5ff106ead1042'),'e':('E_attention/audit.py','run','7678407cdfeafc22dd7cc4fcb6c19c054f632500')}
def refmod(f):
 rel,alias,h=REFS[f];p=ROOT/'models'/f'{f}_reference.py'
 if not p.exists():p=ROOT.parent/rel
 assert lab.blob(p)==h;old=sys.modules.get(alias);sys.modules[alias]=lab.mod(f)
 try:
  s=importlib.util.spec_from_file_location('reference_'+f,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
 finally:
  if old is None:del sys.modules[alias]
  else:sys.modules[alias]=old

def data_audit():
 se=json.loads((ROOT/'seal.json').read_text());result={};groups={};seen={};graph_buckets=collections.defaultdict(list);historical_graphs={};overlap={}
 def key(g):return (len(g),tuple(sorted(d for _,d in g.degree())),nx.weisfeiler_lehman_graph_hash(g,iterations=4))
 def walk(b):
  if not b:return
  with zipfile.ZipFile(io.BytesIO(b)) as z:
   for n in z.namelist():
    if n.endswith('.zip'):walk(z.read(n))
    elif n.startswith('G/') and n.endswith('.npz') and '/data_' in n:
     with np.load(io.BytesIO(z.read(n)),allow_pickle=False) as d:
      if 'a' in d:historical_graphs[n]=d['a']
 p=ROOT.parent.parent/'AetherNeuralLab_Campaigns_ABCDEFGHIJK_L0.zip'
 if p.exists():walk(p.read_bytes())
 hist=collections.defaultdict(list)
 for name,aa in historical_graphs.items():
  for a in aa:
   g=nx.from_numpy_array(a);hist[key(g)].append((name,g))
 for name,c in se['datasets'].items():
  f,s=name[0],name[2:-4];assert lab.sha(ROOT/'data'/name)==c['sha256'];d=lab.load(f,s);y=d['y'];assert len(y)==c['n'];n=len(y);duplicates=0
  if f=='g':
   hits=[]
   for a,label in zip(d['a'],y):
    assert np.array_equal(a,a.T) and not a.diagonal().any();front=[0];visited={0}
    while front:
     i=front.pop()
     for j in np.flatnonzero(a[i]):
      if int(j) not in visited:visited.add(int(j));front.append(int(j))
    assert (len(visited)==len(a))==bool(label);g=nx.from_numpy_array(a);h=key(g);assert not any(nx.is_isomorphic(g,b) for b in graph_buckets[h]);graph_buckets[h].append(g);hits.append(any(nx.is_isomorphic(g,b) for _,b in hist[h]))
   assert sum(y)==n//2;overlap[s]={'historical_isomorphic_count':int(sum(hits)),'n':n,'historical_graph_archive_available':bool(hist)};np.save(ROOT/f'g_{s}_historical_overlap.npy',np.array(hits))
  elif f=='i':
   x=d['x'];assert np.array_equal((x[:,0]*x[:,1]+.5*x[:,2]**2-.5*x[:,3]**2>0).astype(int),y);ids=[hashlib.sha256(a.tobytes()).hexdigest() for a in x];duplicates=len(ids)-len(set(ids));assert not seen.setdefault(f,set()).intersection(ids);seen[f].update(ids)
   if s=='flip':orig=lab.load('i','test');assert np.array_equal(x[:,:5],orig['x'][:,:5]) and np.array_equal(x[:,5],-orig['x'][:,5]) and np.array_equal(y,orig['y'])
  elif f in ('j','k'):
   ids=[]
   for a,b,q,label in zip(d['k'],d['v'],d['q'],y):
    matches=np.flatnonzero(np.all(a==np.sign(q),axis=1));assert len(matches) and b[matches[-1]]==label,(f,s);ids.append(hashlib.sha256(a.tobytes()+b.tobytes()+q.tobytes()).hexdigest())
   duplicates=len(ids)-len(set(ids));assert not seen.setdefault(f,set()).intersection(ids);seen[f].update(ids)
  else:
   a=d['x'].argmax(-1);assert np.array_equal(a[:,1:],y[:,:-1]) and np.all(a[:,15]==a[:,1]+6) and np.all(y[:,-1]==0);ids=[hashlib.sha256(x.tobytes()).hexdigest() for x in a];duplicates=len(ids)-len(set(ids));assert not seen.setdefault(f,set()).intersection(ids);seen[f].update(ids)
  assert duplicates==0,(name,duplicates);result[name]={'n':n,'labels_verified':True,'exact_duplicate_count':duplicates}
 a=lab.load('j','repeat');b=lab.load('j','reverse');assert np.array_equal(a['k'],b['k']) and np.array_equal(a['q'],b['q']) and np.all(a['y']!=b['y']);
 for k,q,v,w in zip(a['k'],a['q'],a['v'],b['v']):
  ix=np.flatnonzero(np.all(k==q,axis=1));assert len(ix)==2;vv=v.copy();vv[ix]=vv[ix[::-1]];assert np.array_equal(vv,w)
 return dict(datasets=result,graph_distinct_count=sum(map(len,graph_buckets.values())),graph_historical_overlap=overlap,paired_J_conflicts=len(a['y']),note='Fresh graph partitions mutually isomorphism-disjoint, but historical G overlap measured separately. No historical-overlap exclusion used for confirmatory endpoint.')
def reference(f,m,s,d,sd,refs):
 if f=='g':return refs[f].ref(d['a'],d['r'],{'task':'graph','kind':m,'depth':3},sd)
 if f=='i':
  v=torch.from_numpy(sd);x=torch.from_numpy(d['x']);return ((x@v[:96].reshape(6,16)+v[96:112]).tanh()@v[112:144].reshape(16,2)+v[144:]).numpy()
 if f=='j':return refs[f].reference(m,d['k'],d['v'],d['q'],sd)
 if f=='k':return refs[f].reference(m,sd,d['k'],d['v'],d['q'])
 return refs[f].forward({k:v.numpy().astype(float) for k,v in sd.items()},('E3','grammar',16,'attn',16,'sin','exact',m=='causal',s,12),d['x'].astype(float))
def check_baseline(f,m,d,p):
 w=np.load(ROOT/'baselines'/f'{f}_{m}.npz');x=d.get('x')
 if f=='g':
  z=[]
  for a in d['a']:
   graph=nx.from_numpy_array(a);deg=np.array([v for _,v in graph.degree()]);z.append([deg.mean(),deg.std(),deg.min(),deg.max(),np.mean(deg==1),sum(nx.triangles(graph).values())/3])
  x=np.array(z)
 elif m=='polynomial':x=np.column_stack([x[:,:4]]+[x[:,i]*x[:,j] for i,j in itertools.combinations_with_replacement(range(4),2)])
 zz=x@w['coef'].T+w['intercept'];assert np.array_equal((zz.ravel()>0).astype(int),p);return int(len(p))
def run():
 da=data_audit();refs={f:refmod(f) for f in REFS};freeze=json.loads((ROOT/'freeze.json').read_text());rows=[];nlog=0;dis=0;maxerr=0.;maxloss=0.;basechecks=0;semantic=[];paired=[];n=0
 for f,modes in lab.MODES.items():
  with np.load(ROOT/'predictions'/f'{f}.npz',allow_pickle=False) as zz:
   for r in json.loads((ROOT/'predictions'/f'{f}.json').read_text()):
    s,m,split=r['seed'],r['mode'],r['split'];tag=f'{split}_{m}_{s}';d=lab.load(f,split);pred=zz[tag+'_pred'];y=d['y'];assert np.array_equal(zz[split+'_y'],y);assert np.mean(pred==y)==r['accuracy']
    if m not in modes:
     if m in ('logistic','polynomial'):basechecks+=check_baseline(f,m,d,pred)
     elif m in ('oracle','last8'):
      if f in ('g','i'):assert np.array_equal(pred,y)
      else:
       result=[]
       for a,b,q in zip(d['k'],d['v'],d['q']):
        start=max(0,len(a)-8) if m=='last8' else 0;i=max(range(start,len(a)),key=lambda i:(float(a[i]@q),i));result.append(b[i])
       assert np.array_equal(pred,result)
      basechecks+=len(pred)
     continue
    p=ROOT/'runs'/f'{f}_{m}_{s}';cfg=json.loads((p/'result.json').read_text());w=p/('weights.npz' if f=='i' else 'weights.pt');assert lab.sha(w)==cfg['weights_sha256']==freeze['models'][p.name]['weights_sha256'];assert lab.sha(p/'result.json')==freeze['models'][p.name]['result_sha256'];assert cfg['best_epoch']==min([q for q in cfg['history'] if q['eligible']],key=lambda q:q['val_nll'])['epoch'];sd=np.load(w)['weights'] if f=='i' else torch.load(w,weights_only=True);assert np.isfinite(sd).all() if f=='i' else all(torch.isfinite(x).all() for x in sd.values())
    ref=np.concatenate([reference(f,m,s,{k:v[i:i+64] for k,v in d.items()},sd,refs) for i in range(0,len(y),64)]);err=float(np.max(abs(ref[:32]-zz[tag+'_logits_sample'])));maxerr=max(maxerr,err);assert err<3e-4,(tag,err);nlog+=ref.size;delta=float(abs(lab.metrics(ref,y,f)['nll']-r['nll']));maxloss=max(maxloss,delta);assert delta<3e-5;neq=int(np.sum(ref.argmax(-1)!=pred));dis+=neq;n+=pred.size
    # Near-tie differences are recorded; bound changed classifications by numerical margin.
    if neq:
     mismatch=ref.argmax(-1)!=pred;sortedz=np.sort(ref[mismatch],axis=-1);assert np.max(sortedz[:,-1]-sortedz[:,-2])<3e-4
    rows.append(dict(family=f,mode=m,seed=s,split=split,n_predictions=pred.size,disagreements=neq,logit_sample_max_error=err,nll_error=delta))
    if f=='e':
     rng=np.random.default_rng(np.random.SeedSequence([190005,s]));modified={**d,'x':d['x'].copy()};tokens=modified['x'][:,8:].argmax(-1);modified['x'][:,8:]=np.eye(9,dtype=np.float32)[(tokens+rng.integers(1,9,tokens.shape))%9];z2=np.concatenate([reference(f,m,s,{k:v[i:i+64] for k,v in modified.items()},sd,refs) for i in range(0,len(y),64)]);change=float(np.max(abs(ref[:,:8]-z2[:,:8])));assert m!='causal' or change<=1e-6;assert abs(change-r['future_change_max'])<3e-4;semantic.append(dict(seed=s,mode=m,reference_change=change,primary_change=r['future_change_max']))
   if f=='j':
    for s in lab.SEEDS:
     a=zz[f'repeat_attention_{s}_pred'];b=zz[f'reverse_attention_{s}_pred'];acc=float((np.sum(a==zz['repeat_y'])+np.sum(b==zz['reverse_y']))/(2*len(a)));assert np.array_equal(a,b) and acc<=.5;paired.append(dict(seed=s,order_free_paired_accuracy=acc))
   if f=='g':
    for s in lab.SEEDS:
     for m in modes:assert len(set(zz[f'regular_{m}_{s}_pred'].tolist()))==1
 result=dict(data=da,model_split_replays=len(rows),individual_predictions=n,reference_logit_elements=nlog,prediction_disagreements=dis,max_sample_logit_error=maxerr,max_nll_error=maxloss,baseline_prediction_checks=basechecks,causal_interventions=semantic,order_reversal=paired,rows=rows,scope='Separate historical NumPy/SciPy numerical forward implementations and PyTorch reference for NumPy I; same host and generator. Full predicted class and NLL replay, sample logits first 32 per model/split; no provider independence claim.');lab.save(ROOT/'L5_audit.json',result);print({k:v for k,v in result.items() if k not in ('rows','data','causal_interventions','order_reversal')},flush=True)
def reproduce():
 rows=[]
 for f,m in [('g','mpnn'),('i','gradient'),('j','bank'),('k','max1'),('e','causal')]:
  s=17;p=ROOT/'runs'/f'{f}_{m}_{s}';a=json.loads((p/'result.json').read_text());b=lab.train(f,m,s,ROOT/'reproduction'/p.name);assert a['weights_sha256']==b['weights_sha256'] and a['history']==b['history'] and a['best_epoch']==b['best_epoch'];rows.append(dict(family=f,mode=m,seed=s,epochs=a['config']['epochs'],weight_sha256=a['weights_sha256'],byte_identical=True,history_exact=True))
 lab.save(ROOT/'L5_reproduction.json',rows);print('full repeat fits',len(rows))
if __name__=='__main__':
 if len(sys.argv)>1 and sys.argv[1]=='reproduce':reproduce()
 else:run()
