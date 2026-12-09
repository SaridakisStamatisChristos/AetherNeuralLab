"""L protocol: sealed datasets, training-only access, frozen evaluations."""
import argparse,hashlib,importlib.util,json,math,os,pathlib,time,itertools,shutil
import numpy as np, torch,networkx as nx
from torch.nn import functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import PolynomialFeatures
from scipy.special import expit,logsumexp
ROOT=pathlib.Path(__file__).resolve().parent
SEEDS=(17,29,43,71,97,113,127,151,173,197)
SPECS={'g':('G_graph/graphlab.py','02a92d29a414a1b10a3e6ccb984bffea7224a85b'), 'i':('I_evolution/evolve.py','9b1f823621eb5a1c91f3ca8994b843ef3750f814'),'j':('J_memory/memorylab.py','6dd0a9767f57ea7eb636bae7d099db2fcb1c3a08'),'k':('K_architectures/k.py','8a2470cfee23cd658bd3c4b5505baa3e2e230f37'),'e':('E_attention/run.py','f5fb6c84666b79865f03b337041fae1a81bb29b7')}
MODES={'g':('gcn','mpnn'),'i':('gradient',),'j':('attention','bank'),'k':('stick','max1','max2'),'e':('causal','bidir')}
EPOCHS={'g':12,'i':108,'j':20,'k':18,'e':12}
SIZES={'g':32,'j':32,'k':64,'e':64}
MODELS={}
torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def save(p,x):
 p=pathlib.Path(p);t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n');os.replace(t,p)
def blob(p):
 b=p.read_bytes();return hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest()
def mod(f):
 if f not in MODELS:
  rel,h=SPECS[f];p=ROOT/'models'/f'{f}.py'
  if not p.exists():p=ROOT.parent/rel
  assert blob(p)==h,(f,blob(p));s=importlib.util.spec_from_file_location('original_'+f,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);MODELS[f]=m
 return MODELS[f]
def datafile(f,s):return ROOT/'data'/f'{f}_{s}.npz'
def store(f,s,**d):
 p=datafile(f,s);p.parent.mkdir(exist_ok=True);np.savez_compressed(p,**d)
def load(f,s,training=False):
 if training and s not in ('train','val'):raise ValueError('held-out access prohibited')
 with np.load(datafile(f,s),allow_pickle=False) as z:return dict(z)
def gdata():
 g=mod('g');buckets={};report={}
 def add(a):
  graph=nx.from_numpy_array(a);h=(len(a),nx.weisfeiler_lehman_graph_hash(graph));b=buckets.setdefault(h,[])
  if any(nx.is_isomorphic(graph,x) for x in b):return False
  b.append(graph);return True
 a=nx.to_numpy_array(nx.cycle_graph(12),dtype=np.uint8);b=nx.to_numpy_array(nx.disjoint_union(nx.cycle_graph(6),nx.cycle_graph(6)),dtype=np.uint8);assert add(a) and add(b);store('g','regular',a=np.stack([a,b]),r=np.array([0,0]),y=np.array([1,0]))
 for split,n,num,seed in [('train',12,320,180001),('val',12,100,180001),('test',12,1000,190001),('large',24,1000,190001)]:
  rng=np.random.default_rng(np.random.SeedSequence([seed,n,0 if split=='train' else 1 if split=='val' else 2]));arms=[];tries=[]
  for y in (0,1):
   rows=[];t=0
   while len(rows)<num//2 and t<12000:
    a,r=g.sample(n,y,rng,'train');t+=1
    if add(a):assert g.labels(a,r)[0]==y;rows.append((a,r,y))
   arms.append(rows);tries.append(t)
  k=min(map(len,arms));rows=arms[0][:k]+arms[1][:k];rng.shuffle(rows);assert k>0;store('g',split,a=np.stack([x[0] for x in rows]),r=np.array([x[1] for x in rows]),y=np.array([x[2] for x in rows]));report[split]={'target':num,'actual':len(rows),'attempts':tries,'accepted_before_balance':list(map(len,arms))};print('G data',split,report[split],flush=True)
 save(ROOT/'graph_generation.json',report)
def idata():
 def gen(seed,n,shift=False):
  rng=np.random.default_rng(seed);x=rng.normal(size=(n,6));y=((x[:,0]*x[:,1]+.5*x[:,2]**2-.5*x[:,3]**2)>0).astype(int);flip=rng.random(n)<(.85 if shift else .18);x[:,5]=(2*y-1)*np.where(flip,-1,1)+rng.normal(0,.35,n);return dict(x=x,y=y)
 for i,(s,n) in enumerate([('train',256),('val',128),('test',2000),('shift',2000)]):store('i',s,**gen(np.random.SeedSequence([180002 if i<2 else 190002,i]),n,s=='shift'))
 d=load('i','test');d['x'][:,5]*=-1;store('i','flip',**d)
def jdata():
 j=mod('j')
 for i,(s,n,L,mode) in enumerate([('train',640,8,'normal'),('val',160,8,'normal'),('test',1000,8,'normal'),('long64',1000,64,'normal'),('repeat',1000,8,'repeat')]):
  seed=int(np.random.SeedSequence([180003 if i<2 else 190003,i]).generate_state(1)[0]);d=j.generate(seed,n,L,mode);store('j',s,k=d['keys'],v=d['values'],q=d['query'],y=d['target'])
 d=load('j','repeat');v=d['v'];k=d['k'];q=d['q'];y=d['y'].copy()
 for a,b,x in zip(k,v,q):
  ix=np.flatnonzero(np.all(a==x,axis=1));assert len(ix)==2;b[ix]=b[ix[::-1]]
 store('j','reverse',k=k,v=v,q=q,y=v[:,-1].copy());assert np.all(v[:,-1]!=y)
def kdata():
 k=mod('k')
 for i,(s,n,L,mode,noise) in enumerate([('train',768,12,'mixed',.10),('val',192,12,'mixed',.10),('long128',2000,128,'mixed',0),('weak128',2000,128,'weak',0)]):
  seed=int(np.random.SeedSequence([180004 if i<2 else 190004,i]).generate_state(1)[0]);d=k.gen(seed,n,L,mode,noise);store('k',s,**{a:d[a] for a in ('k','v','q','y')})
 rng=np.random.default_rng(np.random.SeedSequence([190004,4]));ks=[];vs=[];qs=[];ys=[]
 for _ in range(2000):
  q=rng.choice([-1.,1.],12).astype(np.float32);a=rng.choice([-1.,1.],(96,12)).astype(np.float32);a[np.all(a==q,axis=1),0]*=-1;first=int(rng.integers(0,20));last=int(rng.integers(20,48));a[first]=a[last]=q;v=rng.integers(8,size=96);v[last]=(v[first]+int(rng.integers(1,8)))%8;bad=q.copy();bad[rng.choice(12,2,replace=False)]*=-1;a[last+1:]=bad;ks.append(a);vs.append(v);qs.append(q);ys.append(v[last])
 store('k','fresh96',k=np.stack(ks),v=np.stack(vs),q=np.stack(qs),y=np.array(ys))
 rng=np.random.default_rng(np.random.SeedSequence([190004,5]));n=2000;q=rng.choice([-1.,1.],(n,12)).astype(np.float32);a=rng.choice([-1.,1.],(n,8,12)).astype(np.float32);v=rng.integers(8,size=(n,8));y=rng.integers(8,size=n);wrong=(y+1)%8;bad=q.copy()
 for i in range(n):
  a[i,np.all(a[i]==q[i],axis=1),0]*=-1;a[i,1]=a[i,6]=q[i];v[i,1]=wrong[i];v[i,6]=y[i];bad[i,rng.choice(12,2,replace=False)]*=-1
 store('k','coherent264',k=np.concatenate((a,np.repeat(bad[:,None,:],256,axis=1)),1),v=np.concatenate((v,np.repeat(wrong[:,None],256,axis=1)),1),q=q,y=y)
def edata():
 for i,(s,n) in enumerate([('train',512),('val',128),('test',2000)]):
  rng=np.random.default_rng(np.random.SeedSequence([180005 if i<2 else 190005,i]));a=np.zeros((n,17),dtype=np.int64);a[:,1]=rng.integers(1,3,n);a[:,2:15]=rng.integers(3,7,(n,13));a[:,15]=a[:,1]+6;store('e',s,x=np.eye(9,dtype=np.float32)[a[:,:-1]],y=a[:,1:])
def seal():
 if (ROOT/'seal.json').exists():raise FileExistsError('dataset seal exists')
 for fn in (gdata,idata,jdata,kdata,edata):fn()
 d={p.name:{'sha256':sha(p),'n':len(np.load(p,allow_pickle=False)['y'])} for p in sorted((ROOT/'data').glob('*.npz'))};save(ROOT/'seal.json',{'design_sha256':sha(ROOT/'design.md'),'source_sha256':sha(__file__),'datasets':d});print('Sealed',len(d),'datasets',flush=True)
def model(f,m):
 a=mod(f)
 if f=='g':return a.Net(m,24 if m=='gcn' else 17,3,'graph')
 if f=='j':return a.Memory(m)
 if f=='k':return a.Net(m)
 if f=='e':return a.Net('attn',9,16,9,'sin','exact',m=='causal','grammar')
 raise ValueError(f)
def tensors(f,d):
 if f=='g':return torch.from_numpy(d['a']).float(),torch.from_numpy(d['r']),torch.from_numpy(d['y'])
 if f in ('j','k'):return tuple(torch.from_numpy(d[a]) for a in ('k','v','q','y'))
 return torch.from_numpy(d['x']),torch.from_numpy(d['y'])
def batches(f,d,order=None):
 t=tensors(f,d);order=np.arange(len(t[-1])) if order is None else order
 for i in range(0,len(order),SIZES[f]):yield tuple(x[order[i:i+SIZES[f]]] for x in t)
def loss(z,y):return F.cross_entropy(z.reshape(-1,z.shape[-1]),y.flatten())
def metrics(z,y,f):
 p=z.argmax(-1);r={'nll':float(np.mean(logsumexp(z,axis=-1)-np.take_along_axis(z,y[...,None],axis=-1)[...,0])),'accuracy':float((p==y).mean())}
 if f=='e':r['mode_accuracy']=float((p[:,-2]==y[:,-2]).mean())
 return r
def logits(f,m,d):
 m.eval()
 with torch.no_grad():return torch.cat([m(*b[:-1]) for b in batches(f,d)]).numpy()
def train(f,m,s,out=None):
 out=ROOT/'runs'/f'{f}_{m}_{s}' if out is None else out;out.mkdir(parents=True,exist_ok=True);jp=out/'result.json';wp=out/('weights.npz' if f=='i' else 'weights.pt');se=json.loads((ROOT/'seal.json').read_text());h={x:sha(datafile(f,x)) for x in ('train','val')};assert all(h[x]==se['datasets'][f'{f}_{x}.npz']['sha256'] for x in h);assert se['source_sha256']==sha(__file__)
 cfg=dict(family=f,mode=m,seed=s,epochs=EPOCHS[f]);start=time.perf_counter();hist=[];best=math.inf;tr=load(f,'train',True);va=load(f,'val',True)
 if jp.exists():
  r=json.loads(jp.read_text());assert r['config']==cfg and r['weights_sha256']==sha(wp) and r['data_hashes']==h and r['source_sha256']==sha(__file__);return r
 if f=='i':
  a=mod(f);w=a.init(a.FIXED,np.random.default_rng(s),True)
  for ep in range(108):
   w,l=a.update(a.FIXED,w,tr['x'],tr['y']);vl,ac=a.evaluate(a.FIXED,w,va['x'],va['y']);hist.append(dict(epoch=ep+1,train_nll=l,val_nll=vl,val_accuracy=ac,eligible=(ep+1)%12==0))
   if (ep+1)%12==0 and vl<best:best=vl;be=ep+1;state=a.flatten(w).copy()
  np.savez_compressed(wp,weights=state);params=len(state)
 else:
  torch.manual_seed(s);net=model(f,m);opt=(torch.optim.AdamW if f=='g' else torch.optim.Adam)(net.parameters(),lr=.004 if f in ('g','e') else .003);gen=torch.Generator().manual_seed(s+1000)
  for ep in range(EPOCHS[f]):
   net.train();ls=0.;order=torch.randperm(len(tr['y']),generator=gen).numpy() if f=='e' else np.random.default_rng(s*1000+ep).permutation(len(tr['y']))
   for b in batches(f,tr,order):
    z=net(*b[:-1]);l=loss(z,b[-1]);opt.zero_grad();l.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1 if f=='e' else 2);opt.step();ls+=float(l.detach())*len(b[-1])
   v=metrics(logits(f,net,va),va['y'],f);hist.append(dict(epoch=ep+1,train_nll=ls/len(order),val_nll=v['nll'],val_accuracy=v['accuracy'],eligible=True))
   if v['nll']<best:best=v['nll'];be=ep+1;state={k:t.detach().clone() for k,t in net.state_dict().items()}
  torch.save(state,wp);params=sum(t.numel() for t in state.values())
 r=dict(config=cfg,source_sha256=sha(__file__),data_hashes=h,weights_sha256=sha(wp),params=params,best_epoch=be,history=hist,seconds=time.perf_counter()-start);save(jp,r);print(f,m,s,be,round(best,5),flush=True);return r
def gfeat(a):
 d=a.sum(-1);return np.stack([d.mean(1),d.std(1),d.min(1),d.max(1),(d==1).mean(1),np.trace(a.astype(float)@a@a,axis1=1,axis2=2)/6],1)
def baselines():
 folder=ROOT/'baselines';folder.mkdir(exist_ok=True);rows={}
 for f,m in [('g','logistic'),('i','logistic'),('i','polynomial')]:
  d=load(f,'train',True);x=gfeat(d['a']) if f=='g' else d['x'];x=PolynomialFeatures(2,include_bias=False).fit_transform(x[:,:4]) if m=='polynomial' else x;start=time.perf_counter();est=LogisticRegression(max_iter=1000).fit(x,d['y']);p=folder/f'{f}_{m}.npz';np.savez_compressed(p,coef=est.coef_,intercept=est.intercept_,classes=est.classes_);rows[f'{f}_{m}']={'sha256':sha(p),'train_sha256':sha(datafile(f,'train')),'seconds':time.perf_counter()-start,'params':est.coef_.size+est.intercept_.size}
 save(folder/'fits.json',rows)
def freeze():
 se=json.loads((ROOT/'seal.json').read_text());assert all(sha(ROOT/'data'/k)==v['sha256'] for k,v in se['datasets'].items());rows={}
 for f,m,s in [(f,m,s) for f in MODES for m in MODES[f] for s in SEEDS]:
  d=ROOT/'runs'/f'{f}_{m}_{s}';r=json.loads((d/'result.json').read_text());wp=d/('weights.npz' if f=='i' else 'weights.pt');assert sha(wp)==r['weights_sha256'] and r['best_epoch']==min([q for q in r['history'] if q['eligible']],key=lambda q:q['val_nll'])['epoch'];rows[d.name]={'result_sha256':sha(d/'result.json'),'weights_sha256':sha(wp)}
 assert len(rows)==100;bs=json.loads((ROOT/'baselines'/'fits.json').read_text());assert len(bs)==3 and all(sha(ROOT/'baselines'/f'{k}.npz')==v['sha256'] for k,v in bs.items());save(ROOT/'freeze.json',{'seal_sha256':sha(ROOT/'seal.json'),'models':rows,'baselines':bs,'source_sha256':sha(__file__)});print('FROZEN',len(rows),flush=True)
def predict(f,m,s,d):
 if f=='i' and m=='gradient':
  a=mod(f);w=np.load(ROOT/'runs'/f'{f}_{m}_{s}'/'weights.npz')['weights'];return a.forward(a.FIXED,a.unflatten(a.FIXED,w),d['x'])[0]
 if m in ('logistic','polynomial'):
  p=np.load(ROOT/'baselines'/f'{f}_{m}.npz');x=gfeat(d['a']) if f=='g' else d['x'];x=PolynomialFeatures(2,include_bias=False).fit_transform(x[:,:4]) if m=='polynomial' else x;z=x@p['coef'].T+p['intercept'];return np.concatenate((np.zeros_like(z),z),axis=1)
 net=model(f,m);net.load_state_dict(torch.load(ROOT/'runs'/f'{f}_{m}_{s}'/'weights.pt',weights_only=True));return logits(f,net,d)
def oracle(f,d,last8=False):
 if f=='g':return np.array([int(nx.is_connected(nx.from_numpy_array(a))) for a in d['a']])
 if f=='i':
  x=d['x'];return ((x[:,0]*x[:,1]+.5*x[:,2]**2-.5*x[:,3]**2)>0).astype(int)
 k,v,q=d['k'],d['v'],d['q'];k=k[:,-8:] if last8 else k;v=v[:,-8:] if last8 else v;z=np.einsum('bld,bd->bl',k,q);ix=z.shape[1]-1-z[:,::-1].argmax(1);return v[np.arange(len(v)),ix]
def evaluate(f):
 frozen=json.loads((ROOT/'freeze.json').read_text());assert frozen['seal_sha256']==sha(ROOT/'seal.json') and frozen['source_sha256']==sha(__file__);se=json.loads((ROOT/'seal.json').read_text());out=ROOT/'predictions';out.mkdir(exist_ok=True);rows=[];arrays={}
 for fn,card in se['datasets'].items():
  if not fn.startswith(f+'_') or fn.endswith(('train.npz','val.npz')):continue
  assert sha(ROOT/'data'/fn)==card['sha256'];split=fn[2:-4];d=load(f,split);y=d['y'];arrays[split+'_y']=y
  for m in MODES[f]+({'g':('logistic','oracle'),'i':('logistic','polynomial','oracle'),'j':('oracle','last8'),'k':('oracle',),'e':()}[f]):
   for s in SEEDS if m in MODES[f] else (0,):
    tag=f'{split}_{m}_{s}';extra={}
    if m in ('oracle','last8'):
     p=oracle(f,d,m=='last8');r={'accuracy':float((p==y).mean()),'nll':None};assert m=='last8' or np.array_equal(p,y)
    else:
     z=predict(f,m,s,d);p=z.argmax(-1);r=metrics(z,y,f)
     if f=='e':
      rng=np.random.default_rng(np.random.SeedSequence([190005,s]));modified={**d,'x':d['x'].copy()};tokens=modified['x'][:,8:].argmax(-1);modified['x'][:,8:]=np.eye(9,dtype=np.float32)[(tokens+rng.integers(1,9,tokens.shape))%9];z2=predict(f,m,s,modified);extra['future_change_max']=float(np.abs(z[:,:8]-z2[:,:8]).max());arrays[tag+'_future_correct']=(z2.argmax(-1)==y)
     arrays[tag+'_logits_sample']=z[:32]
    arrays[tag+'_pred']=p;rows.append(dict(family=f,split=split,mode=m,seed=s,n=len(y),**r,**extra));print(f,split,m,s,round(r.get('mode_accuracy',r['accuracy']),5),flush=True)
 np.savez_compressed(out/f'{f}.npz',**arrays);save(out/f'{f}.json',rows)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['data','train','baselines','freeze','eval']);p.add_argument('family',nargs='?');a=p.parse_args()
 if a.stage=='data':seal()
 elif a.stage=='train':
  for m in MODES[a.family]:
   for s in SEEDS:train(a.family,m,s)
 elif a.stage=='baselines':baselines()
 elif a.stage=='freeze':freeze()
 else:evaluate(a.family)
