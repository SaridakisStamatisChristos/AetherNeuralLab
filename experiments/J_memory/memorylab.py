"""CPU episodic retrieval and continual learning, frozen validation selection."""
import argparse,hashlib,json,math,os,pathlib,time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
ROOT=pathlib.Path(__file__).parent
SEEDS=(17,29,43); K=12; V=8; W=24; SLOTS=8
SPLITS=('val','test','long16','long32','long64','repeat','near','noise')
torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def save(p,x):
 p=pathlib.Path(p);t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n');os.replace(t,p)
def npz(p,**x):
 p=pathlib.Path(p);t=p.with_suffix('.tmp.npz');np.savez_compressed(t,**x);os.replace(t,p)
def generate(seed,n,L,mode):
 rng=np.random.default_rng(seed);rows=[]
 for _ in range(n):
  c=rng.choice(2**K,L,replace=False);v=rng.integers(V,size=L);j=int(rng.integers(L))
  if mode=='repeat':
   j=int(rng.integers(L-1));c[-1]=c[j];v[-1]=(v[j]+int(rng.integers(1,V)))%V;j=L-1
  if mode=='near':
   j=int(rng.integers(L-1));candidates=[c[j]^(1<<i) for i in range(K) if c[j]^(1<<i) not in c];c[-1]=rng.choice(candidates)
  k=(((c[:,None]>>np.arange(K))&1)*2-1).astype(np.float32);q=k[j].copy();clean=q.copy()
  if mode=='noise':q+=rng.normal(0,.65,K).astype(np.float32)
  rows.append((k,v,q,clean,v[j],j))
 return {key:np.stack([r[i] for r in rows]) for i,key in enumerate(('keys','values','query','clean_query','target','position'))}
def data():
 rows=[]
 for i,(name,n,L,mode) in enumerate([('train',640,8,'normal'),('val',160,8,'normal'),('test',320,8,'normal'),('long16',320,16,'normal'),('long32',320,32,'normal'),('long64',320,64,'normal'),('repeat',320,8,'repeat'),('near',320,8,'near'),('noise',320,8,'noise')]):
  p=ROOT/f'data_{name}.npz';npz(p,**generate(7101+i,n,L,mode));rows.append(dict(split=name,n=n,length=L,mode=mode,seed=7101+i,sha256=sha(p)))
 for i,(name,n) in enumerate([('train',512),('val',192),('test',384)]):
  rng=np.random.default_rng(8201+i);x=rng.normal(size=(n,8)).astype(np.float32);a=(x[:,0]+.5*x[:,1]>0).astype(np.int64);b=(x[:,2]-.5*x[:,3]>0).astype(np.int64);p=ROOT/f'continual_{name}.npz';npz(p,x=x,a=a,b=b);rows.append(dict(split='continual_'+name,n=n,seed=8201+i,sha256=sha(p)))
 save(ROOT/'data_card.json',{'generator':'memorylab.py','license':'original synthetic research data','key_bits':K,'value_classes':V,'partitions':rows,'repeat':'last write supersedes earlier conflicting value','continual':'same input distribution, two distinct linear binary tasks, no task id; shared output head'})
def load(split):
 with np.load(ROOT/f'data_{split}.npz',allow_pickle=False) as d:return tuple(torch.from_numpy(d[k]) for k in ('keys','values','query','target'))
class Memory(nn.Module):
 def __init__(self,kind):
  super().__init__();self.kind=kind
  if kind in ('rnn','gru','lstm'):
   self.core={'rnn':nn.RNN,'gru':nn.GRU,'lstm':nn.LSTM}[kind](K+V,W,batch_first=True);self.out=nn.Sequential(nn.Linear(W+K,W),nn.Tanh(),nn.Linear(W,V))
  else:
   self.key=nn.Linear(K,W,bias=False);self.value=nn.Linear(V,W,bias=False);self.out=nn.Linear(W,V);self.temp=nn.Parameter(torch.tensor(1.0))
   if kind in ('bank','ntm'):
    self.write_temp=nn.Parameter(torch.tensor(1.0));self.shift=nn.Parameter(torch.tensor(0.0))
    if kind=='ntm':self.gate=nn.Linear(K+V,W*2)
 def forward(self,k,v,q):
  one=F.one_hot(v,V).float();x=torch.cat((k,one),-1)
  if self.kind in ('rnn','gru','lstm'):
   h=self.core(x)[0][:,-1];return self.out(torch.cat((h,q),-1))
  keys=self.key(k);values=self.value(one);query=self.key(q)
  if self.kind in ('bank','ntm'):
   mk=torch.zeros(len(k),SLOTS,W,device=k.device);mv=torch.zeros_like(mk);slot=torch.arange(SLOTS,device=k.device,dtype=k.dtype)
   for t in range(k.shape[1]):
    loc=(-(slot-(t%SLOTS+self.shift)).square()*self.write_temp.exp().clamp(max=30)).softmax(0)[None,:,None]
    if self.kind=='ntm':
     gk,gv=self.gate(x[:,t]).sigmoid().chunk(2,-1);mk=mk*(1-loc*gk[:,None])+loc*keys[:,t,None];mv=mv*(1-loc*gv[:,None])+loc*values[:,t,None]
    else:mk=mk*(1-loc)+loc*keys[:,t,None];mv=mv*(1-loc)+loc*values[:,t,None]
   keys,values=mk,mv
  score=(keys*query[:,None]).sum(-1)/math.sqrt(W)*self.temp.exp().clamp(max=30);h=(score.softmax(1)[...,None]*values).sum(1);return self.out(h)
def batches(data,seed=None,bs=32):
 idx=np.arange(len(data[0]));
 if seed is not None:np.random.default_rng(seed).shuffle(idx)
 for i in range(0,len(idx),bs):yield tuple(t[idx[i:i+bs]] for t in data)
def metric(m,data):
 m.eval();loss=0.;correct=n=0
 with torch.no_grad():
  for k,v,q,y in batches(data,bs=64):
   z=m(k,v,q);loss+=F.cross_entropy(z,y,reduction='sum').item();correct+=(z.argmax(1)==y).sum().item();n+=len(y)
 return dict(nll=loss/n,accuracy=correct/n,n=n)
def train(kind,seed,stage):
 cfg=dict(kind=kind,seed=seed,stage=stage,epochs=20,lr=.003);d=ROOT/'runs'/f'{stage}_{kind}_{seed}';d.mkdir(parents=True,exist_ok=True);p=d/'result.json';ck=d/'weights.pt';src=sha(__file__);hashes={s:sha(ROOT/f'data_{s}.npz') for s in ('train',)+SPLITS}
 if p.exists():
  r=json.loads(p.read_text());assert r['config']==cfg and r['source_sha256']==src and r['data_hashes']==hashes and r['weights_sha256']==sha(ck);return r
 torch.manual_seed(seed);m=Memory(kind);opt=torch.optim.Adam(m.parameters(),lr=cfg['lr']);tr=load('train');val=load('val');hist=[];best=math.inf;t=time.perf_counter()
 for ep in range(cfg['epochs']):
  m.train();loss=0.
  for k,v,q,y in batches(tr,seed*1000+ep):
   z=m(k,v,q);l=F.cross_entropy(z,y);opt.zero_grad();l.backward();nn.utils.clip_grad_norm_(m.parameters(),2);opt.step();loss+=l.item()*len(y)
  v=metric(m,val);hist.append(dict(epoch=ep+1,train_nll=loss/len(tr[0]),val=v))
  if v['nll']<best:best=v['nll'];be=ep+1;state={k:t.detach().clone() for k,t in m.state_dict().items()}
 m.load_state_dict(state);tmp=ck.with_suffix('.tmp');torch.save(state,tmp);os.replace(tmp,ck);r=dict(config=cfg,source_sha256=src,data_hashes=hashes,weights_sha256=sha(ck),params=sum(x.numel() for x in m.parameters()),history=hist,best_epoch=be,seconds=time.perf_counter()-t,metrics={s:metric(m,load(s)) for s in SPLITS});save(p,r);print(d.name,r['metrics']['test'],flush=True);return r
def baseline():
 out=[]
 for split in SPLITS:
  k,v,q,y=load(split);scores=(k*q[:,None]).sum(-1);L=k.shape[1];j=L-1-scores.flip(1).argmax(1);pred=v[torch.arange(len(v)),j];j2=L-1-scores[:,-SLOTS:].flip(1).argmax(1);p2=v[torch.arange(len(v)),j2];out.append(dict(split=split,full_buffer=float((pred==y).float().mean()),last8=float((p2==y).float().mean()),uniform=1/V))
 save(ROOT/'J1_baseline.json',out)
class Continual(nn.Module):
 def __init__(self):super().__init__();self.net=nn.Sequential(nn.Linear(8,24),nn.Tanh(),nn.Linear(24,2))
 def forward(self,x):return self.net(x)
def cload(s):
 with np.load(ROOT/f'continual_{s}.npz',allow_pickle=False) as d:return tuple(torch.from_numpy(d[k]) for k in ('x','a','b'))
def cmetric(m,d):
 x,a,b=d
 with torch.no_grad():z=m(x);return {k:dict(nll=float(F.cross_entropy(z,y)),accuracy=float((z.argmax(1)==y).float().mean())) for k,y in [('a',a),('b',b)]}
def continual(method,seed):
 cfg=dict(stage='J4',kind=method,seed=seed,epochs=40,phase_epochs=20,replay_size=64,ewc_lambda=20.);d=ROOT/'runs'/f'J4_{method}_{seed}';d.mkdir(parents=True,exist_ok=True);p=d/'result.json';ck=d/'weights.pt';src=sha(__file__);hashes={s:sha(ROOT/f'continual_{s}.npz') for s in ('train','val','test')}
 if p.exists():
  r=json.loads(p.read_text());assert r['config']==cfg and r['source_sha256']==src and r['data_hashes']==hashes and r['weights_sha256']==sha(ck);return r
 torch.manual_seed(seed);rng=np.random.default_rng(seed);m=Continual();opt=torch.optim.Adam(m.parameters(),lr=.004);x,a,b=cload('train');val=cload('val');hist=[];t=time.perf_counter();states={};best=-math.inf;buf=torch.tensor(rng.choice(len(x),cfg['replay_size'],replace=False));fisher=None
 for ep in range(40):
  phase=0 if ep<20 else 1;y=a if phase==0 else b;loss=0.;updates=0
  for xx,yy in batches((x,y),seed*1000+ep):
   l=F.cross_entropy(m(xx),yy)
   if phase and method=='replay':
    i=buf[torch.tensor(rng.choice(len(buf),len(xx),replace=True))];l=(l+F.cross_entropy(m(x[i]),a[i]))/2
   if phase and method=='ewc':l=l+cfg['ewc_lambda']/2*sum((f*(p-anchor[k]).square()).sum() for (k,p),f in zip(m.named_parameters(),fisher))
   opt.zero_grad();l.backward();opt.step();loss+=l.item();updates+=1
  v=cmetric(m,val);hist.append(dict(epoch=ep+1,phase=phase,train_objective=loss/updates,val=v));score=-v['a']['nll'] if phase==0 else -(v['a']['nll']+v['b']['nll'])/2
  if score>best:best=score;be=ep+1;best_state={k:p.detach().clone() for k,p in m.state_dict().items()}
  if ep in (19,39):
   states['a' if phase==0 else 'b']=best_state;states['epoch_a' if phase==0 else 'epoch_b']=be
   if not phase:
    m.load_state_dict(best_state);anchor={k:p.detach().clone() for k,p in m.named_parameters()};fisher=[torch.zeros_like(p) for p in m.parameters()]
    for i in range(128):
     l=F.cross_entropy(m(x[i:i+1]),a[i:i+1]);gr=torch.autograd.grad(l,tuple(m.parameters()));fisher=[f+g.detach().square()/128 for f,g in zip(fisher,gr)]
    opt=torch.optim.Adam(m.parameters(),lr=.004);best=-math.inf
 tmp=ck.with_suffix('.tmp');torch.save(states,tmp);os.replace(tmp,ck);metrics={}
 for phase in ('a','b'):
  m.load_state_dict(states[phase]);metrics[phase]={s:cmetric(m,cload(s)) for s in ('val','test')}
 r=dict(config=cfg,source_sha256=src,data_hashes=hashes,weights_sha256=sha(ck),params=sum(p.numel() for p in m.parameters()),history=hist,best_epochs={s:states['epoch_'+s] for s in ('a','b')},buffer_indices=buf.tolist(),seconds=time.perf_counter()-t,metrics=metrics);save(p,r);print(d.name,metrics['b']['test'],flush=True);return r
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['data','J1','J2','J4']);s=p.parse_args().stage
 if s=='data':data()
 elif s=='J4':save(ROOT/'J4_summary.json',[continual(k,seed) for k in ('naive','replay','ewc') for seed in SEEDS])
 else:
  if s=='J1':baseline()
  save(ROOT/f'{s}_summary.json',[train(k,seed,s) for k in (('rnn','gru','lstm','attention') if s=='J1' else ('bank','ntm')) for seed in SEEDS])
