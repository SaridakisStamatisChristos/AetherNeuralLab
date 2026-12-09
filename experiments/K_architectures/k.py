import pathlib,hashlib,json,math,os,time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
ROOT=pathlib.Path(__file__).parent
SEEDS=(17,29,43,71,97); MODES=('content','recency','stick','stick_raw','gate','max1','max2','delta'); D=12; W=24; V=8
SPLITS={'train':(768,12,'mixed',0.10),'val':(192,12,'mixed',0.10),'test':(384,12,'mixed',0),'long32':(384,32,'mixed',0),'long128':(384,128,'mixed',0),'weak128':(384,128,'weak',0),'noise32':(384,32,'mixed',.65),'near32':(384,32,'near',0),'unique128':(384,128,'unique',0)}
torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def save(p,x):
 p=pathlib.Path(p);t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n');os.replace(t,p)
def gen(seed,n,L,mode,noise):
 r=np.random.default_rng(seed);K=[];Y=[];Q=[];T=[];P=[]
 for _ in range(n):
  ids=r.choice(4096,L,replace=False);v=r.integers(V,size=L);q=int(ids[int(r.integers(L))]);pos=np.flatnonzero(ids==q)[0]
  if mode!='unique':
   j=r.choice(L,size=int(r.integers(2,5)),replace=False);ids[pos]=int(next(i for i in r.permutation(4096) if i not in ids));ids[j]=q;pos=int(max(j));v[pos]=(v[min(j)]+int(r.integers(1,V)))%V
   if mode in ('weak','near'):
    count=min(24 if mode=='weak' else 6,L-len(j));other=np.array([i for i in range(L) if i not in j]);other=r.choice(other,count,replace=False)
    for i in other:ids[i]=q^(1<<int(r.integers(D)))^(1<<int(r.integers(D))) if mode=='weak' else q^(1<<int(r.integers(D)))
    ids[other[ids[other]==q]]=q^3
   elif mode=='mixed' and r.random()<.5:
    other=[i for i in range(L) if i not in j];ids[r.choice(other)]=q^(1<<int(r.integers(D)))
  k=(((ids[:,None]>>np.arange(D))&1)*2-1).astype(np.float32);query=(((q>>np.arange(D))&1)*2-1).astype(np.float32);query+=r.normal(0,noise,D).astype(np.float32);K.append(k);Y.append(v);Q.append(query);T.append(v[pos]);P.append(pos)
 return dict(k=np.stack(K),v=np.stack(Y),q=np.stack(Q),y=np.array(T),pos=np.array(P))
def data():
 card={}
 for i,(name,(n,L,mode,noise)) in enumerate(SPLITS.items()):
  p=ROOT/f'data_{name}.npz';np.savez_compressed(p,**gen(56010+i,n,L,mode,noise));card[name]=dict(seed=56010+i,n=n,length=L,mode=mode,noise=noise,sha256=sha(p))
 save(ROOT/'data_card.json',card)
def load(s):
 with np.load(ROOT/f'data_{s}.npz',allow_pickle=False) as d:return tuple(torch.from_numpy(d[k]) for k in ('k','v','q','y'))
class Net(nn.Module):
 def __init__(self,mode):
  super().__init__();self.mode=mode;self.key=nn.Linear(D,W,bias=False);self.val=nn.Linear(V,W,bias=False);self.out=nn.Linear(W,V);self.scale=nn.Parameter(torch.tensor(3.0));self.cut=nn.Parameter(torch.tensor(1.0))
 def forward(self,k,v,q):
  a=F.normalize(self.key(k),dim=-1);b=F.normalize(self.key(q),dim=-1);u=self.val(F.one_hot(v,V).float());s=(a*b[:,None]).sum(-1);z=self.scale.exp().clamp(max=100)*(s-self.cut.sigmoid());g=z.sigmoid();m=self.mode
  if m=='delta':
   state=torch.zeros(len(k),W,W);step=self.cut.sigmoid()
   for i in range(k.shape[1]):
    p=a[:,i];err=u[:,i]-(state*p[:,None]).sum(-1);state=state+step*err[:,:,None]*p[:,None]
   return self.out((state*b[:,None]).sum(-1)*self.scale.exp().clamp(max=100)/10)
  if m=='content':w=z.softmax(-1)
  elif m=='recency':w=(z-self.cut.exp().clamp(max=10)*torch.arange(k.shape[1]-1,-1,-1,dtype=z.dtype)).softmax(-1)
  elif m=='gate':w=g/g.sum(-1,keepdim=True).clamp_min(1e-12)
  elif m in ('stick','stick_raw'):
   rej=F.logsigmoid(-z);tail=torch.cat((rej[:,1:].flip(1).cumsum(1).flip(1),torch.zeros_like(rej[:,:1])),1);logw=F.logsigmoid(z)+tail;w=logw.softmax(-1) if m=='stick' else logw.exp()
  else:
   tail=torch.cat((g[:,1:].flip(1).cummax(1).values.flip(1),torch.zeros_like(g[:,:1])),1);w=g*(1-tail)**(2 if m=='max2' else 1);w=w/w.sum(-1,keepdim=True).clamp_min(1e-12)
  return self.out((w[:,:,None]*u).sum(1))
def metric(m,d):
 m.eval();n=correct=0;loss=0.
 with torch.no_grad():
  for i in range(0,len(d[0]),64):
   k,v,q,y=[x[i:i+64] for x in d];z=m(k,v,q);loss+=F.cross_entropy(z,y,reduction='sum').item();correct+=(z.argmax(1)==y).sum().item();n+=len(y)
 return dict(nll=loss/n,acc=correct/n,n=n)
def train(mode,seed):
 d=ROOT/'runs'/f'{mode}_{seed}';d.mkdir(parents=True,exist_ok=True);p=d/'result.json';ck=d/'weights.pt';cfg=dict(mode=mode,seed=seed,epochs=18,batch=64,lr=.003);hashes={s:sha(ROOT/f'data_{s}.npz') for s in ('train','val')};src=sha(__file__)
 if p.exists():
  row=json.loads(p.read_text());assert row['source']==src and row['data']==hashes and row['weights']==sha(ck) and row['config']==cfg;return row
 torch.manual_seed(seed);m=Net(mode);opt=torch.optim.Adam(m.parameters(),lr=cfg['lr']);tr=load('train');val=load('val');hist=[];best=math.inf;t=time.perf_counter()
 for ep in range(cfg['epochs']):
  m.train();idx=np.random.default_rng(seed*1000+ep).permutation(len(tr[0]));loss=0.
  for i in range(0,len(idx),64):
   k,v,q,y=[x[idx[i:i+64]] for x in tr];l=F.cross_entropy(m(k,v,q),y);opt.zero_grad();l.backward();nn.utils.clip_grad_norm_(m.parameters(),2);opt.step();loss+=l.item()*len(y)
  v=metric(m,val);hist.append(dict(epoch=ep+1,train_nll=loss/len(idx),val=v))
  if v['nll']<best:best=v['nll'];be=ep+1;state={k:v.detach().clone() for k,v in m.state_dict().items()}
 tmp=ck.with_suffix('.tmp');torch.save(state,tmp);os.replace(tmp,ck);row=dict(config=cfg,source=src,data=hashes,weights=sha(ck),params=sum(p.numel() for p in m.parameters()),history=hist,best_epoch=be,seconds=time.perf_counter()-t);save(p,row);print(mode,seed,be,round(best,4),flush=True);return row
if __name__=='__main__':
 import sys
 if sys.argv[1]=='data':data()
 else:
  for mode in ([sys.argv[1]] if sys.argv[1] in MODES else MODES):
   for seed in SEEDS:train(mode,seed)
