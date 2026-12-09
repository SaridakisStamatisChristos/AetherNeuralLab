import os,sys,json,hashlib,copy,time,math
from pathlib import Path
import numpy as np,torch
from torch import nn
from sklearn.datasets import load_digits
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parent; OUT=ROOT/'runs';OUT.mkdir(exist_ok=True)
SEEDS=(17,29,43)
torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def savej(p,v):
 p=Path(p);t=p.with_suffix('.tmp');t.write_text(json.dumps(v,indent=2,allow_nan=False));os.replace(t,p)
def digits():
 x,y=load_digits(return_X_y=True);x=torch.tensor(x.reshape(-1,8,8)/16,dtype=torch.float32);y=torch.tensor(y);s=json.loads((ROOT/'split.json').read_text());assert len(set(sum(s.values(),[])))==len(x)==sum(map(len,s.values()));return [(x[s[k]],y[s[k]]) for k in ('train','validation','test')]
def synthetic(task,L,split):
 n={'train':768,'validation':192,'test':384}[split];rng=np.random.default_rng(np.random.SeedSequence([818,{'copy':1,'parity':2,'adding':3}[task],L,{'train':1,'validation':2,'test':3}[split]]));x=rng.random((n,L,3),dtype=np.float32);x[:,:,1:]=0
 if task in ('copy','parity'):
  x[:,:4,0]=rng.integers(0,2,(n,4));x[:,:4,1]=1;y=x[:,:4,0].copy() if task=='copy' else (x[:,:4,0].sum(1)%2)[:,None]
 else:
  i=rng.integers(0,L//4,n);j=rng.integers(L//4,L//2,n);x[np.arange(n),i,1]=1;x[np.arange(n),j,1]=1;y=(x[np.arange(n),i,0]+x[np.arange(n),j,0])[:,None]
 return torch.from_numpy(x),torch.from_numpy(y.astype('float32'))
V=9
def corpus(split):
 rng=np.random.default_rng({'train':381,'validation':382,'test':383}[split]);n={'train':768,'validation':192,'test':384}[split];a=np.zeros((n,18),np.int64);a[:,0]=0;a[:,1]=rng.integers(1,3,n);a[:,2:16]=rng.integers(3,7,(n,14));a[:,16]=a[:,1]+6;a[:,17]=0;return torch.from_numpy(a)
class Net(nn.Module):
 def __init__(self,k,inp,h,out,seq=False):
  super().__init__();self.k=k;self.seq=seq
  if k=='mlp':self.core=nn.Sequential(nn.Flatten(),nn.Linear(inp*8,h),nn.Tanh())
  else:self.core={'rnn':nn.RNN,'lstm':nn.LSTM,'gru':nn.GRU}[k](inp,h,batch_first=True)
  self.head=nn.Linear(h,out)
 def forward(self,x,trunc=0):
  if self.k=='mlp':return self.head(self.core(x))
  if trunc:
   h=None;parts=[]
   for chunk in x.split(trunc,dim=1):
    z,h=self.core(chunk,h);parts.append(z);h=tuple(q.detach() for q in h) if isinstance(h,tuple) else h.detach()
   z=torch.cat(parts,dim=1)
  else:z,_=self.core(x)
  return self.head(z if self.seq else z[:,-1])
def loss(pred,y,task):
 if task in ('digits','grammar'):return nn.functional.cross_entropy(pred.reshape(-1,pred.shape[-1]),y.reshape(-1))
 if task=='adding':return nn.functional.mse_loss(pred,y)
 return nn.functional.binary_cross_entropy_with_logits(pred,y)
def score(pred,y,task):
 l=float(loss(pred,y,task));r={'loss':l}
 if task=='adding':r['mse']=l
 elif task in ('digits','grammar'):
  r['accuracy']=float((pred.argmax(-1)==y).float().mean())
  if task=='grammar':r.update(perplexity=math.exp(l),final_mode_accuracy=float((pred[:,-2].argmax(-1)==y[:,-2]).float().mean()))
 else:r.update(bit_accuracy=float(((pred>=0)==y.bool()).float().mean()),exact_accuracy=float(((pred>=0)==y.bool()).all(-1).float().mean()))
 return r
def dataset(task,L):
 if task=='digits':return digits()
 if task=='grammar':return [(nn.functional.one_hot(corpus(s)[:,:-1],V).float(),corpus(s)[:,1:]) for s in ('train','validation','test')]
 return [synthetic(task,L,s) for s in ('train','validation','test')]
def inputs_digest(data):
 h=hashlib.sha256()
 for x,y in data:h.update(x.numpy().tobytes());h.update(y.numpy().tobytes())
 return h.hexdigest()
def config(stage):
 if stage=='D1':return [(stage,'digits',8,k,h,s,24,0,1.) for k,h in [('rnn',40),('lstm',19),('gru',22),('mlp',32)] for s in SEEDS]
 if stage=='D2':return [(stage,t,L,k,h,s,18,0,1.) for t in ('copy','parity','adding') for L in (12,24) for k,h in [('rnn',40),('lstm',19),('gru',23)] for s in SEEDS]
 if stage=='D3':return [(stage,'adding',48,k,h,s,16,tr,clip) for k,h in [('rnn',40),('gru',23)] for tr in (0,12) for clip in (0.,1.) for s in SEEDS]
 if stage=='D4':return [(stage,'grammar',17,k,h,s,20,0,1.) for k,h in [('rnn',40),('lstm',19),('gru',22)] for s in SEEDS]
 raise ValueError(stage)
def run(c):
 stage,task,L,k,h,seed,epochs,trunc,clip=c;key=f'{stage}_{task}_{L}_{k}_{seed}_t{trunc}_c{clip:g}';jp=OUT/f'{key}.json';wp=OUT/f'{key}.pt'
 if jp.exists():
  r=json.loads(jp.read_text());assert r['weight_sha256']==sha(wp) and r['source_sha256']==sha(__file__);return
 data=dataset(task,L);(x,y),(vx,vy),(tx,ty)=data;torch.manual_seed(seed);g=torch.Generator().manual_seed(seed+1000);o={'digits':10,'copy':4,'parity':1,'adding':1,'grammar':V}[task];m=Net(k,x.shape[-1],h,o,task=='grammar');opt=torch.optim.Adam(m.parameters(),lr=.004);hist=[];best=float('inf');start=time.perf_counter();state=None
 for ep in range(1,epochs+1):
  m.train();ls=[];norms=[]
  for idx in torch.randperm(len(x),generator=g).split(64):
   opt.zero_grad();l=loss(m(x[idx],trunc),y[idx],task);l.backward();norm=float(nn.utils.clip_grad_norm_(m.parameters(),clip if clip else float('inf')));assert math.isfinite(norm) and torch.isfinite(l);opt.step();ls.append(float(l.detach())*len(idx));norms.append(norm)
  m.eval()
  with torch.no_grad():v=score(m(vx),vy,task)
  hist.append(dict(epoch=ep,train_loss=sum(ls)/len(x),val=v,grad_norm_quantiles=np.quantile(norms,[0,.25,.5,.75,.95,1]).tolist()))
  if v['loss']<best:best=v['loss'];state=copy.deepcopy(m.state_dict());selected=ep
 m.load_state_dict(state);m.eval();seconds=time.perf_counter()-start;tmp=wp.with_suffix('.tmp');torch.save(state,tmp);os.replace(tmp,wp)
 with torch.no_grad():
  t=time.perf_counter();pred=m(tx);r=score(pred,ty,task);elapsed=time.perf_counter()-t;extra={}
  if task in ('copy','parity','adding'):
   for le in (48,96):
    xx,yy=synthetic(task,le,'test');extra[str(le)]=score(m(xx),yy,task)
  if task=='grammar':
   tok=corpus('test')[:,:2].clone()
   for _ in range(16):tok=torch.cat([tok,m(nn.functional.one_hot(tok,V).float())[:,-1].argmax(-1)[:,None]],1)
   extra['free_run']={'grammar_valid':float((((tok[:,2:16]>=3)&(tok[:,2:16]<=6)).all(1)&(tok[:,16]==tok[:,1]+6)&(tok[:,17]==0)).float().mean()),'mode_consistency':float((tok[:,16]==tok[:,1]+6).float().mean())}
 if stage=='D3':
  a=tx[:32].clone().requires_grad_();loss(m(a,trunc),ty[:32],task).backward();extra['input_gradient_by_step']=a.grad.abs().mean((0,2)).tolist()
 r.update(stage=stage,task=task,length=L,kind=k,hidden=h,seed=seed,epochs=epochs,trunc=trunc,clip=clip,params=sum(p.numel() for p in m.parameters()),selected_epoch=selected,train_seconds=seconds,inference_seconds=elapsed,history=hist,extra=extra,weight_sha256=sha(wp),source_sha256=sha(__file__),data_sha256=inputs_digest(data));savej(jp,r);print(key,r['loss'],flush=True)
def main():
 cs=config(sys.argv[1]);i=int(sys.argv[2]) if len(sys.argv)>2 else 0;n=int(sys.argv[3]) if len(sys.argv)>3 else 1
 with threadpool_limits(limits=1):
  for c in cs[i::n]:run(c)
if __name__=='__main__':main()
