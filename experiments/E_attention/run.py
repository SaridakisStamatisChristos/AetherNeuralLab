import os,sys,json,hashlib,copy,time,math,platform
from pathlib import Path
import numpy as np,torch
from torch import nn
from sklearn.datasets import load_digits
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parent; OUT=ROOT/'runs';OUT.mkdir(exist_ok=True)
SEEDS=(17,29,43); torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def savej(p,v):
 p=Path(p);t=p.with_suffix('.tmp');t.write_text(json.dumps(v,indent=2,allow_nan=False));os.replace(t,p)
def digits():
 x,y=load_digits(return_X_y=True);x=torch.tensor(x.reshape(-1,8,8)/16,dtype=torch.float32);y=torch.tensor(y);s=json.loads((ROOT/'split.json').read_text());assert len(set(sum(s.values(),[])))==len(x)==sum(map(len,s.values()));return [(x[s[k]],y[s[k]]) for k in ('train','validation','test')]
def generated(task,L,split):
 n={'train':512,'validation':128,'test':256}[split];rng=np.random.default_rng(np.random.SeedSequence([913,{'order':1,'grammar':2,'retrieve':3}[task],L,{'train':1,'validation':2,'test':3}[split]]));
 if task=='order':
  # two markers A and B at distinct uniformly sampled positions, independent nuisance bits
  x=np.zeros((n,L,4),np.float32);x[:,:,0]=rng.integers(0,2,(n,L));p=rng.integers(0,L,n);q=(p+rng.integers(1,L,n))%L;x[np.arange(n),p,1]=1;x[np.arange(n),q,2]=1;y=(p<q).astype('int64');return torch.from_numpy(x),torch.from_numpy(y)
 if task=='retrieve':
  # query at last position; one marker signals bit to retrieve; distractors are independent
  x=np.zeros((n,L,4),np.float32);x[:,:,0]=rng.integers(0,2,(n,L));p=rng.integers(0,L-1,n);x[np.arange(n),p,1]=1;x[:,-1,2]=1;y=x[np.arange(n),p,0].astype('int64');return torch.from_numpy(x),torch.from_numpy(y)
 # Predict initial mode after distractors; causal model cannot access label token at same output location, bidirectional can.
 a=np.zeros((n,L+1),np.int64);a[:,0]=0;a[:,1]=rng.integers(1,3,n);a[:,2:L-1]=rng.integers(3,7,(n,L-3));a[:,L-1]=a[:,1]+6;a[:,L]=0
 return nn.functional.one_hot(torch.from_numpy(a[:,:-1]),9).float(),torch.from_numpy(a[:,1:])
def data(task,L):return digits() if task=='digits' else [generated(task,L,s) for s in ('train','validation','test')]
def digest(d):
 h=hashlib.sha256()
 for x,y in d:h.update(x.numpy().tobytes());h.update(y.numpy().tobytes())
 return h.hexdigest()
def mask_for(L,causal,local,device):
 p=torch.arange(L,device=device);delta=p[:,None]-p[None,:];return ((delta>=0) if causal else torch.ones_like(delta,dtype=torch.bool)) & ((delta.abs()<=local) if local else torch.ones_like(delta,dtype=torch.bool))
def attention(q,k,v,allowed=None):
 a=q@k.transpose(-1,-2)/math.sqrt(q.shape[-1]);
 if allowed is not None:
  # Fully masked queries return zero (not NaN nor uniform).
  a=a.masked_fill(~allowed,-torch.inf);valid=allowed.any(-1,keepdim=True);a=torch.where(valid,a,torch.zeros_like(a));w=torch.softmax(a,dim=-1)*valid
 else:w=torch.softmax(a,dim=-1)
 return w@v
class Block(nn.Module):
 def __init__(self,w,heads,mode,pos):
  super().__init__();self.h=heads;self.mode=mode;self.pos=pos;self.qkv=nn.Linear(w,3*w);self.proj=nn.Linear(w,w);self.n1=nn.LayerNorm(w);self.n2=nn.LayerNorm(w);self.ff=nn.Sequential(nn.Linear(w,2*w),nn.GELU(),nn.Linear(2*w,w));self.rel=nn.Parameter(torch.zeros(heads,17)) if pos=='relative' else None
 def forward(self,x,causal=False,pad=None):
  B,L,W=x.shape;q,k,v=self.qkv(x).reshape(B,L,3,self.h,W//self.h).permute(2,0,3,1,4).unbind(0)
  if self.mode=='linear':
   if causal or self.rel is not None:raise ValueError('unsupported linear mode')
   q=nn.functional.elu(q)+1;k=nn.functional.elu(k)+1
   if pad is not None:k=k*pad[:,None,:,None]
   z=(q@(k.transpose(-1,-2)@v))/(q@k.sum(-2,keepdim=True).transpose(-1,-2)).clamp_min(1e-8)
  else:
   # Local attention uses a genuinely bounded sliding window, no dense LxL matrix.
   if self.mode=='local':
    if self.rel is not None:raise ValueError('unsupported relative local')
    radius=2;kw=nn.functional.pad(k,(0,0,radius,radius)).unfold(-2,2*radius+1,1).transpose(-1,-2);vw=nn.functional.pad(v,(0,0,radius,radius)).unfold(-2,2*radius+1,1).transpose(-1,-2)
    offsets=torch.arange(-radius,radius+1,device=x.device);inds=torch.arange(L,device=x.device)[:,None]+offsets;allowed=(inds>=0)&(inds<L)
    if causal:allowed=allowed&(offsets<=0)
    allowed=allowed[None,None,:,:]
    if pad is not None:allowed=allowed&pad[:,None,inds.clamp(0,L-1)]
    z=attention(q.unsqueeze(-2),kw,vw,allowed.unsqueeze(-2)).squeeze(-2)
   else:
    allowed=mask_for(L,causal,0,x.device)[None,None,:,:]
    if pad is not None:allowed=allowed&pad[:,None,None,:]
    if self.rel is None:z=attention(q,k,v,allowed)
    else:
     p=torch.arange(L,device=x.device);bias=self.rel[:,(p[:,None]-p[None,:]).clamp(-8,8)+8];a=q@k.transpose(-1,-2)/math.sqrt(q.shape[-1])+bias;valid=allowed.any(-1,keepdim=True);a=torch.where(valid,a.masked_fill(~allowed,-torch.inf),torch.zeros_like(a));z=(torch.softmax(a,-1)*valid)@v
  z=self.proj(z.transpose(1,2).reshape(B,L,W));x=self.n1(x+z);return self.n2(x+self.ff(x))
class Net(nn.Module):
 def __init__(self,kind,inp,w,out,pos='sin',mode='exact',causal=False,task='digits'):
  super().__init__();self.kind=kind;self.pos=pos;self.causal=causal;self.task=task;self.w=w
  if kind=='mlp':self.core=nn.Sequential(nn.Flatten(),nn.Linear(inp*8,w),nn.Tanh())
  elif kind=='gru':self.core=nn.GRU(inp,w,batch_first=True)
  else:
   self.embed=nn.Linear(inp,w);self.block=Block(w,4 if w%4==0 else 1,mode,pos);self.table=nn.Parameter(torch.zeros(16,w)) if pos=='learned' else None
   if self.table is not None:nn.init.normal_(self.table,std=.02)
  self.head=nn.Linear(w,out)
 def forward(self,x,pad=None):
  if self.kind=='mlp':return self.head(self.core(x))
  if self.kind=='gru':return self.head(self.core(x)[0][:,-1])
  B,L,_=x.shape;z=self.embed(x)
  if self.pos=='sin':
   p=torch.arange(L,device=x.device)[:,None];f=torch.exp(-math.log(10000)*torch.arange(0,self.w,2,device=x.device)/self.w);a=p*f;pe=torch.stack((a.sin(),a.cos()),-1).flatten(1);z=z+pe
  elif self.pos=='learned':z=z+self.table[torch.arange(L,device=x.device).clamp_max(15)]
  z=self.block(z,self.causal,pad)
  if self.task=='grammar':return self.head(z)
  if self.task=='retrieve':return self.head(z[:,-1])
  return self.head(z.mean(1) if pad is None else (z*pad[:,:,None]).sum(1)/pad.sum(1,keepdim=True).clamp_min(1))
def config(stage):
 if stage=='E1':return [(stage,'digits',8,k,w,'sin','exact',False,s,18) for k,w in [('attn',16),('gru',23),('mlp',34)] for s in SEEDS]
 if stage=='E2':return [(stage,'order',16,'attn',16,p,'exact',False,s,14) for p in ('sin','learned','relative','none') for s in SEEDS]
 if stage=='E3':return [(stage,'grammar',16,'attn',16,'sin','exact',c,s,12) for c in (True,False) for s in SEEDS]
 if stage=='E4':return [(stage,'retrieve',24,'attn',16,'sin',m,False,s,14) for m in ('exact','local','linear') for s in SEEDS]
 raise ValueError(stage)
def make(c):
 stage,t,L,k,w,p,m,causal,s,ep=c;return Net(k,{'digits':8,'order':4,'retrieve':4,'grammar':9}[t],w,{'digits':10,'order':2,'retrieve':2,'grammar':9}[t],p,m,causal,t)
def score(p,y,t):
 l=float(nn.functional.cross_entropy(p.reshape(-1,p.shape[-1]),y.flatten()));r={'loss':l,'accuracy':float((p.argmax(-1)==y).float().mean())}
 if t=='grammar':r.update(perplexity=math.exp(l),mode_accuracy=float((p[:,-2].argmax(-1)==y[:,-2]).float().mean()))
 return r
def run(c):
 stage,t,L,k,w,p,m,causal,s,epochs=c;key=f'{stage}_{k}_{p}_{m}_{int(causal)}_{s}';jp=OUT/f'{key}.json';wp=OUT/f'{key}.pt'
 if jp.exists():
  r=json.loads(jp.read_text());assert r['weight_sha256']==sha(wp) and r['source_sha256']==sha(__file__);return
 d=data(t,L);(x,y),(vx,vy),(tx,ty)=d;torch.manual_seed(s);g=torch.Generator().manual_seed(s+1000);net=make(c);opt=torch.optim.Adam(net.parameters(),lr=.004);hist=[];best=float('inf');start=time.perf_counter()
 for ep in range(1,epochs+1):
  net.train();ls=[]
  for idx in torch.randperm(len(x),generator=g).split(64):
   opt.zero_grad();pred=net(x[idx]);loss=nn.functional.cross_entropy(pred.reshape(-1,pred.shape[-1]),y[idx].flatten());loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step();ls.append(float(loss.detach())*len(idx))
  net.eval()
  with torch.no_grad():v=score(net(vx),vy,t)
  hist.append({'epoch':ep,'train_loss':sum(ls)/len(x),'val':v})
  if v['loss']<best:best=v['loss'];state=copy.deepcopy(net.state_dict());selected=ep
 seconds=time.perf_counter()-start;net.load_state_dict(state);net.eval();tmp=wp.with_suffix('.tmp');torch.save(state,tmp);os.replace(tmp,wp)
 with torch.no_grad():
  r=score(net(tx),ty,t);extra={}
  if t in ('order','retrieve'):
   for le in (32,64,96):
    xx,yy=generated(t,le,'test');extra[str(le)]=score(net(xx),yy,t)
  if t=='grammar':
   z=tx.clone();z[:,L//2:]=torch.roll(z[:,L//2:],1,0);extra['future_change_max']=float((net(tx)[:,:L//2]-net(z)[:,:L//2]).abs().max())
  if t=='digits':
   ext=np.array([[int(v,17) for v in q] for q in (ROOT/'external_optdigits_base17.txt').read_text().splitlines()]);xx=torch.tensor(ext[:,:64].reshape(-1,8,8)/16,dtype=torch.float32);yy=torch.tensor(ext[:,64]);extra['external']=score(net(xx),yy,t)
 r.update(config=c,params=sum(p.numel() for p in net.parameters()),selected_epoch=selected,train_seconds=seconds,history=hist,extra=extra,weight_sha256=sha(wp),source_sha256=sha(__file__),data_sha256=digest(d));savej(jp,r);print(key,r['loss'],r['accuracy'],flush=True)
def main():
 cs=config(sys.argv[1]);i=int(sys.argv[2]) if len(sys.argv)>2 else 0;n=int(sys.argv[3]) if len(sys.argv)>3 else 1
 with threadpool_limits(limits=1):
  for c in cs[i::n]:run(c)
if __name__=='__main__':main()
