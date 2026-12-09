"""Finite-horizon grid MDP research. No model-based learning targets."""
import argparse, hashlib, json, os, pathlib, time, math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
ROOT=pathlib.Path(__file__).parent
SEEDS=(17,29,43); N=25; A=4; H=20; GAMMA=.97
TRAIN=(1,5,6,9,10,14,15,18,19,23); VAL=(2,8,16); TEST=(0,4,20)
ENVS=('dense','sparse','noisy','shift','costly')
torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def save(p,x):
 p=pathlib.Path(p);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n');os.replace(t,p)
class Env:
 def __init__(self,name):
  if name not in ENVS:raise ValueError(name)
  self.name=name;self.goal=4 if name=='shift' else 24;self.pit=12;self.walls={7,17} if name!='shift' else {7,13};self.slip=.35 if name=='noisy' else .1;self.sparse=name=='sparse';self.cost=0 if self.sparse else (-.08 if name=='costly' else -.02)
  self.valid=np.array([s for s in range(N) if s not in self.walls|{self.goal,self.pit}]);self.train=self.starts(TRAIN);self.val=self.starts(VAL);self.test=self.starts(TEST)
  self.dest=np.zeros((N,A),int);self.r=np.zeros((N,A));self.done=np.zeros((N,A),bool);self.p=np.full((A,A),self.slip/A);self.p+=np.eye(A)*(1-self.slip)
  for s in range(N):
   for b,(dx,dy) in enumerate(((-1,0),(0,1),(1,0),(0,-1))):
    x,y=divmod(s,5);u,v=x+dx,y+dy;t=5*u+v if 0<=u<5 and 0<=v<5 and 5*u+v not in self.walls else s
    if s not in self.valid:t=s;rr=0;d=True
    else:rr=1 if t==self.goal else (0 if self.sparse else -1) if t==self.pit else self.cost;d=t in (self.goal,self.pit)
    self.dest[s,b]=t;self.r[s,b]=rr;self.done[s,b]=d
 def starts(self,x):return np.array([s for s in x if s in self.valid])
 def step(self,s,a,rng):
  b=np.where(rng.random(len(s))<self.slip,rng.integers(A,size=len(s)),a);return self.dest[s,b],self.r[s,b],self.done[s,b]
 def dp(self,policy=None):
  v=np.zeros((H+1,N));success=v.copy();q=np.zeros((H,N,A));pi=np.zeros((H,N,A));goal=(self.dest==self.goal)&self.done;goal[self.goal]=False
  for t in reversed(range(H)):
   q[t]=(self.r+GAMMA*(~self.done)*v[t+1,self.dest])@self.p.T
   z=(goal.astype(float)+(~self.done)*success[t+1,self.dest])@self.p.T
   pi[t]=np.eye(A)[q[t].argmax(-1)] if policy is None else policy[t];v[t]=(pi[t]*q[t]).sum(-1);success[t]=(pi[t]*z).sum(-1)
  return q,pi,v,success
 def score(self,pi,starts):
  _,_,v,s=self.dp(pi);return {'return':float(v[0,starts].mean()),'success':float(s[0,starts].mean())}
def inp(s,t):
 s=torch.as_tensor(s,dtype=torch.long);t=torch.as_tensor(t,dtype=torch.float32).expand(s.shape);return torch.cat([F.one_hot(s,N).float(),(t/H)[...,None]],-1)
class Net(nn.Module):
 def __init__(self,kind):
  super().__init__();self.kind=kind;self.core=nn.Sequential(nn.Linear(N+1,48),nn.Tanh(),nn.Linear(48,48),nn.Tanh());self.head=nn.Linear(48,A);self.value=nn.Linear(48,1) if kind in ('dueling','ac','ppo') else None
 def forward(self,x):
  h=self.core(x);z=self.head(h);v=self.value(h).squeeze(-1) if self.value is not None else None
  if self.kind=='dueling':return z-z.mean(-1,keepdim=True)+v[...,None],None
  return z,v

def policy(m):
 with torch.no_grad():z,_=m(inp(np.tile(np.arange(N),H),np.repeat(np.arange(H),N)));z=z.reshape(H,N,A);return np.eye(A)[z.argmax(-1).numpy()],z.softmax(-1).numpy()
def cfgs(stage):
 kinds={'H1':('q','sarsa','mc'),'H2':('dqn','dueling'),'H3':('reinforce','ac','ppo'),'H4':('scratch','count','transfer')}[stage]
 for k in kinds:
  for s in SEEDS:yield dict(id=f'{stage}_{k}_{s}',kind=k if stage!='H4' else 'dqn',mode=k,seed=s,env='dense' if stage!='H4' else 'sparse',epochs=40)
def train(cfg):
 d=ROOT/'runs'/cfg['id'];d.mkdir(parents=True,exist_ok=True);p=d/'result.json';ck=d/'weights.pt';src=sha(__file__)
 if p.exists():
  row=json.loads(p.read_text());assert row['source_sha256']==src and row['config']==cfg and row['weights_sha256']==sha(ck);return row
 env=Env(cfg['env']);rng=np.random.default_rng(cfg['seed']);torch.manual_seed(cfg['seed']);kind=cfg['kind'];tab=kind in ('q','sarsa','mc');value=kind in ('dqn','dueling');hist=[];best=-math.inf;steps=0;updates=0;visits=np.zeros((N,A),int);transfer_sha=None;t0=time.perf_counter()
 if tab:q=np.zeros((H,N,A));cnt=np.zeros_like(q);m=None
 else:
  m=Net(kind);opt=torch.optim.Adam(m.parameters(),lr=.002 if value else .003)
  if cfg['mode']=='transfer':
   parent=ROOT/'runs'/f'H2_dqn_{cfg["seed"]}'/'weights.pt';transfer_sha=sha(parent);m.load_state_dict(torch.load(parent,weights_only=True)['state'])
  if value:target=Net(kind);target.load_state_dict(m.state_dict());replay=[]
 for ep in range(cfg['epochs']):
  returns=[];success=[];losses=[];eps=max(.05,.8*(1-ep/cfg['epochs']));num=32 if tab or not value else 16
  if tab:
   for _ in range(num):
    s=int(rng.choice(env.train));a=int(rng.integers(A) if rng.random()<eps else q[0,s].argmax());tr=[];ret=0;hit=False
    for t in range(H):
     ns,r,done=env.step(np.array([s]),np.array([a]),rng);ns,r,done=int(ns[0]),float(r[0]),bool(done[0]);steps+=1;ret+=GAMMA**t*r;hit=ns==env.goal;tr.append((t,s,a,r));na=int(rng.integers(A) if rng.random()<eps else q[min(t+1,H-1),ns].argmax())
     if kind!='mc':
      boot=0 if done or t==H-1 else q[t+1,ns,na] if kind=='sarsa' else q[t+1,ns].max();q[t,s,a]+=.25*(r+GAMMA*boot-q[t,s,a]);updates+=1
     s,a=ns,na
     if done:break
    if kind=='mc':
     g=0
     for t,s,a,r in reversed(tr):g=r+GAMMA*g;cnt[t,s,a]+=1;q[t,s,a]+=(g-q[t,s,a])/cnt[t,s,a];updates+=1
    returns.append(ret);success.append(hit)
  else:
   s=rng.choice(env.train,size=num);alive=np.ones(num,bool);ret=np.zeros(num);hit=np.zeros(num,bool);traj=[]
   for t in range(H):
    x=inp(s,t)
    with torch.no_grad():z,v=m(x);prob=z.softmax(-1);a=z.argmax(-1).numpy() if value else torch.multinomial(prob,1).squeeze(-1).numpy();oldlp=prob[torch.arange(num),a].log().numpy()
    if value:a=np.where(rng.random(num)<eps,rng.integers(A,size=num),a)
    ns,r,done=env.step(s,a,rng);ix=np.flatnonzero(alive);terminal=done|(t==H-1);ret[ix]+=GAMMA**t*r[ix];hit[ix]|=ns[ix]==env.goal;steps+=len(ix)
    if value:
     for j in ix:
      visits[s[j],a[j]]+=1;bonus=.15/math.sqrt(visits[s[j],a[j]]) if cfg['mode']=='count' else 0.;replay.append((s[j],t,a[j],r[j]+bonus,ns[j],terminal[j]))
     if len(replay)>12000:replay=replay[-12000:]
    else:traj.append((s.copy(),a.copy(),r.copy(),alive.copy(),terminal.copy(),oldlp.copy(),None if v is None else v.numpy().copy()))
    s=ns;alive&=~done
    if not alive.any():break
   returns=ret.tolist();success=hit.tolist()
   if value:
    for _ in range(24):
     rows=np.array([replay[j] for j in rng.integers(len(replay),size=64)]);ss,tt,aa,rr,ns,done=rows.T;aa=torch.tensor(aa,dtype=torch.long);rr=torch.tensor(rr,dtype=torch.float32);mask=torch.tensor(1-done,dtype=torch.float32)
     with torch.no_grad():nz,_=target(inp(ns.astype(int),tt+1));boot=nz.max(-1).values if kind=='dqn' else nz.gather(1,m(inp(ns.astype(int),tt+1))[0].argmax(-1,keepdim=True)).squeeze(1);y=rr+GAMMA*mask*boot
     z,_=m(inp(ss.astype(int),tt));l=F.smooth_l1_loss(z.gather(1,aa[:,None]).squeeze(1),y);opt.zero_grad();l.backward();nn.utils.clip_grad_norm_(m.parameters(),2);opt.step();updates+=1;losses.append(float(l.detach()))
     if updates%48==0:target.load_state_dict(m.state_dict())
   else:
    g=np.zeros(num);items=[]
    for t in reversed(range(len(traj))):
     ss,aa,rr,mask,terminal,lp,v=traj[t];g=np.where(mask,rr+GAMMA*g*(~terminal),0);ix=np.flatnonzero(mask)
     for j in ix:items.append((ss[j],t,aa[j],g[j],lp[j],0 if v is None else v[j]))
    arr=np.array(items);ss,tt,aa,gg,old,v=arr.T;aa=torch.tensor(aa,dtype=torch.long);gg=torch.tensor(gg,dtype=torch.float32);old=torch.tensor(old,dtype=torch.float32);adv=gg-torch.tensor(v,dtype=torch.float32) if kind!='reinforce' else gg;discount=torch.tensor(GAMMA**tt,dtype=torch.float32)
    for _ in range(4 if kind=='ppo' else 1):
     z,val=m(inp(ss.astype(int),tt));lp=z.log_softmax(-1);chosen=lp.gather(1,aa[:,None]).squeeze(1);entropy=-(lp.exp()*lp).sum(-1);ratio=(chosen-old).exp();actor=-torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv) if kind=='ppo' else -chosen*adv;l=((actor-.01*entropy)*discount).sum()/num+(0 if val is None else .5*F.mse_loss(val,gg));opt.zero_grad();l.backward();nn.utils.clip_grad_norm_(m.parameters(),2);opt.step();updates+=1;losses.append(float(l.detach()))
  pi=np.eye(A)[q.argmax(-1)] if tab else policy(m)[0];v=env.score(pi,env.val);hist.append(dict(epoch=ep+1,steps=steps,updates=updates,episodes=(ep+1)*num,train_return=float(np.mean(returns)),train_success=float(np.mean(success)),loss=float(np.mean(losses)) if losses else None,val=v))
  if v['return']>best:best=v['return'];be=ep+1;state={'q':torch.from_numpy(q.copy())} if tab else {'state':{k:v.detach().clone() for k,v in m.state_dict().items()}}
 if tab:pi=np.eye(A)[state['q'].numpy().argmax(-1)];stoch=None
 else:m.load_state_dict(state['state']);pi,stoch=policy(m);stoch=None if value else stoch
 tmp=ck.with_suffix('.tmp');torch.save(state,tmp);os.replace(tmp,ck);metrics={}
 for name in ENVS:
  e=Env(name);_,op,_,_=e.dp();metrics[name]={'greedy':e.score(pi,e.test),'optimal':e.score(op,e.test),'uniform':e.score(np.full((H,N,A),1/A),e.test),'stochastic':None if stoch is None else e.score(stoch,e.test)}
 row=dict(config=cfg,source_sha256=src,weights_sha256=sha(ck),transfer_sha256=transfer_sha,params=0 if tab else sum(p.numel() for p in m.parameters()),history=hist,best_epoch=be,steps=steps,updates=updates,seconds=time.perf_counter()-t0,metrics=metrics);save(p,row);print(cfg['id'],steps,round(metrics[cfg['env']]['greedy']['success'],3),flush=True);return row
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['H1','H2','H3','H4']);stage=p.parse_args().stage;save(ROOT/f'{stage}_summary.json',[train(c) for c in cfgs(stage)])
