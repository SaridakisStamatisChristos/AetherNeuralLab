"""CPU graph learning research, random initialization."""
import argparse,hashlib,json,math,os,pathlib,time
from collections import deque
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
ROOT=pathlib.Path(__file__).parent
SEEDS=(17,29,43)
torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
def sha(b):return hashlib.sha256(b).hexdigest()
def save(p,x):
 p=pathlib.Path(p);t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n');os.replace(t,p)
def labels(a,r):
 d=np.full(len(a),-1,dtype=np.int64);d[r]=0;q=deque([r])
 while q:
  u=q.popleft()
  for v in np.flatnonzero(a[u]):
   if d[v]<0:d[v]=d[u]+1;q.append(v)
 return int(np.all(d>=0)),np.where(d<0,7,np.minimum(d,6))
def sample(n,y,rng,style):
 a=np.zeros((n,n),dtype=np.uint8)
 for group in ([list(range(n))] if y else [list(range(n//2)),list(range(n//2,n))]):
  order=rng.permutation(group)
  for i in range(1,len(order)):
   j=i-1 if style=='path' else int(rng.integers(i));u,v=order[i],order[j];a[u,v]=a[v,u]=1
  for i,u in enumerate(group):
   for v in group[:i]:
    if rng.random()<{'train':.12,'dense':.4,'path':0}[style]:a[u,v]=a[v,u]=1
 perm=rng.permutation(n);return a[perm][:,perm],int(rng.integers(n))
SPLITS=('val','test','large','path','dense','corrupt')
def make_data():
 rng=np.random.default_rng(5917);seen=set();sets={}
 for name,n,k,style in [('train',12,320,'train'),('val',12,80,'train'),('test',12,80,'train'),('large',24,80,'train'),('path',24,80,'path'),('dense',12,80,'dense')]:
  rows=[]
  while len(rows)<k:
   a,r=sample(n,len(rows)%2,rng,style);key=(n,sha(a.tobytes()))
   if key in seen:continue
   seen.add(key);y,d=labels(a,r);rows.append((a,r,y,d))
  sets[name]=rows
 rows=[]
 for a,r,_,_ in sets['test']:
  a=a.copy();i,j=np.triu_indices(len(a),1);take=rng.random(len(i))<.08;a[i[take],j[take]]^=1;a[j[take],i[take]]=a[i[take],j[take]];y,d=labels(a,r);rows.append((a,r,y,d))
 sets['corrupt']=rows
 for name,rows in sets.items():np.savez_compressed(ROOT/f'data_{name}.npz',a=np.stack([r[0] for r in rows]),root=np.array([r[1] for r in rows]),graph=np.array([r[2] for r in rows]),node=np.stack([r[3] for r in rows]))
 save(ROOT/'data_provenance.json',{'seed':5917,'license':'original synthetic research data','split_sizes':{k:len(v) for k,v in sets.items()},'exact_adjacency_disjoint_except_paired_corrupt':True,'isomorphism_disjoint_not_guaranteed':True,'corrupt':'paired test edge flips p=.08; labels recomputed','node_labels':'0..5, 6=reachable >=6, 7=unreachable'})
def load(name):
 with np.load(ROOT/f'data_{name}.npz',allow_pickle=False) as f:return tuple(f[k] for k in ('a','root','graph','node'))
def features(a,r,task):
 deg=a.sum(-1,keepdim=True);root=torch.zeros_like(deg);root[torch.arange(len(a)),r,0]=1
 return torch.cat([torch.ones_like(deg),deg/10,root if task=='node' else torch.zeros_like(root)],-1)
class Net(nn.Module):
 def __init__(self,kind,w,depth,task):
  super().__init__();self.kind=kind;self.depth=depth;self.task=task;self.enc=nn.Linear(3,w);self.layers=nn.ModuleList([nn.Linear(w*(2 if kind in ('sage','mpnn') else 1),w) for _ in range(depth)]);self.att=nn.ModuleList([nn.Linear(w,2,bias=False) for _ in range(depth)]) if kind=='gat' else nn.ModuleList();self.out=nn.Linear(w,2 if task=='graph' else 8)
 def forward(self,a,r,return_hidden=False):
  x=self.enc(features(a,r,self.task)).relu();s=a+torch.eye(a.shape[-1]);deg=s.sum(-1,keepdim=True);states=[x]
  for i,l in enumerate(self.layers):
   if self.kind=='gcn':z=(s/deg.sqrt()/deg.transpose(-1,-2).sqrt())@x
   elif self.kind=='sage':z=torch.cat([x,(a/a.sum(-1,keepdim=True).clamp_min(1))@x],-1)
   elif self.kind=='mpnn':z=torch.cat([x,a@x],-1)
   else:
    q=self.att[i](x);e=F.leaky_relu(q[:,:,0,None]+q[:,None,:,1],.2);z=e.masked_fill(s==0,-torch.inf).softmax(-1)@x
   x=l(z).relu();states.append(x)
  y=self.out(x.mean(1) if self.task=='graph' else x);return (y,states) if return_hidden else y
def batches(data,seed=None,bs=32):
 a,r,g,n=data;ids=np.arange(len(a))
 if seed is not None:np.random.default_rng(seed).shuffle(ids)
 for i in range(0,len(ids),bs):
  j=ids[i:i+bs];yield torch.tensor(a[j],dtype=torch.float32),torch.tensor(r[j]),torch.tensor(g[j]),torch.tensor(n[j])
def metric(m,data):
 m.eval();n=correct=0;loss=0.;group=np.zeros((2,8),dtype=int)
 with torch.no_grad():
  for a,r,g,d in batches(data):
   y=g if m.task=='graph' else d;z=m(a,r);p=z.argmax(-1);loss+=F.cross_entropy(z.reshape(-1,z.shape[-1]),y.flatten(),reduction='sum').item();n+=y.numel();correct+=(p==y).sum().item()
   for j in range(2 if m.task=='graph' else 8):q=y==j;group[0,j]+=q.sum().item();group[1,j]+=((p==y)&q).sum().item()
 return {'accuracy':correct/n,'nll':loss/n,'count':n,'class_counts':group[0].tolist(),'class_correct':group[1].tolist()}
def train(cfg):
 p=ROOT/'runs'/cfg['id'];p.mkdir(parents=True,exist_ok=True);res=p/'result.json';ck=p/'weights.pt';src=sha(pathlib.Path(__file__).read_bytes());hashes={k:sha((ROOT/f'data_{k}.npz').read_bytes()) for k in ('train',)+SPLITS}
 if res.exists():
  row=json.loads(res.read_text());assert row['config']==cfg and row['source_sha256']==src and row['data_hashes']==hashes and row['weights_sha256']==sha(ck.read_bytes());return row
 torch.manual_seed(cfg['seed']);m=Net(cfg['kind'],cfg['width'],cfg['depth'],cfg['task']);opt=torch.optim.AdamW(m.parameters(),lr=.004);data=load('train');val=load('val');best=math.inf;history=[];t=time.perf_counter()
 for epoch in range(cfg['epochs']):
  m.train();loss=0.;count=0
  for a,r,g,d in batches(data,cfg['seed']*1000+epoch):
   y=g if m.task=='graph' else d;z=m(a,r);l=F.cross_entropy(z.reshape(-1,z.shape[-1]),y.flatten());opt.zero_grad();l.backward();nn.utils.clip_grad_norm_(m.parameters(),2);opt.step();loss+=l.item()*y.numel();count+=y.numel()
  v=metric(m,val);history.append({'epoch':epoch+1,'train_nll':loss/count,'val':v})
  if v['nll']<best:best=v['nll'];be=epoch+1;state={k:v.detach().clone() for k,v in m.state_dict().items()}
 m.load_state_dict(state);tmp=ck.with_suffix('.tmp');torch.save(state,tmp);os.replace(tmp,ck);row={'config':cfg,'params':sum(p.numel() for p in m.parameters()),'source_sha256':src,'data_hashes':hashes,'weights_sha256':sha(ck.read_bytes()),'best_epoch':be,'history':history,'seconds':time.perf_counter()-t,'metrics':{k:metric(m,load(k)) for k in SPLITS}};save(res,row);print(cfg['id'],row['params'],round(row['metrics']['test']['accuracy'],3),flush=True);return row
def configs(stage):
 if stage in ('G1','G2'):
  for k,w in [('gcn',24),('sage',17),('mpnn',17),('gat',22)]:
   for s in SEEDS:yield dict(id=f'{stage}_{k}_{s}',kind=k,width=w,depth=3,task='graph' if stage=='G1' else 'node',seed=s,epochs=12)
 elif stage=='G3':
  for depth in (1,6,12):
   for s in SEEDS:yield dict(id=f'G3_gcn_d{depth}_{s}',kind='gcn',width=24,depth=depth,task='node',seed=s,epochs=12)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['data','G1','G2','G3']);s=p.parse_args().stage
 if s=='data':make_data()
 else:save(ROOT/f'{s}_summary.json',[train(c) for c in configs(s)])
