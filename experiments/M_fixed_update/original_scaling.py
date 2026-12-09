import sys,os,hashlib,json,pathlib,time,math,zipfile,gzip,platform,pickle
import numpy as np,pandas as pd,torch,sklearn
from torch import nn
from torch.nn import functional as F
from sklearn.model_selection import GroupShuffleSplit,train_test_split
from sklearn.linear_model import Ridge,LogisticRegression
from sklearn.ensemble import HistGradientBoostingRegressor
from scipy.special import logsumexp
R=pathlib.Path(__file__).resolve().parent; P=R/'data';P.mkdir(exist_ok=True);O=R/'runs';O.mkdir(exist_ok=True)
SEEDS=(17,29,43);torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def save(p,x):
 p=pathlib.Path(p);t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n');os.replace(t,p)
def put(name,**d):np.savez_compressed(P/(name+'.npz'),**d)
def get(name,train=False):
 if train and not name.endswith(('_train','_val')):raise ValueError('test access forbidden')
 with np.load(P/(name+'.npz'),allow_pickle=False) as z:return dict(z)
def memory(n,L,seed,kind):
 r=np.random.default_rng(seed);q=r.integers(0,4096,n);ids=r.integers(0,4096,(n,L));ids=np.where(ids==q[:,None],ids^1,ids);v=r.integers(0,8,(n,L));row=np.arange(n)
 a=r.integers(0,L//3,n);b=r.integers(L//3,2*L//3,n);ids[row,a]=ids[row,b]=q;v[row,b]=(v[row,a]+r.integers(1,8,n))%8;y=v[row,b].copy();bad=q^(1<<r.integers(0,12,n))
 if kind in ('mixed','train'):
  c=r.integers(2*L//3,L,n);mask=r.random(n)<.5;ids[row[mask],c[mask]]=bad[mask]
 if kind in ('repeat','coherent'):
  d=r.integers(0,12,n);e=(d+r.integers(1,12,n))%12;bad=q^(1<<d)^(1<<e);mask=np.arange(L)[None,:]>b[:,None];ids=np.where(mask,bad[:,None],ids)
  if kind=='coherent':v=np.where(mask,((y+1)%8)[:,None],v)
 k=(((ids[:,:,None]>>np.arange(12))&1)*2-1).astype(np.int8);query=(((q[:,None]>>np.arange(12))&1)*2-1).astype(np.float32)
 if kind=='train':query+=r.normal(0,.1,query.shape).astype(np.float32)
 return dict(k=k,v=v.astype(np.uint8),q=query,y=y)
def prepare():
 assert not (R/'seal.json').exists();parent=R.parent.parent/'AetherNeuralLab_Campaigns_ABCDEFGHIJKL.zip';assert sha(parent)=='1da4fd5316069ceca7f278e407e1708f9b4f08b66dd54f384e2a8f1edc224738'
 src=pathlib.Path('/opt/pyvenv/lib/python3.13/site-packages/plotnine/data/diamonds.csv');(R/'diamonds.csv').write_bytes(src.read_bytes());d=pd.read_csv(src);cols=['carat','depth','table','x','y','z','cut','color','clarity'];groups=pd.util.hash_pandas_object(d[cols],index=False).to_numpy();x=pd.get_dummies(d[cols],columns=['cut','color','clarity'],dtype=float).to_numpy(dtype=np.float32);y=d.price.to_numpy(dtype=np.float32);tr,rest=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=260001).split(x,y,groups));va0,te0=next(GroupShuffleSplit(n_splits=1,test_size=.5,random_state=260002).split(x[rest],y[rest],groups[rest]));tr=np.random.default_rng(260003).permutation(tr);va,te=rest[va0],rest[te0];assert not set(groups[tr])&set(groups[va]) and not set(groups[tr])&set(groups[te]) and not set(groups[va])&set(groups[te])
 for name,i in [('train',tr),('val',va),('test',te)]:put('diamond_'+name,x=x[i],y=y[i],idx=i,group=groups[i])
 with zipfile.ZipFile(R.parent.parent/'L0/mnist-test-canonical.zip') as z:im=z.read('t10k-images-idx3-ubyte.gz');la=z.read('t10k-labels-idx1-ubyte.gz')
 assert hashlib.sha256(im).hexdigest()=='8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6';assert hashlib.sha256(la).hexdigest()=='f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6';x=np.frombuffer(gzip.decompress(im),dtype=np.uint8,offset=16).reshape(10000,784);y=np.frombuffer(gzip.decompress(la),dtype=np.uint8,offset=8).astype(np.int64);tr,rest=train_test_split(np.arange(len(y)),train_size=6000,stratify=y,random_state=260004);va,te=train_test_split(rest,train_size=1000,stratify=y[rest],random_state=260005);tr=np.random.default_rng(260006).permutation(tr)
 for name,i in [('train',tr),('val',va),('test',te)]:put('mnist_'+name,x=x[i],y=y[i],idx=i)
 for i,(name,n,L,kind) in enumerate([('train',100000,12,'train'),('val',5000,12,'train'),('clean12',5000,12,'mixed'),('long128',5000,128,'mixed'),('repeat96',5000,96,'repeat'),('coherent264',5000,264,'coherent')]):put('memory_'+name,**memory(n,L,260100+i,kind))
 save(R/'seal.json',{'parent_sha256':sha(parent),'source_sha256':sha(__file__),'diamonds_source_sha256':sha(src),'datasets':{p.stem:{'sha256':sha(p),'n':len(get(p.stem)['y'])} for p in sorted(P.glob('*.npz'))},'environment':{'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__,'sklearn':sklearn.__version__,'cpu_threads':2,'cuda':torch.cuda.is_available()}});print('SEALED',flush=True)
class Mem(nn.Module):
 def __init__(self,w,mode):
  super().__init__();self.mode=mode;self.key=nn.Linear(12,w,bias=False);self.val=nn.Linear(8,w,bias=False);self.out=nn.Linear(w,8);self.scale=nn.Parameter(torch.tensor(3.));self.cut=nn.Parameter(torch.tensor(1.))
 def forward(self,k,v,q):
  a=F.normalize(self.key(k.float()),dim=-1);b=F.normalize(self.key(q),dim=-1);u=self.val(F.one_hot(v.long(),8).float());z=self.scale.exp().clamp(max=100)*((a*b[:,None]).sum(-1)-self.cut.sigmoid());g=z.sigmoid()
  if self.mode=='stick':
   t=F.logsigmoid(-z);tail=torch.cat((t[:,1:].flip(1).cumsum(1).flip(1),torch.zeros_like(t[:,:1])),1);w=(F.logsigmoid(z)+tail).softmax(-1)
  elif self.mode=='max1':
   tail=torch.cat((g[:,1:].flip(1).cummax(1).values.flip(1),torch.zeros_like(g[:,:1])),1);w=g*(1-tail);w=w/w.sum(-1,keepdim=True).clamp_min(1e-12)
  else:w=z.softmax(-1)
  return self.out((w[:,:,None]*u).sum(1))
def build(f,w,m,dim):
 if f=='memory':return Mem(w,m)
 if f=='diamond':return nn.Sequential(nn.Linear(dim,w),nn.ReLU(),nn.Linear(w,w),nn.ReLU(),nn.Linear(w,1))
 return nn.Sequential(nn.Linear(dim,w),nn.ReLU(),nn.Linear(w,10))
def transform(f,d,mean=None,std=None):
 if f=='memory':return tuple(torch.from_numpy(d[k]) for k in ('k','v','q','y'))
 x=d['x'].astype(np.float32);y=d['y'];x=x/255 if f=='mnist' else (x-mean)/std
 if f=='diamond':y=np.log(y).astype(np.float32)[:,None]
 return torch.from_numpy(x),torch.from_numpy(y)
def prep(f,n):
 d=get(f+'_train',True);d={k:v[:n] for k,v in d.items()};va=get(f+'_val',True);mean=d['x'].mean(0) if f=='diamond' else None;std=np.maximum(d['x'].std(0),1e-6) if f=='diamond' else None
 return transform(f,d,mean,std),transform(f,va,mean,std),mean,std
def loss(f,z,y):return F.mse_loss(z,y) if f=='diamond' else F.cross_entropy(z,y)
def logits(net,t,bs):
 net.eval()
 with torch.no_grad():return torch.cat([net(*[a[i:i+bs] for a in t[:-1]]) for i in range(0,len(t[-1]),bs)])
def train(f,n,w,m,s):
 name=f'{f}_{n}_{w}_{m}_{s}';p=O/name;p.mkdir(exist_ok=True);jp=p/'result.json';wp=p/'weights.pt'
 if jp.exists():
  a=json.loads(jp.read_text());assert sha(wp)==a['weights_sha256'] and sha(__file__)==a['source_sha256'];return
 tr,va,mean,std=prep(f,n);torch.manual_seed(s);net=build(f,w,m,tr[0].shape[-1]);opt=torch.optim.Adam(net.parameters(),lr=.003);bs=512 if f=='memory' else 256;epochs=4 if f=='memory' else 6;best=math.inf;hist=[];t0=time.perf_counter()
 for ep in range(epochs):
  net.train();order=np.random.default_rng(s*1000+ep).permutation(len(tr[-1]));total=0.
  for i in range(0,len(order),bs):
   b=[a[order[i:i+bs]] for a in tr];l=loss(f,net(*b[:-1]),b[-1]);opt.zero_grad();l.backward();nn.utils.clip_grad_norm_(net.parameters(),2);opt.step();total+=l.item()*len(b[-1])
  v=loss(f,logits(net,va,bs),va[-1]).item();hist.append({'epoch':ep+1,'train_loss':total/len(order),'val_loss':v})
  if v<best:best=v;be=ep+1;state={k:v.detach().clone() for k,v in net.state_dict().items()}
 torch.save(state,wp);save(jp,dict(family=f,n=len(tr[-1]),width=w,mode=m,seed=s,params=sum(p.numel() for p in net.parameters()),epochs=epochs,best_epoch=be,history=hist,seconds=time.perf_counter()-t0,weights_sha256=sha(wp),source_sha256=sha(__file__),mean=mean.tolist() if mean is not None else None,std=std.tolist() if std is not None else None));print(name,round(best,5),flush=True)
def baselines():
 for f,ns in [('diamond',(2000,20000,10**9)),('mnist',(1000,6000))]:
  for n in ns:
   tr,va,mean,std=prep(f,n);x,y=tr[0].numpy(),tr[1].numpy().ravel();n=len(y)
   for m,est in ([('ridge',Ridge(alpha=1)),('hgb',HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=31,random_state=17))] if f=='diamond' else [('logistic',LogisticRegression(max_iter=200,C=1))]):
    p=O/f'{f}_{n}_{m}';p.mkdir(exist_ok=True);t=time.perf_counter();est.fit(x,y);(p/'model.pkl').write_bytes(pickle.dumps(est));save(p/'result.json',dict(family=f,n=n,mode=m,seed=0,seconds=time.perf_counter()-t,weights_sha256=sha(p/'model.pkl'),mean=mean.tolist() if mean is not None else None,std=std.tolist() if std is not None else None));print(p.name,flush=True)
def fits():
 # memory first to prioritize the scientific question; fixed order.
 for f,ns,ws in [('memory',(768,100000,10000),(24,96)),('diamond',(2000,10**9,20000),(32,128,512)),('mnist',(1000,6000),(16,128,512))]:
  for n in ns:
   for w in ws:
    for s in SEEDS:
     for m in (('stick','max1') if f=='memory' else ('mlp',)):train(f,n,w,m,s)
 for s in SEEDS:train('memory',100000,24,'content',s)
 baselines()
def freeze():
 seal=json.loads((R/'seal.json').read_text());assert seal['source_sha256']==sha(__file__) and all(sha(P/(k+'.npz'))==v['sha256'] for k,v in seal['datasets'].items());rows={}
 for p in sorted(O.glob('*/result.json')):
  r=json.loads(p.read_text());w=p.parent/('weights.pt' if 'width'in r else 'model.pkl');assert sha(w)==r['weights_sha256'];rows[p.parent.name]=sha(p)
 save(R/'freeze.json',{'seal_sha256':sha(R/'seal.json'),'runs':rows});print('FROZEN',len(rows),flush=True)
def evaluate():
 fr=json.loads((R/'freeze.json').read_text());assert fr['seal_sha256']==sha(R/'seal.json');rows=[];preds={}
 for name,h in fr['runs'].items():
  p=O/name;assert sha(p/'result.json')==h;r=json.loads((p/'result.json').read_text());f=r['family'];mean=r['mean'];std=r['std'];mean=np.array(mean,dtype=np.float32) if mean is not None else None;std=np.array(std,dtype=np.float32) if std is not None else None
  for split in (('clean12','long128','repeat96','coherent264') if f=='memory' else ('test',)):
   d=get(f+'_'+split);t=transform(f,d,mean,std)
   if 'width'in r:
    net=build(f,r['width'],r['mode'],t[0].shape[-1]);assert sha(p/'weights.pt')==r['weights_sha256'];net.load_state_dict(torch.load(p/'weights.pt',weights_only=True));z=logits(net,t,128).numpy()
   else:
    assert sha(p/'model.pkl')==r['weights_sha256'];est=pickle.loads((p/'model.pkl').read_bytes());z=est.predict(t[0].numpy())[:,None] if f=='diamond' else est.predict_log_proba(t[0].numpy())
   y=d['y'];q={k:v for k,v in r.items() if k not in ('history','mean','std')};q.update(name=name,split=split,test_n=len(y))
   if f=='diamond':pred=np.exp(z.ravel());q.update(rmse=float(np.sqrt(np.mean((pred-y)**2))),mae=float(np.mean(abs(pred-y))),log_rmse=float(np.sqrt(np.mean((z.ravel()-np.log(y))**2))))
   else:pred=z.argmax(1);q.update(accuracy=float(np.mean(pred==y)),nll=float(np.mean(logsumexp(z,axis=1)-z[np.arange(len(y)),y])))
   preds[name+'__'+split]=pred;rows.append(q)
 for s in ('clean12','long128','repeat96','coherent264'):
  d=get('memory_'+s);hits=np.all(d['k']==d['q'][:,None,:],axis=2);assert hits.any(1).all();ix=hits.shape[1]-1-hits[:,::-1].argmax(1);p=d['v'][np.arange(len(ix)),ix];assert np.array_equal(p,d['y']);preds['oracle__'+s]=p
 np.savez_compressed(R/'predictions.npz',**preds);save(R/'results.json',rows);print('EVALUATED',len(rows),flush=True)
if __name__=='__main__':{'data':prepare,'train':fits,'freeze':freeze,'eval':evaluate,'baselines':baselines}[sys.argv[1]]()
