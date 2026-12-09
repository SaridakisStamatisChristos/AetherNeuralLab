"""Bounded neuroevolution experiments; CPU NumPy, explicit budget and lineage."""
import argparse, hashlib, json, math, os, pathlib, time
import numpy as np
ROOT=pathlib.Path(__file__).parent
SEEDS=(17,29,43)
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def save(p,x):
 p=pathlib.Path(p);t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n');os.replace(t,p)
def npz(p,**x):
 p=pathlib.Path(p);t=p.with_suffix('.tmp.npz');np.savez_compressed(t,**x);os.replace(t,p)
def data():
 rng=np.random.default_rng(591701);out={};held={}
 for name,n in [('train',256),('val',128),('val_corrupt',128),('test',256),('test_corrupt',256),('shift',256)]:
  x=rng.normal(size=(n,6));y=((x[:,0]*x[:,1]+.5*x[:,2]**2-.5*x[:,3]**2)>0).astype(int);sign=2*y-1;flip=rng.random(n)<(.85 if name=='shift' else .18);x[:,5]=sign*np.where(flip,-1,1)+rng.normal(0,.35,n)
  if 'corrupt' in name:x[:,:5]+=rng.normal(0,.5,(n,5))
  dst=out if name in ('train','val','val_corrupt') else held;dst[name+'_x']=x;dst[name+'_y']=y
 npz(ROOT/'data.npz',**out);npz(ROOT/'heldout.npz',**held);save(ROOT/'data_card.json',{'seed':591701,'source':'original synthetic generation','label':'x0*x1 + .5*x2^2 - .5*x3^2 > 0 before corruption','feature5':'label-correlated training/validation/test, reversed shift; noise .35','corruption':'independent examples, Gaussian .5 applied to features 0..4 after labels','splits':{k:len(v) for k,v in (out|held).items() if k.endswith('_y')},'license':'original synthetic research data','sha256':sha(ROOT/'data.npz'),'heldout_sha256':sha(ROOT/'heldout.npz')})
def load(split):
 if split not in ('train','val','val_corrupt'):raise ValueError('held-out access prohibited in training')
 with np.load(ROOT/'data.npz',allow_pickle=False) as d:return d[split+'_x'],d[split+'_y']
def objective(task,x):
 if task=='sphere':return float(x@x)
 if task=='rosenbrock':return float(np.sum(100*(x[1:]-x[:-1]**2)**2+(1-x[:-1])**2))
 if task=='rastrigin':return float(10*len(x)+np.sum(x*x-10*np.cos(2*np.pi*x)))
 if task=='trap':return float(sum(0 if k==4 else k+1 for k in x.reshape(-1,4).sum(1)))
 raise ValueError(task)
def i1():
 rows=[]
 for task in ('sphere','rosenbrock','rastrigin','trap'):
  for method in ('random','ga'):
   for seed in SEEDS:
    rng=np.random.default_rng(seed);history=[];xs=[];pop=[];best=math.inf;start=time.perf_counter()
    def initial():return rng.integers(0,2,12) if task=='trap' else rng.uniform(-5,5,12)
    for i in range(256):
     parents=[]
     if method=='random' or i<16:x=initial()
     else:
      def tournament():return min(rng.choice(pop,3,replace=False),key=lambda j:history[j]['value'])
      a,b=tournament(),tournament();parents=[int(a),int(b)];x=np.where(rng.random(12)<.5,xs[a],xs[b]);mask=rng.random(12)<.2
      if task=='trap':x=np.where(mask,1-x,x)
      else:x=np.clip(x+mask*rng.normal(0,.5,12),-5,5)
     v=objective(task,x);xs.append(x.copy());best=min(best,v);history.append({'id':i,'parents':parents,'value':v,'best':best})
     pop=sorted(pop+[i],key=lambda j:(history[j]['value'],j))[:16]
    rows.append({'task':task,'method':method,'seed':seed,'best':best,'seconds':time.perf_counter()-start,'history':history,'candidates':np.asarray(xs).tolist()})
 save(ROOT/'I1.json',rows)
# Architectures use variable width/depth, activation, and optional raw-input concatenation at each later hidden layer.
def shapes(a):
 w=a['width'];d=a['depth'];return [(6,w)]+[(w+(6 if a['skip'] else 0),w)]*(d-1)+[(w,2)]
def mac(a):return sum(i*j for i,j in shapes(a))
def gradmac(a):return 3*mac(a)-shapes(a)[0][0]*shapes(a)[0][1]
def init(a,rng,bias=False):return [(rng.normal(0,math.sqrt(2/(i+j)),(i,j)),rng.normal(0,.1,j) if bias else np.zeros(j)) for i,j in shapes(a)]
def flatten(w):return np.concatenate([v.ravel() for pair in w for v in pair])
def unflatten(a,v):
 out=[];k=0
 for i,j in shapes(a):out.append((v[k:k+i*j].reshape(i,j),v[k+i*j:k+i*j+j]));k+=i*j+j
 assert k==len(v);return out
def activation(z,k):return np.tanh(z) if k=='tanh' else np.maximum(z,0) if k=='relu' else z/(1+np.abs(z))
def derivative(z,h,k):return 1-h*h if k=='tanh' else (z>0).astype(float) if k=='relu' else 1/(1+np.abs(z))**2
def forward(a,w,x):
 h=x;cache=[]
 for i,(W,b) in enumerate(w):
  u=np.concatenate([h,x],1) if a['skip'] and 0<i<len(w)-1 else h;z=u@W+b;h=activation(z,a['act']) if i<len(w)-1 else z;cache.append((u,z,h))
 return h,cache
def evaluate(a,w,x,y,gradient=False):
 z,c=forward(a,w,x);z0=z-z.max(1,keepdims=True);p=np.exp(z0);p/=p.sum(1,keepdims=True);loss=float(np.mean(np.log(np.exp(z0).sum(1))-z0[np.arange(len(y)),y]));acc=float((z.argmax(1)==y).mean())
 if not gradient:return loss,acc
 dz=p;dz[np.arange(len(y)),y]-=1;dz/=len(y);g=[]
 for i in reversed(range(len(w))):
  u,z,h=c[i];W,b=w[i];g.append((u.T@dz,dz.sum(0)))
  if i:
   dh=(dz@W.T)[:,:c[i-1][2].shape[1]];_,z,h=c[i-1];dz=dh*derivative(z,h,a['act'])
 return loss,acc,g[::-1]
def update(a,w,x,y,lr=.15):
 loss,acc,g=evaluate(a,w,x,y,True);return [(W-lr*dW,b-lr*db) for (W,b),(dW,db) in zip(w,g)],loss
FIXED={'width':16,'depth':1,'act':'tanh','skip':False}
def record_path(stage,method,seed):return ROOT/'runs'/f'{stage}_{method}_{seed}'
def cached(d,config):
 p=d/'result.json'
 if p.exists():
  r=json.loads(p.read_text());assert r['config']==config and r['source_sha256']==sha(__file__) and r['data_sha256']==sha(ROOT/'data.npz') and r['weights_sha256']==sha(d/'weights.npz');return r
 return None
def finish(d,config,records,weights,selected,t):
 d.mkdir(parents=True,exist_ok=True);npz(d/'weights.npz',**weights);r={'config':config,'source_sha256':sha(__file__),'data_sha256':sha(ROOT/'data.npz'),'weights_sha256':sha(d/'weights.npz'),'records':records,'selected':selected,'seconds':time.perf_counter()-t};save(d/'result.json',r);return r
def i2():
 x,y=load('train');vx,vy=load('val');rows=[];a=FIXED;assert 27*mac(a)==12*gradmac(a)
 for method in ('random_weights','ga_weights','gradient'):
  for seed in SEEDS:
   cfg={'stage':'I2','method':method,'seed':seed,'arch':a,'budget_per_sample':243*mac(a),'validation_checks':9};d=record_path('I2',method,seed);r=cached(d,cfg)
   if r is not None:rows.append(r);continue
   rng=np.random.default_rng(seed);history=[];weights={};pop=[];check=[];start=time.perf_counter();w=init(a,rng,True)
   # Initial draw is shared across methods; all independent draws use the same distribution.
   weights['initial']=flatten(w).copy()
   for i in range(108 if method=='gradient' else 243):
    parents=[]
    if method=='gradient':w,loss=update(a,w,x,y);v=flatten(w);cost=(i+1)*gradmac(a);kind='post_update';interval=12
    else:
     if i==0:v=weights['initial'].copy()
     elif method=='random_weights' or i<12:v=flatten(init(a,rng,True))
     else:
      def pick():return min(rng.choice(pop,3,replace=False),key=lambda j:history[j]['train_loss'])
      p,q=pick(),pick();parents=[int(p),int(q)];v=np.where(rng.random(len(weights[str(p)]))<.5,weights[str(p)],weights[str(q)]);v=v+rng.normal(0,.12,len(v))*(rng.random(len(v))<.2)
     w=unflatten(a,v);loss,_=evaluate(a,w,x,y);cost=(i+1)*mac(a);kind='evaluated';interval=27
    weights[str(i)]=v.copy();row={'id':i,'parents':parents if method!='gradient' else ([i-1] if i else []),'train_loss':loss,'loss_weight_relation':'before_update' if method=='gradient' else 'same','mac_per_sample':cost,'kind':kind};history.append(row)
    if method!='gradient':pop=sorted(pop+[i],key=lambda j:(history[j]['train_loss'],j))[:12]
    if (i+1)%interval==0:
     j=i if method=='gradient' else pop[0];vl,va=evaluate(a,unflatten(a,weights[str(j)]),vx,vy);check.append({'candidate':j,'budget':cost,'val_loss':vl,'val_accuracy':va})
   best=min(check,key=lambda r:(r['val_loss'],r['candidate']));r=finish(d,cfg,history,weights,{'winner':best['candidate'],'validation':check},start);rows.append(r)
 save(ROOT/'I2.json',[{'config':r['config'],'selected':r['selected'],'seconds':r['seconds']} for r in rows])
WIDTH=(4,8,16,24);DEPTH=(1,2,3);ACT=('tanh','relu','softsign')
def random_arch(rng):return {'width':int(rng.choice(WIDTH)),'depth':int(rng.choice(DEPTH)),'act':str(rng.choice(ACT)),'skip':bool(rng.integers(2))}
def mutate(a,b,rng):
 out={k:(a[k] if rng.random()<.5 else b[k]) for k in a};key=str(rng.choice(list(out)));out[key]=random_arch(rng)[key];return out
def dominates(a,b):return all(x<=y for x,y in zip(a,b)) and any(x<y for x,y in zip(a,b))
def pareto(rows):return [r['id'] for r in rows if not any(dominates(q['objectives'],r['objectives']) for q in rows)]
def search(stage):
 x,y=load('train');vx,vy=load('val');cx,cy=load('val_corrupt');rows=[];budget=40000;count=16
 for method in ('random','evolution'):
  for seed in SEEDS if stage=='I3' else (117,129,143):
   cfg={'stage':stage,'method':method,'seed':seed,'candidate_count':count,'max_training_mac_per_sample_per_candidate':budget};d=record_path(stage,method,seed);r=cached(d,cfg)
   if r is not None:rows.append(r);continue
   rng=np.random.default_rng(seed);records=[];weights={};start=time.perf_counter()
   for i in range(count):
    parents=[]
    if method=='random' or i<4:a=random_arch(rng)
    else:
     pool=pareto(records) if stage=='I4' else sorted(range(i),key=lambda j:(records[j]['val_loss'],j))[:min(4,i)];p,q=rng.choice(pool,2,replace=True);parents=[int(p),int(q)];a=mutate(records[p]['arch'],records[q]['arch'],rng)
    init_seed=int(rng.integers(2**32));w=init(a,np.random.default_rng(init_seed));epochs=budget//gradmac(a);history=[];t=time.perf_counter()
    for ep in range(epochs):w,l=update(a,w,x,y);history.append(l)
    elapsed=time.perf_counter()-t;vl,va=evaluate(a,w,vx,vy);cl,ca=evaluate(a,w,cx,cy);v=flatten(w);weights[str(i)]=v;records.append({'id':i,'parents':parents,'arch':a,'init_seed':init_seed,'epochs':epochs,'train_loss_history':history,'val_loss':vl,'val_accuracy':va,'corrupt_val_loss':cl,'corrupt_val_accuracy':ca,'params':len(v),'inference_mac':mac(a),'train_mac_per_sample':epochs*gradmac(a),'seconds':elapsed,'objectives':[vl,cl,len(v),mac(a)]})
   front=pareto(records);winner=min(records,key=lambda q:(q['val_loss'],q['id']))['id'];eligible=[r for r in records if r['params']<=100];compact=min(eligible,key=lambda q:(max(q['val_loss'],q['corrupt_val_loss']),q['id']))['id'] if eligible else None;r=finish(d,cfg,records,weights,{'winner':winner,'pareto':front,'compact_robust':compact},start);rows.append(r)
 save(ROOT/f'{stage}.json',[{'config':r['config'],'selected':r['selected'],'seconds':r['seconds'],'epochs':sum(q['epochs'] for q in r['records']),'train_mac_per_sample':sum(q['train_mac_per_sample'] for q in r['records'])} for r in rows])
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['data','I1','I2','I3','I4']);s=p.parse_args().stage
 if s=='data':data()
 elif s=='I1':i1()
 elif s=='I2':i2()
 else:search(s)
