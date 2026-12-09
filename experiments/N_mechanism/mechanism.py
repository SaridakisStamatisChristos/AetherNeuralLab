import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
import pathlib,hashlib,json,itertools,sys
import numpy as np,torch
from scipy.special import expit
R=pathlib.Path(__file__).resolve().parent; P=R.parent/'M6-M10';torch.set_num_threads(1)
SEEDS=(17,29,43,71,97,113,127,151,173,197); SIZES=(768,2000,10000,50000,100000); WIDTHS=(24,96); STEPS=(8,80,200,400,784); MODES=('stick','max1'); COUNTS=(0,1,2,4,8,16,24,32); CLAMPS=(.01,.05,.08,.15,.30)
sha=lambda p:hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def save(n,x): (R/n).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def raw(g,m):
 tail=np.ones_like(g);a=1-g
 if m=='stick':tail[:,:-1]=np.cumprod(a[:,1:][:,::-1],axis=1)[:,::-1]
 else:tail[:,:-1]=np.minimum.accumulate(a[:,1:][:,::-1],axis=1)[:,::-1]
 return g*tail

def mathcheck():
 rng=np.random.default_rng(280001);err=ge=fd=0.;n=0
 for c,d in itertools.product(COUNTS,CLAMPS+(0.,1.)):
  g=np.array([[.9]+[d]*c]);
  for m in MODES:
   v=raw(g,m)[0,0];ex=.9*((1-d)**c if m=='stick' else (1-d if c else 1));err=max(err,abs(v-ex));assert abs(v-ex)<1e-10;n+=1
 for _ in range(500):
  d=rng.uniform(.01,.99,8);a=.9
  for m in MODES:
   t=torch.tensor(d,requires_grad=True);out=a*((1-t).prod() if m=='stick' else 1-t.max());out.backward();expect=np.array([-a*np.prod(np.delete(1-d,j)) for j in range(len(d))]) if m=='stick' else -a*(d==d.max()).astype(float);ge=max(ge,float(np.max(abs(t.grad.numpy()-expect))));assert np.allclose(t.grad.numpy(),expect,atol=1e-10)
   h=1e-6;j=int(rng.integers(len(d)));v=d.copy();w=d.copy();v[j]+=h;w[j]-=h;f=lambda x:a*(np.prod(1-x) if m=='stick' else 1-x.max());fd=max(fd,abs((f(v)-f(w))/(2*h)-expect[j]));assert abs((f(v)-f(w))/(2*h)-expect[j])<1e-5
 rows={}
 for m in MODES:
  v=raw(np.array([[.9]+[.08]*32]),m)[0];rows[m]={'raw_target':float(v[0]),'normalized_target':float(v[0]/v.sum()),'wrong_mass':float(v[1:].sum()/v.sum())};assert rows[m]['normalized_target']<.5
 t=torch.tensor([.2,.2],requires_grad=True);(1-t.max()).backward();save('N1_math.json',{'formula_checks':n,'max_formula_error':err,'gradient_checks':1000,'max_gradient_error':ge,'finite_difference_max':fd,'coherent_counterexample':rows,'max_tie_torch_subgradient':t.grad.tolist(),'scope':'Raw weight theorem, normalized accuracy not implied; no formal checker.'})
def recover():
 f=json.loads((P/'freeze.json').read_text());s=json.loads((P/'seal.json').read_text());assert sha(P/'seal.json')==f['seal_sha256'];assert sha(P/'factorial.py')==s['source_sha256'];assert sha(P/'original_scaling.py')==s['original_sha256'];assert all(sha(P/'datasets'/f'{k}.npz')==v['sha256'] for k,v in s['datasets'].items());assert len(f['complete_pairs'])==100
 n=0
 for pair in f['complete_pairs']:
  for k,v in pair['records'].items():
   p=P/'trajectories'/k;assert sha(p/'result.json')==v;r=json.loads((p/'result.json').read_text());assert len(r['history'])==5
   for h in r['history']:
    assert sha(p/f"{h['updates']}.pt")==h['weights_sha256'];n+=1
 assert n==1000;save('recovery.json',{'checkpoint_count':n,'dataset_count':len(s['datasets']),'source_sha256':s['original_sha256'],'freeze_sha256':sha(P/'freeze.json')})
def state(n,w,s,m,u):return torch.load(P/'trajectories'/f'{n}_{w}_{s}_{m}'/f'{u}.pt',weights_only=True)
def params(st):
 a={k:v.numpy().astype(np.float64) for k,v in st.items()};W=a['key.weight'];return W.T@W,(a['out.weight']@a['val.weight']).T,a['out.bias'],min(100.,float(np.exp(a['scale']))),float(expit(a['cut']))
def cos(G,k,q):
 qg=q@G;kg=k@G;return np.einsum('bld,bd->bl',k,qg)/np.maximum(1e-24,np.sqrt(np.maximum(0,(k*kg).sum(-1))*np.maximum(0,(q*qg).sum(-1))[:,None]))
def gate(p,k,q):return expit(p[3]*(cos(p[0],k,q)-p[4]))
def pred(p,g,v,m,y):
 w=raw(g,m);mass=np.bincount((v+8*np.arange(len(v))[:,None]).ravel(),weights=w.ravel(),minlength=8*len(v)).reshape(-1,8);ma=mass/np.maximum(w.sum(1,keepdims=True),1e-12);z=ma@p[1]+p[2];return z.argmax(1)==y,w,ma,z

def summary(x):return [float(np.mean(x))]+np.quantile(x,[0,.1,.5,.9,1]).tolist()
def inspect():
 sys.path.insert(0,str(P));import original_scaling as orig
 torch.set_num_threads(1);d=dict(np.load(P/'datasets/repeat96.npz'));k,v,q,y=[d[x] for x in ('k','v','q','y')];N=len(y);matches=np.all(k==q[:,None],2);target=k.shape[1]-1-matches[:,::-1].argmax(1);bad=k[:,-1:];rows=[];gg=[];gt=[];r=np.random.default_rng(280201);geo_q=r.choice([-1.,1.],(256,12));order=np.argsort(r.random((256,12)),axis=1);geo_k=np.repeat(geo_q[:,None,:],13,axis=1)
 for h in range(1,13):geo_k[np.arange(256)[:,None],h,order[:,:h]]*=-1
 for n,w,s,m,u in itertools.product(SIZES,WIDTHS,SEEDS,MODES,STEPS):
  st=state(n,w,s,m,u);p=params(st);g0=gate(p,np.concatenate((q[:,None],bad),axis=1),q);gt.append(g0[:,0]);gg.append(g0[:,1]);geo=cos(p[0],geo_k,geo_q);g=gate(p,k[:256],q[:256]);c,ww,ma,z=pred(p,g,v[:256],m,y[:256]);ii=np.arange(256);t=target[:256];surv=np.maximum(ww[ii,t]/np.maximum(g[ii,t],1e-300),1e-300);su=np.arange(96)[None,:]>t[:,None];mx=np.max(np.where(su,g,0),1);norm=ww/np.maximum(ww.sum(1,keepdims=True),1e-12);eff=1/np.maximum((norm**2).sum(1),1e-300);other=ma.copy();other[ii,y[:256]]=-1;zz=z.copy();zz[ii,y[:256]]=-1e9
  net=orig.Mem(w,m);net.load_state_dict(st);net.zero_grad();out=net(torch.from_numpy(k[:32]),torch.from_numpy(v[:32]),torch.from_numpy(q[:32]));torch.nn.functional.cross_entropy(out,torch.from_numpy(y[:32])).backward();gr={a:float(b.grad.norm()) for a,b in net.named_parameters() if b.grad is not None}
  rows.append(dict(n=n,width=w,seed=s,mode=m,updates=u,scale=p[3],threshold=p[4],target_gate=summary(g0[:,0]),distractor_gate=summary(g0[:,1]),cosine_by_hamming=[summary(geo[:,j]) for j in range(13)],log_survival=summary(np.log(surv)),suffix_max=summary(mx),effective_support=summary(eff),target_class_mass=summary(ma[ii,y[:256]]),competing_mass=summary(other.max(1)),decoder_margin=summary(z[ii,y[:256]]-zz.max(1)),gradient_norms=gr))
  if len(rows)%100==0:print('N2',len(rows),flush=True)
 save('N2_diagnostics.json',rows);np.savez_compressed(R/'N2_episode_gates.npz',target=np.asarray(gt,dtype=np.float32),distractor=np.asarray(gg,dtype=np.float32))
if __name__=='__main__':
 for cmd in sys.argv[1:]:{'math':mathcheck,'recover':recover,'inspect':inspect}[cmd]()
