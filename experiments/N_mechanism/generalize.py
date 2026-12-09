"""N5 prospective long multi-key generalization using frozen N4 models."""
from mechanism import *
from scipy.special import logsumexp
from intervene import boot
import multiprocessing as mp,time
D=R/'N5_data';O=R/'N5_results';D.mkdir(exist_ok=True);O.mkdir(exist_ok=True)
TABLE=(((np.arange(4096)[:,None]>>np.arange(12))&1)*2-1).astype(np.float64)
LENS=(512,1024);ARMS=('stick','max1','sieve');U=(200,784);VIEWS=('far','near2_random','near2_coherent','near2_noisy','mixed_random','mixed_coherent','mixed_noisy')
def data():
 assert not (R/'N5_seal.json').exists();spec=[]
 for L,seed in zip(LENS,(280501,280502)):
  r=np.random.default_rng(seed);B=1000;q=r.integers(4096,size=B,dtype=np.uint16);ii=np.arange(B);pos=r.integers(L//3,L//3+L//12,B);old=r.integers(3,L//8,B);order=np.argsort(r.random((B,L,12)),axis=2);masks=np.left_shift(1,order);m2=masks[:,:,:2].sum(2);m6=masks[:,:,:6].sum(2);hm=r.integers(1,4,size=(B,L));mm=(masks[:,:,:3]*(np.arange(3)[None,None,:]<hm[:,:,None])).sum(2);far=(q[:,None]^m6).astype(np.uint16);near=(q[:,None]^m2).astype(np.uint16);mix=(q[:,None]^mm).astype(np.uint16);suffix=np.arange(L)[None,:]>pos[:,None];near=np.where(suffix,near,far);mix=np.where(suffix,mix,far);v=r.integers(8,size=(B,L),dtype=np.uint8);v[ii,pos]=(v[ii,old]+r.integers(1,8,B))%8;y=v[ii,pos].copy();keys=[far,near,mix]
  for k in keys:k[ii,old]=q;k[ii,pos]=q
  for j,mask in enumerate((127,255,511)):
   other=q^mask
   for k in keys:k[:,j]=other;k[:,L-4+j]=other
   v[:,L-4+j]=(v[:,j]+r.integers(1,8,B))%8
  wrong=(y+r.integers(1,8,B))%8;vc=np.where(suffix,wrong[:,None],v).astype(np.uint8);vc[:,L-4:L-1]=v[:,L-4:L-1];qn=TABLE[q]+r.normal(0,.35,(B,12));assert np.all(v[ii,pos]==y);assert np.all(v[ii,old]!=y)
  for k in keys:
   assert np.all((k==q[:,None]).sum(1)==2);assert np.all(L-1-(k==q[:,None])[:,::-1].argmax(1)==pos)
   for j,mask in enumerate((127,255,511)):assert np.all((k==(q^mask)[:,None]).sum(1)==2) and np.all(v[:,j]!=v[:,L-4+j])
  assert len({a.tobytes()+b.tobytes()+c.tobytes() for a,b,c in zip(far,v,q)})==B
  f=D/f'{L}.npz';np.savez_compressed(f,far=far,near2=near,mixed=mix,v=v,vc=vc,q=q,qn=qn,y=y,pos=pos,old=old);spec.append(dict(length=L,seed=seed,n=B,sha256=sha(f)))
 save('N5_seal.json',{'source_sha256':sha(__file__),'datasets':spec,'freeze_sha256':sha(R/'N4_freeze.json')})
def support_numpy(z):
 x=z/2;x=x-x.max(1,keepdims=True);xs=np.sort(x,axis=1)[:,::-1];k=np.arange(1,x.shape[1]+1);mean=np.cumsum(xs,axis=1)/k;var=np.maximum(0,np.cumsum(xs*xs,axis=1)/k-mean*mean);tau=mean-np.sqrt(np.maximum(0,1/k-var));sz=np.maximum(1,(tau<=xs).sum(1));return x>tau[np.arange(len(x)),sz-1,None]
def weights(z,m):
 g=expit(z)
 if m=='hard':
  i=np.where(z>=0,np.arange(z.shape[1])[None],-1).max(1);i=np.where(i>=0,i,z.shape[1]-1-z[:,::-1].argmax(1));w=np.zeros_like(z);w[np.arange(len(z)),i]=1;return w
 if m=='max1':
  w=raw(g,m);return w/np.maximum(w.sum(1,keepdims=True),1e-12)
 if m=='recency':return np.exp(z+.1*np.arange(z.shape[1])-logsumexp(z+.1*np.arange(z.shape[1]),axis=1,keepdims=True))
 lg=-np.logaddexp(0,-z);lc=-np.logaddexp(0,z)
 if m in ('sieve','threshold'):
  if m=='sieve':mask=support_numpy(z)
  else:
   mask=g>=.1;mask|=(~mask.any(1,keepdims=True))&(z==z.max(1,keepdims=True))
  lg=np.where(mask,lg,-np.inf);lc=np.where(mask,lc,0)
 tail=np.zeros_like(z);tail[:,:-1]=np.cumsum(lc[:,1:][:,::-1],1)[:,::-1];lw=lg+tail
 return np.exp(lw if m in ('sieve','rawstick') else lw-logsumexp(lw,axis=1,keepdims=True))
def scores(p,q):
 G=p[0];kg=TABLE@G;qn=q@G;num=qn@TABLE.T;den=np.sqrt(np.maximum((q*qn).sum(1),1e-24)[:,None]*np.maximum((TABLE*kg).sum(1),1e-24)[None]);return p[3]*(num/den-p[4])
def classify(p,w,v,y):
 ma=np.bincount((v+8*np.arange(len(v))[:,None]).ravel(),weights=w.ravel(),minlength=8*len(v)).reshape(-1,8);z=ma@p[1]+p[2];pred=z.argmax(1);return pred,float(np.mean(logsumexp(z,axis=1)-z[np.arange(len(y)),y]))
def work(args):
 width,s,origin,u=args;tag=f'{width}_{s}_{origin}_{u}';jp=O/f'{tag}.json';ap=O/f'{tag}.npz'
 if jp.exists() and ap.exists():return tag
 p=params(torch.load(R/'N4_runs'/f'{width}_{s}_{origin}'/f'{u}.pt',weights_only=True));rows=[];arrays={};start=time.perf_counter()
 for L in LENS:
  d=dict(np.load(D/f'{L}.npz'));y=d['y'];q=TABLE[d['q']];zc=scores(p,q);zn=scores(p,d['qn']);ii=np.arange(len(y))[:,None]
  for name,kid,noisy,v in [('far','far',False,'v'),('near2_random','near2',False,'v'),('near2_coherent','near2',False,'vc'),('near2_noisy','near2',True,'v'),('mixed_random','mixed',False,'v'),('mixed_coherent','mixed',False,'vc'),('mixed_noisy','mixed',True,'v')]:
   z=(zn if noisy else zc)[ii,d[kid]]
   for mode in [origin]+(['hard'] if origin in MODES else []):
    t=time.perf_counter();ww=weights(z,mode);pr,nll=classify(p,ww,d[v],y);elapsed=time.perf_counter()-t;arrays[f'{L}_{name}_{mode}']=pr.astype(np.uint8);rows.append(dict(width=width,seed=s,origin=origin,mode=mode,updates=u,length=L,view=name,accuracy=float((pr==y).mean()),nll=nll,allocation_decode_seconds=elapsed,mean_target_weight=float(ww[np.arange(len(y)),d['pos']].mean())))
 jp.write_text(json.dumps(rows,allow_nan=False));np.savez_compressed(ap,**arrays);return tag

def oracle():
 rows=[];arr={}
 for L in LENS:
  d=dict(np.load(D/f'{L}.npz'));y=d['y'];ii=np.arange(len(y))[:,None];q=TABLE[d['q']];zc=q@TABLE.T;zn=d['qn']@TABLE.T
  for name,kid,noisy,v in [('far','far',False,'v'),('near2_random','near2',False,'v'),('near2_coherent','near2',False,'vc'),('near2_noisy','near2',True,'v'),('mixed_random','mixed',False,'v'),('mixed_coherent','mixed',False,'vc'),('mixed_noisy','mixed',True,'v')]:
   z=(zn if noisy else zc)[ii,d[kid]];ix=L-1-z[:,::-1].argmax(1);pr=d[v][np.arange(len(y)),ix];tie=z==z.max(1,keepdims=True);chosen=d[kid][np.arange(len(y)),ix];amb=np.any(tie&(d[kid]!=chosen[:,None]),1);assert noisy or np.array_equal(pr,y);arr[f'{L}_{name}']=pr;rows.append(dict(length=L,view=name,accuracy=float((pr==y).mean()),ambiguous_distinct_key_ties=int(amb.sum())))
 save('N5_oracle.json',rows);np.savez_compressed(R/'N5_oracle.npz',**arr)
def analyse():
 rows=[];pred={}
 for f in O.glob('*.json'):
  rows+=json.loads(f.read_text());pred[f.stem]=dict(np.load(f.with_suffix('.npz')))
 assert len(pred)==120
 y=np.load(D/'512.npz')['y'];get=lambda s,m,v: (pred[f'24_{s}_{m}_200'][f'512_{v}_{m}']==y).astype(float)
 x=np.stack([get(s,'sieve','near2_random')-get(s,'max1','near2_random') for s in SEEDS]);c=np.stack([get(s,'max1','near2_random')-get(s,'max1','near2_coherent') for s in SEEDS]);res={'primary_sieve_minus_SMV':boot(x),'secondary_SMV_random_minus_coherent':boot(c),'rows':len(rows),'origins':len(pred)};save('N5_statistics.json',res);save('N5_metrics.json',rows);print(res,flush=True)
def invariant():
 r=np.random.default_rng(280503);z=r.normal(0,3,(500,12));ext=z.min(1,keepdims=True)-20-r.random((500,64));a=weights(z,'sieve');b=weights(np.concatenate((z,ext),1),'sieve');assert not support_numpy(np.concatenate((z,ext),1))[:,12:].any();assert np.array_equal(support_numpy(z),support_numpy(np.concatenate((z,ext),1))[:,:12]);err=float(np.max(abs(a-b[:,:12])));assert err<1e-10 and np.max(b[:,12:])==0;save('N5_invariant.json',{'fixtures':500,'max_original_weight_change':err,'excluded_appended_weight_max':float(np.max(b[:,12:]))})
if __name__=='__main__':
 if sys.argv[1]=='score':
  s=json.loads((R/'N5_seal.json').read_text());assert s['source_sha256']==sha(__file__) and s['freeze_sha256']==sha(R/'N4_freeze.json') and all(sha(D/f"{a['length']}.npz")==a['sha256'] for a in s['datasets']);jobs=list(itertools.product(WIDTHS,SEEDS,ARMS,U));a=int(sys.argv[2]) if len(sys.argv)>2 else 0;b=int(sys.argv[3]) if len(sys.argv)>3 else len(jobs)
  with mp.get_context('fork').Pool(4) as pool:
   for i,x in enumerate(pool.imap_unordered(work,jobs[a:b])):
    if i%10==0:print('N5',i+1,x,flush=True)
 else:{'data':data,'oracle':oracle,'analyse':analyse,'invariant':invariant}[sys.argv[1]]()
