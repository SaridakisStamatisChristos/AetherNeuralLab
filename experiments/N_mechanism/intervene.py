from mechanism import *
import multiprocessing as mp

def data():
 assert not (R/'N3_seal.json').exists();r=np.random.default_rng(280301);B=2000;q=r.choice([-1,1],(B,12)).astype(np.int8);k=r.choice([-1,1],(B,12,12)).astype(np.int8);k[:,:,0]*=np.where(np.all(k==q[:,None],2),-1,1);v=r.integers(8,size=(B,12));old=r.integers(0,11,B);ii=np.arange(B);k[ii,old]=q;k[:,-1]=q;v[:,-1]=(v[ii,old]+r.integers(1,8,B))%8;y=v[:,-1].copy();order=np.argsort(r.random((B,12)),axis=1);near=q.copy();near[ii[:,None],order[:,:2]]*=-1;far=q.copy();far[ii[:,None],order[:,:6]]*=-1;rv=r.integers(8,size=(B,32));wrong=(y+r.integers(1,8,B))%8;perm=np.argsort(r.random((B,32)),axis=1);noise=r.normal(size=q.shape);hetero=np.repeat(q[:,None],32,axis=1);oo=np.argsort(r.random((B,32,12)),axis=2)[:,:,:2];np.put_along_axis(hetero,oo,-np.take_along_axis(hetero,oo,axis=2),axis=2)
 np.savez_compressed(R/'N3_bases.npz',k=k,v=v,q=q,y=y,near=near,far=far,rv=rv,wrong=wrong,perm=perm,noise=noise,order=order,hetero=hetero);save('N3_seal.json',{'data_sha256':sha(R/'N3_bases.npz'),'n':B,'seed':280301,'source_sha256':sha(__file__)})
def work(args):
 n,w,s,origin=args;tag=f'{n}_{w}_{s}_{origin}';out=R/'interventions';out.mkdir(exist_ok=True);jp=out/f'{tag}.json';ap=out/f'{tag}.npz'
 if jp.exists() and ap.exists():return tag
 d=dict(np.load(R/'N3_bases.npz'));k,v,q,y,near,far,rv,wrong,perm,noise,order,hetero=[d[x] for x in ('k','v','q','y','near','far','rv','wrong','perm','noise','order','hetero')];B=len(y);ii=np.arange(B);assert np.all(k[:,-1]==q) and np.all(v[:,-1]==y) and np.all((near!=q).sum(1)==2) and np.all((far!=q).sum(1)>=6);assert len({a.tobytes()+b.tobytes()+c.tobytes() for a,b,c in zip(k,v,q)})==B
 p=params(state(n,w,s,origin,200));gp=gate(p,k,q);dn=gate(p,near[:,None],q)[:,0];df=gate(p,far[:,None],q)[:,0];result=[];preds=[]
 def evaluate(label,g,vv,c,op):
  ok,ww,ma,z=pred(p,g,vv,op,y);target=ww[:,11];z0=z[ii,y];z[ii,y]=-1e9;result.append(dict(tag=tag,variant=label,count=c,operator=op,accuracy=float(ok.mean()),raw_target=float(target.mean()),norm_target=float((target/np.maximum(ww.sum(1),1e-12)).mean()),target_class_mass=float(ma[ii,y].mean()),margin=float((z0-z.max(1)).mean())));preds.append(ok)
 for val in ['random','coherent']:
  vals=rv if val=='random' else np.repeat(wrong[:,None],32,axis=1)
  for dc in ['native']+list(CLAMPS):
   ds=dn if dc=='native' else np.full(B,dc)
   for c in COUNTS:
    g=np.concatenate((gp,np.repeat(ds[:,None],c,axis=1)),1);vv=np.concatenate((v,vals[:,:c]),1)
    for op in MODES:evaluate(f'{val}_{dc}',g,vv,c,op)
 for val in ['random','coherent']:
  vals=rv if val=='random' else np.repeat(wrong[:,None],32,axis=1)
  for c in COUNTS:
   gs=np.where(np.arange(32)[None,:]<c,dn[:,None],df[:,None]);vv=np.concatenate((v,vals),1)
   for op in MODES:
    evaluate(f'fixed_{val}',np.concatenate((gp,gs),1),vv,c,op);evaluate(f'permuted_{val}',np.concatenate((gp,np.take_along_axis(gs,perm,1)),1),np.concatenate((v,np.take_along_axis(vals,perm,1)),1),c,op)
 for label in ('h1','h2','h3','h4','h6','noise.1','noise.35','hetero'):
  qq=q.astype(float);kk=near.copy()
  if label.startswith('h') and label!='hetero':kk=q.copy();kk[ii[:,None],order[:,:int(label[1:])]]*=-1
  if label.startswith('noise'):qq+=float(label[5:])*noise
  pre=gate(p,k,qq);sg=gate(p,hetero if label=='hetero' else np.repeat(kk[:,None],32,axis=1),qq)
  for c in (0,8,32):
   for op in MODES:evaluate(label,np.concatenate((pre,sg[:,:c]),1),np.concatenate((v,rv[:,:c]),1),c,op)
 np.savez_compressed(ap,correct=np.packbits(np.asarray(preds),axis=1));jp.write_text(json.dumps(result,allow_nan=False));return tag

def boot(x,seed=280999):
 rng=np.random.default_rng(seed);a=[];b=[];S,N=x.shape
 for _ in range(100):
  sc=rng.multinomial(S,[1/S]*S,size=100);u=rng.multinomial(N,[1/N]*N,size=100);v=sc@x/S;a.extend((v*u).sum(1)/N);b.extend(v.mean(1))
 per=x.mean(1);sg=np.array(list(itertools.product((-1,1),repeat=S)));p=float(np.mean(abs(sg@per/S)>=abs(per.mean())-1e-14));return dict(mean=float(x.mean()),ci=np.quantile(a,[.025,.975]).tolist(),seed_ci=np.quantile(b,[.025,.975]).tolist(),per_seed=per.tolist(),p=p)
def analyse():
 rows=[];z={};idx={}
 for f in sorted((R/'interventions').glob('*.json')):
  rr=json.loads(f.read_text());a=np.load(f.with_suffix('.npz'))['correct'];assert len(rr)==len(a);z[f.stem]=a
  for i,r in enumerate(rr):idx[r['tag'],r['variant'],r['count'],r['operator']]=i;rows.append(r)
 def get(n,w,s,o,label,c,op):
  t=f'{n}_{w}_{s}_{o}';return np.unpackbits(z[t][idx[t,label,c,op]])[:2000].astype(float)
 def delta(n,w,s,o,label,op):return get(n,w,s,o,label,32,op)-get(n,w,s,o,label,0,op)
 def did(n,w,s,label):return np.mean([delta(n,w,s,o,label,'max1')-delta(n,w,s,o,label,'stick') for o in MODES],axis=0)
 results={};x=np.stack([did(100000,24,s,'random_0.08') for s in SEEDS]);results['primary_D']=boot(x);results['native_stick_drop']=boot(np.stack([-delta(100000,24,s,'stick','random_native','stick') for s in SEEDS]));results['native_smv_drop']=boot(np.stack([-delta(100000,24,s,'max1','random_native','max1') for s in SEEDS]));results['D08_minus_D05']=boot(np.stack([did(100000,24,s,'random_0.08')-did(100000,24,s,'random_0.05') for s in SEEDS]));results['origins']=len(z);results['rows']=len(rows);results['all_cells']=[dict(n=n,width=w,variant=l,mean_D=float(np.mean([did(n,w,s,l) for s in SEEDS]))) for n,w,l in itertools.product(SIZES,WIDTHS,['random_native','random_0.05','random_0.08','coherent_0.08','fixed_random','permuted_random']) if all(f'{n}_{w}_{s}_{o}' in z for s in SEEDS for o in MODES)];save('N3_statistics.json',results);print({k:v for k,v in results.items() if k!='all_cells'},flush=True)
if __name__=='__main__':
 if sys.argv[1]=='data':data()
 elif sys.argv[1]=='score':
  assert sha(R/'N3_bases.npz')==json.loads((R/'N3_seal.json').read_text())['data_sha256'];jobs=list(itertools.product((100000,768,2000,10000,50000),WIDTHS,SEEDS,MODES));a=int(sys.argv[2]) if len(sys.argv)>2 else 0;b=int(sys.argv[3]) if len(sys.argv)>3 else len(jobs)
  with mp.get_context('fork').Pool(4) as pool:
   for i,x in enumerate(pool.imap_unordered(work,jobs[a:b])):
    if i%10==0:print('N3 completed',i+1,x,flush=True)
 else:analyse()
