"""N6: independent support bisection and cross-implementation scoring."""
from generalize import *
import baselines as b
from torch.nn import functional as F

def bisection(z):
 x=z/2;x=x-x.max(1,keepdims=True);lo=np.min(x,1,keepdims=True)-1;hi=np.max(x,1,keepdims=True)
 for _ in range(80):
  mid=(lo+hi)/2;v=np.maximum(x-mid,0)**2;big=v.sum(1,keepdims=True)>1;lo=np.where(big,mid,lo);hi=np.where(big,hi,mid)
 tau=(lo+hi)/2;return x>tau, np.maximum(x-tau,0)**2

def run():
 rng=np.random.default_rng(280601);support_n=0;dis64=0;dis32=0;err=0.
 for L in (1,12,96,264,1024):
  z=rng.normal(0,3,(100,L));z[:10]=0;z[10:20]=z[10:20,:1];ref,prob=bisection(z);a=support_numpy(z);t=b.support(torch.tensor(z)).numpy();t32=b.support(torch.tensor(z,dtype=torch.float32)).numpy();dis64+=int((a!=ref).sum()+(t!=ref).sum());dis32+=int((t32!=ref).sum());err=max(err,float(abs(prob.sum(1)-1).max()));support_n+=z.size
 assert dis64==0 and err<1e-10
 fr=json.loads((R/'N4_freeze.json').read_text());seal=json.loads((R/'N4_seal.json').read_text());assert sha(R/'N4_seal.json')==fr['seal_sha256'];assert all(sha(R/'N4_data'/f'{k}.npz')==v for k,v in seal['datasets'].items());assert len(fr['runs'])==120;wp=0
 for name,h in fr['runs'].items():
  p=R/'N4_runs'/name;assert sha(p/'result.json')==h;r=json.loads((p/'result.json').read_text());assert all(sha(p/f"{a['updates']}.pt")==a['weights_sha256'] for a in r['history']);wp+=len(r['history'])
 # independently audit new dataset label integrity and exact duplicate input bytes
 seen=set();nd=0
 for name in seal['datasets']:
  d=dict(np.load(R/'N4_data'/f'{name}.npz'));k,v,q,y=[d[a] for a in ('k','v','q','y')];hit=np.all(k==np.sign(q)[:,None],2);# noisy query signs may change; clean source labels from exact original query separately for noisy.
  if name!='noisy96':
   assert hit.any(1).all();ix=k.shape[1]-1-hit[:,::-1].argmax(1);assert np.array_equal(v[np.arange(len(y)),ix],y)
  for a,c,e in zip(k,v,q):
   id=hashlib.sha256(a.tobytes()+c.tobytes()+e.tobytes()).digest();assert id not in seen;seen.add(id)
  nd+=len(y)
 rows=json.loads((R/'N4_results.json').read_text());pred=dict(np.load(R/'N4_predictions.npz'));testy={s:np.load(R/'N4_data'/f'{s}.npz')['y'] for s in ('clean12','repeat96','long128','coherent264','noisy96')};checks=0;replays=0;dis=0;maxnll=0.
 for r in rows:
  s=r['split'];tag='oracle_'+s if r['mode']=='oracle' else f"{r['width']}_{r['seed']}_{r['origin']}_{r['updates']}_{r['mode']}_{s}";pr=pred[tag];assert abs((pr==testy[s]).mean()-r['accuracy'])<1e-12;checks+=len(pr)
  if r['mode']=='oracle' or r['seed'] not in (17,197):continue
  d=dict(np.load(R/'N4_data'/f'{s}.npz'));p=params(torch.load(R/'N4_runs'/f"{r['width']}_{r['seed']}_{r['origin']}"/f"{r['updates']}.pt",weights_only=True));z=p[3]*(cos(p[0],d['k'],d['q'])-p[4]);ww=weights(z,r['mode']);pred0,nll=classify(p,ww,d['v'],d['y']);dis+=int((pred0!=pr).sum());replays+=len(pr);maxnll=max(maxnll,abs(nll-r['nll']))
 # N5 saved predictions and selected direct PyTorch replay on 64 examples per view, both widths and both checkpoints.
 rows5=json.loads((R/'N5_metrics.json').read_text());ds={L:dict(np.load(D/f'{L}.npz')) for L in LENS};check5=0;rep5=0;dis5=0;mx5=0.;archive={}
 for f in O.glob('*.npz'):archive[f.stem]=dict(np.load(f))
 for r in rows5:
  L=r['length'];d=ds[L];view=r['view'];tag=f"{r['width']}_{r['seed']}_{r['origin']}_{r['updates']}";pr=archive[tag][f"{L}_{view}_{r['mode']}"];assert abs((pr==d['y']).mean()-r['accuracy'])<1e-12;check5+=len(pr)
  if r['seed'] not in (17,197):continue
  kid='far' if view=='far' else 'near2' if view.startswith('near2') else 'mixed';v=d['vc' if view.endswith('coherent') else 'v'][:64];q=d['qn'][:64] if view.endswith('noisy') else TABLE[d['q'][:64]];k=TABLE[d[kid][:64]].astype(np.float32);net=b.Net(r['width'],r['mode']);net.load_state_dict(torch.load(R/'N4_runs'/f"{r['width']}_{r['seed']}_{r['origin']}"/f"{r['updates']}.pt",weights_only=True));net.eval()
  with torch.no_grad():zz=net(torch.tensor(k),torch.tensor(v),torch.tensor(q,dtype=torch.float32));pp=zz.argmax(1).numpy()
  dis5+=int((pp!=pr[:64]).sum());rep5+=len(pp)
 save('N6_competitive_audit.json',{'support_elements':support_n,'support_disagreements_float64':dis64,'support_disagreements_float32':dis32,'max_entmax_probability_sum_error':err,'N4_checkpoints':wp,'N4_dataset_rows':nd,'N4_prediction_metric_checks':checks,'N4_independent_numpy_class_predictions':replays,'N4_disagreements':dis,'N4_max_nll_error':maxnll,'N5_prediction_metric_checks':check5,'N5_independent_torch_class_predictions':rep5,'N5_disagreements':dis5,'scope':'Same host, different numerical forward, not independent institutional replication. Float32 support boundaries can differ; all observed disagreements disclosed.'});print((R/'N6_competitive_audit.json').read_text(),flush=True)
if __name__=='__main__':run()
