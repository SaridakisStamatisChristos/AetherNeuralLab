"""Independent Torch replay and separate scalar reference checks."""
from mechanism import *
import math
from torch.nn import functional as F

def audit_n3():
 b=dict(np.load(R/'N3_bases.npz'));k,v,q,y,rv,wrong=[b[t] for t in ('k','v','q','y','rv','wrong')];n=len(y);metrics=0;agree=0;dis=0;worst=0.;native_dis=0;float32_formula_error=0.;rawcheck=0
 # Verify every archived correctness array against its saved accuracy.
 for f in (R/'interventions').glob('*.json'):
  rows=json.loads(f.read_text());a=np.unpackbits(np.load(f.with_suffix('.npz'))['correct'],axis=1)[:,:n];assert len(rows)==len(a)
  for r,c in zip(rows,a):assert abs(c.mean()-r['accuracy'])<1e-14
  metrics+=int(a.size)
 # Different implementation: projected keys directly; calculate weights in Torch float64; decoder directly from checkpoint.
 for s,o in itertools.product(SEEDS,MODES):
  st=state(100000,24,s,o,200);a={k:v.double() for k,v in st.items()};kt=torch.tensor(k,dtype=torch.float64);qt=torch.tensor(q,dtype=torch.float64);g=F.normalize(kt@a['key.weight'].T,dim=-1);h=F.normalize(qt@a['key.weight'].T,dim=-1);logit=(g*h[:,None]).sum(-1);g=torch.sigmoid(a['scale'].exp().clamp(max=100)*(logit-a['cut'].sigmoid()));tag=f'100000_24_{s}_{o}';rows=json.loads((R/'interventions'/f'{tag}.json').read_text());index={(r['variant'],r['count'],r['operator']):i for i,r in enumerate(rows)};bits=np.unpackbits(np.load(R/'interventions'/f'{tag}.npz')['correct'],axis=1)[:,:n]
  for d,c,op,val in itertools.product((.05,.08),COUNTS,MODES,('random','coherent')):
   gg=torch.cat((g,torch.full((n,c),d,dtype=torch.float64)),1);vv=torch.tensor(np.concatenate((v,(rv if val=='random' else np.repeat(wrong[:,None],32,1))[:,:c]),1));w=[]
   for j in range(gg.shape[1]):
    z=gg[:,j];suffix=gg[:,j+1:]
    if suffix.shape[1]:z=z*((1-suffix).prod(1) if op=='stick' else 1-suffix.max(1).values)
    w.append(z)
   w=torch.stack(w,1);expected=g[:,-1]*((1-d)**c if op=='stick' else 1-d if c else 1);worst=max(worst,float((w[:,11]-expected).abs().max()));assert torch.allclose(w[:,11],expected,atol=1e-10,rtol=0);rawcheck+=n
   gg32=gg.float();e32=gg32[:,11]*((1-d)**c if op=='stick' else 1-d if c else 1);t32=gg32[:,11]*((1-gg32[:,12:]).prod(1) if op=='stick' else 1-gg32[:,12:].max(1).values) if c else gg32[:,11];float32_formula_error=max(float32_formula_error,float((t32-e32).abs().max()));assert float32_formula_error<1e-5
   weighted=(w[:,:,None]*F.one_hot(vv.long(),8).double()).sum(1)/w.sum(1,keepdim=True).clamp_min(1e-12);z=weighted@a['val.weight'].T@a['out.weight'].T+a['out.bias'];ok=(z.argmax(1).numpy()==y);ref=bits[index[f'{val}_{d}',c,op]];dis+=int((ok!=ref).sum());agree+=len(ok)
 assert dis==0;save('N6_N3_audit.json',{'all_saved_correctness_checks':metrics,'independent_Torch_class_correctness_checks':agree,'disagreements':dis,'raw_formula_checks':rawcheck,'max_float64_raw_error':worst,'max_float32_raw_error':float32_formula_error,'scope':'Same host, separate direct projection and explicit suffix loop; correctness bits not full class IDs.'})
 print(json.loads((R/'N6_N3_audit.json').read_text()),flush=True)
if __name__=='__main__':audit_n3()
