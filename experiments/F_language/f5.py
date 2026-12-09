"""Independent NumPy forward and likelihood, contamination and mask audits."""
import collections,hashlib,itertools,json,math,pathlib,random,re
import numpy as np
from scipy.special import expit,logsumexp,softmax
import torch
from f1 import Tokenizer,save
from f2 import ROOT,DATA,LM
from f4 import load,valid

def linear(x,w,b):return x@w.T+b

def norm(x,w,b):return (x-x.mean(-1,keepdims=True))/np.sqrt(x.var(-1,keepdims=True)+1e-5)*w+b

def reference(x,c,sd):
 s={k:np.asarray(v,dtype=np.float64) for k,v in sd.items()};a=s['emb.weight'][x];kind=c['kind'];w=c['width'];L=a.shape[1]
 def lin(x,k):return linear(x,s[k+'.weight'],s[k+'.bias'])
 if kind=='mlp':
  a=np.pad(a,((0,0),(c['context']-1,0),(0,0)));a=np.stack([a[:,i:i+c['context']].reshape(len(x),-1) for i in range(L)],axis=1);a=np.tanh(lin(a,'core.0'));a=np.tanh(lin(a,'core.2'))
 elif kind in ('rnn','gru','lstm'):
  for layer in range(c['depth']):
   h=np.zeros((len(x),w));cell=h.copy();seq=[]
   for i in range(L):
    p=linear(a[:,i],s[f'core.weight_ih_l{layer}'],s[f'core.bias_ih_l{layer}']);q=linear(h,s[f'core.weight_hh_l{layer}'],s[f'core.bias_hh_l{layer}'])
    if kind=='rnn':h=np.tanh(p+q)
    elif kind=='gru':
     pr,pz,pn=np.split(p,3,axis=-1);qr,qz,qn=np.split(q,3,axis=-1);r=expit(pr+qr);z=expit(pz+qz);n=np.tanh(pn+r*qn);h=(1-z)*n+z*h
    else:
     i1,f1,g1,o1=np.split(p+q,4,axis=-1);cell=expit(f1)*cell+expit(i1)*np.tanh(g1);h=expit(o1)*np.tanh(cell)
    seq.append(h.copy())
   a=np.stack(seq,axis=1)
 else:
  a=a+s['pos.weight'][:L];heads=4;d=w//heads
  for layer in range(c['depth']):
   p=f'core.{layer}.';z=norm(a,s[p+'norm1.weight'],s[p+'norm1.bias']);q,k,v=np.split(linear(z,s[p+'self_attn.in_proj_weight'],s[p+'self_attn.in_proj_bias']),3,axis=-1)
   q,k,v=[i.reshape(len(x),L,heads,d).transpose(0,2,1,3) for i in (q,k,v)];scores=q@k.transpose(0,1,3,2)/math.sqrt(d);scores=np.where(np.triu(np.ones((L,L),bool),1),-np.inf,scores);z=(softmax(scores,axis=-1)@v).transpose(0,2,1,3).reshape(len(x),L,w);a=a+lin(z,p+'self_attn.out_proj');z=norm(a,s[p+'norm2.weight'],s[p+'norm2.bias']);a=a+lin(np.maximum(lin(z,p+'linear1'),0),p+'linear2')
  a=norm(a,s['norm.weight'],s['norm.bias'])
 return lin(a,'out')

def oracle_rows(docs,t,ctx):
 # Independent per-document position partitioning; no use of training batch helper.
 for doc in docs:
  seq=np.array([t.bos]+t.encode(doc)+[t.eos],dtype=np.int64)
  for idx in range(0,len(seq)-1,ctx):
   stop=min(idx+ctx,len(seq)-1);yield seq[idx:stop],seq[idx+1:stop+1]

def measure(m,c,t,sd,docs):
 bylen=collections.defaultdict(list)
 for x,y in oracle_rows(docs,t,c['context']):bylen[len(x)].append((x,y))
 loss=0.;n=0;maxerr=0.;correct=0
 for L,rows in bylen.items():
  for start in range(0,len(rows),32):
   chunk=rows[start:start+32];x=np.stack([r[0] for r in chunk]);y=np.stack([r[1] for r in chunk]);z=reference(x,c,sd)
   with torch.no_grad():torch_z=m(torch.from_numpy(x)).numpy()
   maxerr=max(maxerr,float(np.max(np.abs(z-torch_z))));loss+=float((logsumexp(z,axis=-1)-np.take_along_axis(z,y[...,None],axis=-1)[...,0]).sum());n+=y.size;correct+=int((z.argmax(-1)==y).sum())
 return {'nll':loss/n,'accuracy':correct/n,'targets':n,'max_logit_error':maxerr}

def fresh_grammar():
 # Separate enumerative generator, not f1. Exclude every previously observed document.
 seen=set(itertools.chain.from_iterable(DATA['grammar'].values()));docs=[]
 for length in (3,6,9):
  for a,b in itertools.product(range(10),repeat=2):
   if (a+3*b)%5!=4:continue
   for j in range(4):
    seq=''.join('abcd'[(a+2*b+j+i*i+i*j)%4] for i in range(length));s='{} {} : {} ; {} {} .'.format(a,b,seq,(a+b)%10,seq[0])
    if s not in seen:seen.add(s);docs.append(s)
 return docs

def run():
 results=[];fresh=fresh_grammar();assert fresh and all(all(valid(d)) for d in fresh);save(ROOT/'F5_fresh_corpus.json',fresh)
 for corpus,splits in DATA.items():
  all_docs=list(itertools.chain.from_iterable(splits.values()));assert len(set(all_docs))==len(all_docs)
  for kind in ('char','byte','word','bpe'):
   t=Tokenizer(kind,splits['train']);cfg=json.loads((ROOT/'corpus'/f'{corpus}_{kind}.json').read_text());assert cfg==json.loads(json.dumps(t.config()))
   for d in all_docs:
    q=t.encode(d)
    if t.unk not in q:assert t.decode(q)==d
  if corpus=='grammar':
   groups={k:{(int(d[0])+3*int(d[2]))%5 for d in v} for k,v in splits.items()};assert groups=={'train':{0,1,2},'val':{3},'test':{4},'long':{4},'shift':{4}}
 for p in sorted((ROOT/'runs').glob('*/result.json')):
  r,c,t,m=load(p);sd=torch.load(p.parent/'weights.pt',weights_only=True);assert hashlib.sha256((p.parent/'weights.pt').read_bytes()).hexdigest()==r['weights_sha256'];assert sum(v.numel() for v in sd.values())==r['params'];assert r['best_epoch']==min(r['epochs'],key=lambda x:x['val']['nll'])['epoch'];assert r['source_sha256']==hashlib.sha256((ROOT/'f2.py').read_bytes()).hexdigest()
  checked={}
  for split in ('val','test','long','shift'):
   got=measure(m,c,t,sd,DATA['grammar'][split]);ref=r['metrics'][split];got['nll_error']=abs(got['nll']-ref['nll']);assert got['targets']==ref['targets'];assert got['nll_error']<2e-6 and got['max_logit_error']<5e-5,(p,split,got);checked[split]=got
  # Change every future token at once; compare unchanged prefix logits for all causal families.
  rng=np.random.default_rng(c['seed']);n=min(12,c['context']);x=rng.integers(0,t.vocab,(4,n));y=x.copy();y[:,n//2:]=(y[:,n//2:]+1)%t.vocab
  with torch.no_grad():err=float((m(torch.from_numpy(x))[:,:n//2]-m(torch.from_numpy(y))[:,:n//2]).abs().max())
  assert err<1e-6,(p,err)
  external=measure(m,c,t,sd,fresh);results.append({'id':c['id'],'splits':checked,'future_error':err,'fresh_same_grammar':external})
 save(ROOT/'F5_audit.json',{'runs':results,'fresh_docs':len(fresh),'independence':'NumPy/SciPy numerical implementation and separately coded deterministic corpus generator, same execution environment and same grammar; not independent provider/institution.'});print('F5 audited',len(results),'checkpoints',sum(len(r['splits']) for r in results),'historical split replays; fresh documents',len(fresh),'max logit error',max(s['max_logit_error'] for r in results for s in r['splits'].values()))
if __name__=='__main__':run()
