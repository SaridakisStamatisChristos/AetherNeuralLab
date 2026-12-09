"""Frozen checkpoint generation and exact arithmetic/echo oracles; no retraining."""
import collections, json, math, pathlib, re, statistics, time
import torch
from f1 import Tokenizer,save
from f2 import ROOT,DATA,LM,SEEDS,batches
PAT=re.compile(r'([0-9]) ([0-9]) : ([abcdz]+) ; ([0-9]) ([abcdz]) \.')

def valid(s):
 m=PAT.fullmatch(s)
 if not m:return (False,False,False)
 a,b,seq,c,e=m.groups();return True,(int(a)+int(b))%10==int(c),seq[0]==e

def load(p):
 r=json.loads(p.read_text());c=r['config'];t=Tokenizer(c['tokenizer'],DATA[c['corpus']]['train']);assert json.loads(json.dumps(t.config()))==r['tokenizer'];m=LM(c['kind'],t.vocab,c['width'],c['context'],c['depth']);m.load_state_dict(torch.load(p.parent/'weights.pt',weights_only=True));m.eval();return r,c,t,m

def decode_generation(t,q):
 if any(i in (t.bos,t.eos,t.unk) for i in q):return None
 try:return t.decode(q)
 except (UnicodeDecodeError,KeyError):return None

def generate(m,t,prefix,max_new,seed=None):
 q=[t.bos]+t.encode(prefix);initial=len(q);rng=None if seed is None else torch.Generator().manual_seed(seed);stopped=False
 with torch.no_grad():
  for _ in range(max_new):
   z=m(torch.tensor([q[-m.ctx:]]))[0,-1];i=int(z.argmax()) if rng is None else int(torch.multinomial(z.softmax(0),1,generator=rng));
   if i==t.eos:stopped=True;break
   q.append(i)
 return decode_generation(t,q[initial:]),stopped

def run():
 records=[];samples=[];timings=[];train=set(DATA['grammar']['train']);
 for p in sorted((ROOT/'runs').glob('*/result.json')):
  r,c,t,m=load(p)
  x,_=next(batches(DATA['grammar']['test'],t,c['context']));
  with torch.no_grad():
   for _ in range(3):m(x)
   ts=[]
   for _ in range(10):a=time.perf_counter_ns();m(x);ts.append((time.perf_counter_ns()-a)/1e6)
  timings.append(dict(id=c['id'],shape=list(x.shape),median_ms=statistics.median(ts),trials_ms=ts))
  if not (c['id'].startswith('F2_') or c['id'].startswith('F3_byte_')):continue
  for split in ('test','long','shift'):
   rows=[]
   for doc in DATA['grammar'][split]:
    prefix=doc.split(' ; ')[0]+' ; ';suffix,stop=generate(m,t,prefix,8);out=prefix+suffix if suffix is not None else None;v=valid(out or '') if stop else (False,False,False);rows.append(dict(source=doc,output=out,generated_suffix=suffix,stop=stop,syntax=v[0],sum=v[1],echo=v[2],exact=stop and out==doc,unknown_input=t.unk in t.encode(prefix)))
   records.append(dict(id=c['id'],split=split,n=len(rows),syntax=sum(q['syntax'] for q in rows)/len(rows),sum=sum(q['sum'] for q in rows)/len(rows),echo=sum(q['echo'] for q in rows)/len(rows),exact=sum(q['exact'] for q in rows)/len(rows),unknown_inputs=sum(q['unknown_input'] for q in rows),rows=rows))
  texts=[]
  for i in range(40):
   s,stop=generate(m,t,'',40,100000+c['seed']*100+i);v=valid(s or '') if stop else (False,False,False);texts.append(dict(text=s,stopped=stop,syntax=v[0],sum=v[1],echo=v[2],exact_train=s in train,repeated_trigram=bool(s and len(set(zip(s,s[1:],s[2:])))<len(s)-2)))
  samples.append(dict(id=c['id'],n=len(texts),unique=len({x['text'] for x in texts}),valid=sum(x['syntax'] and x['sum'] and x['echo'] for x in texts),memorized=sum(x['exact_train'] for x in texts),stopped=sum(x['stopped'] for x in texts),repeated_trigram=sum(x['repeated_trigram'] for x in texts),samples=texts))
 save(ROOT/'F4_results.json',records);save(ROOT/'F4_generation.json',samples);save(ROOT/'F3_inference.json',timings);print('F4',len(records),'split/model evaluations',sum(x['n'] for x in records),'prefix generations',sum(x['n'] for x in samples),'unconditional samples')
if __name__=='__main__':run()
