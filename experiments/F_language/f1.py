"""F1: deterministic document-disjoint corpus and train-only tokenizers."""
import collections as C, hashlib, json, math, random, re, time, pathlib, statistics
ROOT=pathlib.Path(__file__).parent
OUT=ROOT/'corpus'
SEED=9271

def sha(b): return hashlib.sha256(b).hexdigest()
def save(p,x):
 p=pathlib.Path(p); tmp=p.with_suffix(p.suffix+'.tmp'); tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n'); tmp.replace(p)

def grammar(seed=SEED):
 rng=random.Random(seed); out={s:[] for s in ('train','val','test','long','shift')}; seen=set()
 # Pair split is frozen before sampling. The same atoms occur in all partitions.
 pairs=[(a,b) for a in range(10) for b in range(10)]
 for split,n in [('train',720),('val',120),('test',120),('long',120),('shift',120)]:
  while len(out[split])<n:
   a,b=rng.choice(pairs); group=(a+3*b)%5
   if split=='train' and group>=3 or split=='val' and group!=3 or split=='test' and group!=4 or split in ('long','shift') and group!=4: continue
   k=rng.randint(2,5) if split!='long' else rng.randint(8,12)
   seq=[rng.choice('abcd') for _ in range(k)] if split!='shift' else [rng.choice('abcd') for _ in range(k-1)]+['z']
   # Last number is a deterministic compositional target; echo tests delayed recall.
   text=f'{a} {b} : '+''.join(seq)+f' ; {(a+b)%10} {seq[0]} .'
   if text in seen: continue
   seen.add(text);out[split].append(text)
 return out

def natural():
 files={'train':['dequincey','herbert-en','pope-en'],'val':['shelley-en'],'test':['shakespeare-en']};out={}; prov=[]
 for split,names in files.items():
  out[split]=[]
  for name in names:
   p=OUT/'source'/f'{name}.tex'; b=p.read_bytes();s=b.decode('utf-8');s='\n'.join(x for x in s.splitlines() if not x.startswith(('\\start','\\stop')));s=s.replace('\\quotation{','“').replace('}','”').strip();out[split].append(s)
   prov.append(dict(split=split,source=p.name,sha256=sha(b),text_sha256=sha(s.encode()),source_path='/usr/share/texmf/tex/context/sample/third/'+p.name,license='Underlying English literary text public domain (authors died before 1860); local TeX sample transcription, markup removed; no independent source acquisition.'))
 return out,prov

class Tokenizer:
 def __init__(self,kind,train,merges=64):
  self.kind=kind;self.merges=[]
  if kind=='byte' or kind=='bpe':
   self.symbols=list(range(256)); seq=[list(x.encode()) for x in train]
   if kind=='bpe':
    for _ in range(merges):
     cnt=C.Counter(p for s in seq for p in zip(s,s[1:]))
     if not cnt:break
     pair=min(cnt,key=lambda p:(-cnt[p],p))
     if cnt[pair]<2:break
     new=256+len(self.merges);self.merges.append((*pair,new));seq=[self.merge(s,*pair,new) for s in seq]
    self.symbols+=list(range(256,256+len(self.merges)))
  else: self.symbols=sorted({v for s in train for v in self.split(s)})
  self.index={s:i for i,s in enumerate(self.symbols)};self.unk=len(self.symbols);self.eos=self.unk+1;self.bos=self.unk+2;self.vocab=self.bos+1
 def split(self,s):return list(s) if self.kind=='char' else re.findall(r'\w+|[^\w\s]|\s+',s,flags=re.UNICODE)
 @staticmethod
 def merge(s,a,b,new):
  out=[];i=0
  while i<len(s):
   if i+1<len(s) and s[i]==a and s[i+1]==b:out.append(new);i+=2
   else:out.append(s[i]);i+=1
  return out
 def encode(self,s):
  if self.kind in ('byte','bpe'):
   q=list(s.encode())
   for a,b,n in self.merges:q=self.merge(q,a,b,n)
   return q
  return [self.index.get(v,self.unk) for v in self.split(s)]
 def decode(self,q):
  if self.kind in ('byte','bpe'):
   table={i:bytes([i]) for i in range(256)}
   for a,b,n in self.merges:table[n]=table[a]+table[b]
   return b''.join(table[i] for i in q).decode('utf-8')
  return ''.join(self.symbols[i] if i<self.unk else '�' for i in q)
 def config(self):return dict(kind=self.kind,symbols=self.symbols,merges=self.merges,unk=self.unk,bos=self.bos,eos=self.eos,vocab=self.vocab)

def ngram(tok,train,eval_docs,n,alpha=.1):
 counts=C.defaultdict(C.Counter)
 for doc in train:
  s=[tok.bos]*(n-1)+tok.encode(doc)+[tok.eos]
  for i in range(n-1,len(s)):counts[tuple(s[i-n+1:i])][s[i]]+=1
 sums={k:sum(c.values()) for k,c in counts.items()};loss=0;tokens=0;total_bytes=0;unknown=0
 for doc in eval_docs:
  q=tok.encode(doc);unknown+=q.count(tok.unk);total_bytes+=len(doc.encode());s=[tok.bos]*(n-1)+q+[tok.eos]
  for i in range(n-1,len(s)):
   ctx=tuple(s[i-n+1:i]);p=(counts.get(ctx,{}).get(s[i],0)+alpha)/(sums.get(ctx,0)+alpha*tok.vocab);loss-=math.log(p);tokens+=1
 return dict(n=n,nll=loss/tokens,ppl=math.exp(loss/tokens),bits_per_byte=loss/math.log(2)/total_bytes if not unknown else None,unknown=unknown,targets=tokens)

def run():
 OUT.mkdir(exist_ok=True);nat,prov=natural();datasets={'grammar':grammar(),'literary':nat};save(OUT/'datasets.json',datasets);save(OUT/'provenance.json',{'synthetic_seed':SEED,'generator':'f1.py','synthetic_license':'original generated research data','natural':prov});records=[]
 for corpus,splits in datasets.items():
  all_docs=[s for ds in splits.values() for s in ds];assert len(all_docs)==len(set(all_docs));assert len({sha(s.encode()) for s in all_docs})==len(all_docs)
  for kind in ('char','byte','word','bpe'):
   t0=time.perf_counter();tok=Tokenizer(kind,splits['train']);fit=time.perf_counter()-t0;save(OUT/f'{corpus}_{kind}.json',tok.config())
   for split,docs in splits.items():
    start=time.perf_counter();seq=[tok.encode(x) for x in docs];elapsed=time.perf_counter()-start;tokens=sum(map(len,seq));b=sum(len(x.encode()) for x in docs);c=sum(map(len,docs));words=sum(len(re.findall(r'\w+',x)) for x in docs);u=sum(q.count(tok.unk) for q in seq);roundtrips=sum(tok.decode(q)==x for x,q in zip(docs,seq));assert kind not in ('byte','bpe') or roundtrips==len(docs)
    records.append(dict(corpus=corpus,tokenizer=kind,split=split,docs=len(docs),vocab=tok.vocab,tokens=tokens,bytes=b,characters=c,mean_sequence=tokens/len(docs),fertility=tokens/max(words,1),unknown=u,roundtrips=roundtrips,fixed_payload_bits_per_byte=tokens*math.ceil(math.log2(tok.vocab))/b,fit_seconds=fit,encode_seconds=elapsed,ngrams=[ngram(tok,splits['train'],docs,n) for n in (1,2,3,5)]))
 save(OUT/'f1_results.json',records);print('F1 records',len(records),'documents',{k:{s:len(d) for s,d in v.items()} for k,v in datasets.items()})
if __name__=='__main__':run()
