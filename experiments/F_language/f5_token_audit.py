"""Independent tokenizer/Markov likelihood audit and external literary pilot."""
import collections,hashlib,itertools,json,math,pathlib,re
from f1 import Tokenizer,save,ngram
ROOT=pathlib.Path(__file__).parent
OUT=ROOT/'corpus'
DATA=json.loads((OUT/'datasets.json').read_text())

def pair_merge(q,pair,new):
 out=[];it=iter(q);cur=next(it,None)
 while cur is not None:
  nxt=next(it,None)
  if (cur,nxt)==pair:out.append(new);cur=next(it,None)
  else:out.append(cur);cur=nxt
 return out

def audit_fit(train,t):
 if t.kind=='bpe':
  q=[list(s.encode()) for s in train]
  for i,(a,b,n) in enumerate(t.merges):
   counts=collections.Counter();
   for seq in q:counts.update(zip(seq[:-1],seq[1:]))
   expected=sorted(counts,key=lambda pair:(-counts[pair],pair))[0];assert (a,b)==expected and n==256+i and counts[expected]>=2
   q=[pair_merge(seq,(a,b),n) for seq in q]
  assert all(t.encode(s)==seq for s,seq in zip(train,q))
 elif t.kind=='char':assert t.symbols==sorted(set(''.join(train)))
 elif t.kind=='word':assert t.symbols==sorted({p.group() for s in train for p in re.finditer(r'\w+|[^\w\s]|\s+',s)})
 else:assert t.symbols==list(range(256))

def independent_nll(t,train,docs,n):
 # Flat joint counts instead of nested transition counters; sum matching joint counts per context.
 joint=collections.Counter();ctx=collections.Counter()
 def windows(s):
  x=[t.bos]*(n-1)+t.encode(s)+[t.eos];return [tuple(x[i:i+n]) for i in range(len(x)-n+1)]
 for doc in train:
  for w in windows(doc):joint[w]+=1;ctx[w[:-1]]+=1
 loss=[math.log(ctx[w[:-1]]+.1*t.vocab)-math.log(joint[w]+.1) for doc in docs for w in windows(doc)]
 return math.fsum(loss)/len(loss),len(loss)

def run():
 results=[];baseline_checks=[];p=OUT/'external/tinyshakespeare_excerpt.txt';b=p.read_bytes();s=b.decode('utf-8');all_original=list(itertools.chain.from_iterable(DATA['literary'].values()));assert s.strip() not in all_original;assert not any(x.strip() in s or s.strip() in x for x in all_original)
 for corpus,splits in DATA.items():
  for kind in ('char','byte','word','bpe'):
   t=Tokenizer(kind,splits['train']);audit_fit(splits['train'],t)
   if kind in ('byte','bpe'):
    expansion={i:bytes([i]) for i in range(256)}
    for a,b1,n in t.merges:expansion[n]=expansion[a]+expansion[b1]
    for d in itertools.chain.from_iterable(splits.values()):assert b''.join(expansion[i] for i in t.encode(d))==d.encode()
   for split,docs in splits.items():
    for n in (1,2,3,5):
     a,targets=independent_nll(t,splits['train'],docs,n);ref=ngram(t,splits['train'],docs,n);err=abs(a-ref['nll']);assert err<1e-10 and targets==ref['targets'];baseline_checks.append({'corpus':corpus,'kind':kind,'split':split,'n':n,'nll_error':err})
   if corpus=='literary':
    q=t.encode(s);u=q.count(t.unk);results.append({'kind':kind,'tokens':len(q),'unknown':u,'roundtrip':t.decode(q)==s,'ngrams':[ngram(t,splits['train'],[s],n) for n in (1,2,3,5)]})
 save(ROOT/'F5_token_audit.json',{'external_source':'https://github.com/karpathy/char-rnn/blob/master/data/tinyshakespeare/input.txt','full_source_git_blob':'7dcb3a2d4cc3b48b6283dd46870bfeb78f88aac9','source_range':'lines 1-25 retrieved through GitHub connector; public-domain Shakespeare text excerpt, not whole corpus','excerpt_sha256':hashlib.sha256(b).hexdigest(),'bytes':len(b),'natural_license':'underlying original Shakespeare text public domain; source excerpt only','baseline_checks':baseline_checks,'external_literary_tokenizer_only':results,'limits':'Independent acquisition of a short literary excerpt, not independent validation of synthetic neural models. Same author as one historical literary test, different work/provider. No natural LM generalization claim.'});print('Tokenizer audit',len(baseline_checks),'independent ngram checks; external excerpt',len(b),'bytes')
if __name__=='__main__':run()
