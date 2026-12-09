"""CPU autoregressive models, validation-only checkpoint selection."""
import argparse,json,math,pathlib,random,time,hashlib,os
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from f1 import Tokenizer,save
ROOT=pathlib.Path(__file__).parent
DATA=json.loads((ROOT/'corpus/datasets.json').read_text())
torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
SEEDS=(17,29,43)
class LM(nn.Module):
 def __init__(self,kind,v,w,ctx,depth=1):
  super().__init__();self.kind=kind;self.ctx=ctx;self.emb=nn.Embedding(v,w)
  if kind=='mlp':self.core=nn.Sequential(nn.Linear(ctx*w,w),nn.Tanh(),nn.Linear(w,w),nn.Tanh())
  elif kind in ('rnn','gru','lstm'):self.core={'rnn':nn.RNN,'gru':nn.GRU,'lstm':nn.LSTM}[kind](w,w,depth,batch_first=True)
  elif kind=='transformer':
   self.pos=nn.Embedding(ctx,w);self.core=nn.ModuleList([nn.TransformerEncoderLayer(w,4,2*w,dropout=0,batch_first=True,norm_first=True) for _ in range(depth)]);self.norm=nn.LayerNorm(w)
  else:raise ValueError(kind)
  self.out=nn.Linear(w,v)
 def forward(self,x):
  a=self.emb(x)
  if self.kind=='transformer':
   if x.shape[1]>self.ctx:raise ValueError('context overflow')
   a=a+self.pos(torch.arange(x.shape[1],device=x.device));mask=torch.ones((x.shape[1],x.shape[1]),device=x.device,dtype=torch.bool).triu(1)
   for layer in self.core:a=layer(a,src_mask=mask)
   return self.out(self.norm(a))
  if self.kind=='mlp':
   a=F.pad(a,(0,0,self.ctx-1,0));a=a.unfold(1,self.ctx,1).transpose(-1,-2).flatten(-2);return self.out(self.core(a))
  return self.out(self.core(a)[0])

def batches(docs,tok,ctx,bs=32,seed=None):
 rows=[]
 for doc in docs:
  q=[tok.bos]+tok.encode(doc)+[tok.eos]
  for i in range(0,len(q)-1,ctx):rows.append((q[i:i+ctx],q[i+1:i+ctx+1]))
 if seed is not None:random.Random(seed).shuffle(rows)
 for i in range(0,len(rows),bs):
  r=rows[i:i+bs];l=max(len(y) for _,y in r);x=torch.full((len(r),l),tok.bos,dtype=torch.long);y=torch.full((len(r),l),-100,dtype=torch.long)
  for j,(a,b) in enumerate(r):x[j,:len(b)]=torch.tensor(a[:len(b)]);y[j,:len(b)]=torch.tensor(b)
  yield x,y

def evaluate(model,docs,tok,ctx):
 model.eval();loss=0.;n=0;correct=0
 with torch.no_grad():
  for x,y in batches(docs,tok,ctx):
   z=model(x);loss+=F.cross_entropy(z.flatten(0,1),y.flatten(),ignore_index=-100,reduction='sum').item();m=y!=-100;n+=m.sum().item();correct+=((z.argmax(-1)==y)&m).sum().item()
 u=sum(tok.encode(s).count(tok.unk) for s in docs);b=sum(len(s.encode()) for s in docs)
 return dict(nll=loss/n,ppl=math.exp(loss/n),bits_per_byte=loss/math.log(2)/b if not u else None,accuracy=correct/n,targets=n,unknown=u)

def train(cfg):
 rid=cfg['id'];d=ROOT/'runs'/rid;d.mkdir(parents=True,exist_ok=True);p=d/'result.json';ck=d/'weights.pt';src=hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest()
 if p.exists():
  r=json.loads(p.read_text());assert r['config']==cfg and r['source_sha256']==src and r['weights_sha256']==hashlib.sha256(ck.read_bytes()).hexdigest();return r
 seed=cfg['seed'];random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);data=DATA[cfg['corpus']];tok=Tokenizer(cfg['tokenizer'],data['train']);model=LM(cfg['kind'],tok.vocab,cfg['width'],cfg['context'],cfg['depth']);opt=torch.optim.AdamW(model.parameters(),lr=.004);history=[];best=float('inf');start=time.perf_counter();train_docs=data['train'][:cfg['docs']];seen=0
 for epoch in range(cfg['epochs']):
  model.train();total=0.;n=0
  for x,y in batches(train_docs,tok,cfg['context'],seed=seed*1000+epoch):
   opt.zero_grad();z=model(x);loss=F.cross_entropy(z.flatten(0,1),y.flatten(),ignore_index=-100);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();k=(y!=-100).sum().item();n+=k;total+=loss.item()*k
  seen+=n;val=evaluate(model,data['val'],tok,cfg['context']);history.append(dict(epoch=epoch+1,train_nll=total/n,train_targets=n,val=val))
  if val['nll']<best:best=val['nll'];best_epoch=epoch+1;best_state={k:v.detach().clone() for k,v in model.state_dict().items()}
 model.load_state_dict(best_state);tmp=ck.with_suffix('.tmp');torch.save(best_state,tmp);os.replace(tmp,ck);result=dict(config=cfg,source_sha256=src,tokenizer=tok.config(),params=sum(p.numel() for p in model.parameters()),epochs=history,best_epoch=best_epoch,training_targets=seen,seconds=time.perf_counter()-start,metrics={s:evaluate(model,data[s],tok,cfg['context']) for s in ('val','test','long','shift') if s in data},weights_sha256=hashlib.sha256(ck.read_bytes()).hexdigest());save(p,result);print(rid,result['params'],round(result['metrics']['test']['nll'],4),flush=True);return result

def configs(stage):
 base=dict(corpus='grammar',tokenizer='char',context=24,depth=1,docs=720,epochs=8)
 if stage=='F2':
  for k,w in [('mlp',20),('rnn',64),('gru',36),('lstm',32),('transformer',32)]:
   for s in SEEDS:yield dict(base,id=f'F2_{k}_{s}',kind=k,width=w,seed=s)
 elif stage=='F3':
  for label,mod in [('width16',{'width':16}),('width48',{'width':48}),('depth2',{'depth':2}),('ctx8',{'context':8}),('ctx40',{'context':40}),('data180',{'docs':180}),('data360',{'docs':360}),('steps4',{'epochs':4}),('bpe',{'tokenizer':'bpe'}),('byte',{'tokenizer':'byte'})]:
   for s in SEEDS:yield dict(base,kind='transformer',width=32,seed=s,id=f'F3_{label}_{s}')|mod

def run(stage):
 rows=[train(c) for c in configs(stage)];save(ROOT/f'{stage}_summary.json',rows)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['F2','F3']);run(p.parse_args().stage)
