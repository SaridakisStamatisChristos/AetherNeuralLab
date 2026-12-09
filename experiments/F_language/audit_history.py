"""Read-only inventory of historical evidence: never extract or run historical code."""
import argparse,ast,hashlib,io,json,pathlib,zipfile,collections
import torch
EXPECTED='18084bce7b5a4a1db7a8f0dc57e7877ffb41bd125eb391d810b2c865ed7ff28d'
def sha(b):return hashlib.sha256(b).hexdigest()
def walk_values(x,path=''):
 if torch.is_tensor(x):yield path,x
 elif isinstance(x,dict):
  for k,v in x.items():yield from walk_values(v,f'{path}/{k}')
 elif isinstance(x,(tuple,list)):
  for i,v in enumerate(x):yield from walk_values(v,f'{path}/{i}')
def audit(p):
 torch.set_num_threads(1);b=p.read_bytes();assert len(b)==15192532 and sha(b)==EXPECTED;out={'archive_sha256':sha(b),'archives':[],'weights':[],'source':[],'json':[],'anomalies':[],'manifest_checks':0}
 def scan(b,path):
  try:z=zipfile.ZipFile(io.BytesIO(b))
  except zipfile.BadZipFile:out['anomalies'].append({'path':path,'size':len(b),'sha256':sha(b),'problem':'invalid nested ZIP'});return
  assert z.testzip() is None;names=z.namelist();assert len(names)==len(set(names));out['archives'].append({'path':path,'sha256':sha(b),'entries':len(names)})
  for n in names:
   raw=z.read(n);loc=path+'/'+n
   if n.endswith('.zip'):scan(raw,loc)
   elif n.endswith('.json'):
    try:
     obj=json.loads(raw);out['json'].append({'path':loc,'sha256':sha(raw),'kind':type(obj).__name__})
     if 'manifest' in n.lower() and isinstance(obj,dict):
      for k,h in obj.items():
       if isinstance(h,str) and len(h)==64:assert k in names and sha(z.read(k))==h,(loc,k);out['manifest_checks']+=1
    except (ValueError,UnicodeDecodeError) as e:out['anomalies'].append({'path':loc,'problem':'JSON parse error','error':str(e)})
   elif n.endswith('.py'):
    try:ast.parse(raw);ok=True
    except SyntaxError:ok=False
    out['source'].append({'path':loc,'sha256':sha(raw),'syntax_ok':ok})
   elif n.endswith('.pt'):
    row={'path':loc,'sha256':sha(raw)}
    try:
     x=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True);t=[{'path':k,'shape':list(v.shape),'dtype':str(v.dtype),'finite':bool(torch.isfinite(v).all())} for k,v in walk_values(x)];row['tensors']=t;row['finite']=bool(t) and all(v['finite'] for v in t)
    except Exception as e:row['load_error']=str(e)
    out['weights'].append(row)
 scan(b,p.name);return out
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('archive',type=pathlib.Path);p.add_argument('output',type=pathlib.Path);a=p.parse_args();r=audit(a.archive);a.output.write_text(json.dumps(r,indent=2)+'\n');print({k:len(r[k]) for k in ('archives','weights','source','json','anomalies')},'manifest checks',r['manifest_checks'],'finite weight files',sum(x.get('finite',False) for x in r['weights']),'safe load errors',sum('load_error' in x for x in r['weights']));print(r['anomalies']);print('source parse errors',[x['path'] for x in r['source'] if not x['syntax_ok']])
