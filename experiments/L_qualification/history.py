"""Read-only recursive historical qualification, no training."""
import io,zipfile,hashlib,json,pathlib,re,ast,collections
import numpy as np,torch
ROOT=pathlib.Path(__file__).parent
PARENT=ROOT.parent.parent/'AetherNeuralLab_Campaigns_ABCDEFGHIJK_L0.zip'
def sha(b):return hashlib.sha256(b).hexdigest()
def run(p=PARENT):
 b=p.read_bytes();assert sha(b)=='ca8a4f131c73e09530e1965da53efbfd3aa00ec2d61dd7102cc06a2f3c76e6ff';seen=set();rows=[];anomalies=[];files=[];counts=collections.Counter();sources={}
 def tensors(x):
  if torch.is_tensor(x):yield x
  elif isinstance(x,dict):
   for v in x.values():yield from tensors(v)
  elif isinstance(x,(tuple,list)):
   for v in x:yield from tensors(v)
 def visit(data,path):
  digest=sha(data)
  if not data:assert path.endswith('B2_spatial/AetherNeuralLab_B2.zip');anomalies.append({'path':path,'type':'known_empty_B2'});return
  if digest in seen:return
  seen.add(digest);z=zipfile.ZipFile(io.BytesIO(data));assert z.testzip() is None;names=z.namelist();assert len(names)==len(set(names));row={'path':path,'sha256':digest,'entries':len(names),'manifests':[]};rows.append(row)
  for n in names:
   if n.endswith('/'):continue
   d=z.read(n);loc=path+'!'+n;counts['entries']+=1
   if n.endswith('.zip'):visit(d,loc)
   elif n.endswith('.json'):
    j=json.loads(d);counts['json']+=1
    if 'manifest' in n.lower():
     if isinstance(j,dict) and all(isinstance(v,str) and re.fullmatch('[a-f0-9]{64}',v) for v in j.values()):
      for k,v in j.items():assert sha(z.read(k))==v,(loc,k)
      row['manifests'].append({'path':n,'count':len(j)});counts['manifest_hashes']+=len(j)
     else:anomalies.append({'path':loc,'type':'unknown_manifest_schema'})
   elif n.endswith('.py'):
    ast.parse(d);counts['python']+=1;sources[loc]={'sha256':sha(d),'git_blob':hashlib.sha1(f'blob {len(d)}\0'.encode()+d).hexdigest()}
   elif n.endswith('.pt'):
    x=torch.load(io.BytesIO(d),map_location='cpu',weights_only=True);ts=list(tensors(x));assert ts and all(torch.isfinite(t).all() for t in ts),loc;counts['pt']+=1;counts['tensors']+=len(ts)
   elif n.endswith('.npz'):
    with np.load(io.BytesIO(d),allow_pickle=False) as f:
     for k in f.files:
      a=f[k];assert a.dtype.kind not in 'fc' or np.isfinite(a).all(),(loc,k)
    counts['npz']+=1
   elif n.endswith('SHA256SUMS') or n.endswith('canonical.md5') or n.endswith('canonical.sha256'):
    for line in d.decode().splitlines():
     digest0,key=line.split(maxsplit=1);key=key.lstrip('*');dest=str(pathlib.PurePosixPath(n).parent/key);actual=hashlib.new('md5' if n.endswith('canonical.md5') else 'sha256',z.read(dest)).hexdigest();
     if actual!=digest0:
      anomalies.append({'path':loc,'type':'historical_text_digest_mismatch','file':dest,'recorded':digest0,'actual':actual});assert n.endswith('canonical.md5') and len(digest0)==31 and dest.endswith('t10k-images-idx3-ubyte.gz')
     else:counts['text_digest_checks']+=1
   files.append({'path':loc,'sha256':sha(d),'bytes':len(d)})
 visit(b,p.name);result={'parent_sha256':sha(b),'archives':rows,'counts':dict(counts),'anomalies':anomalies,'sources':sources,'inventory':files,'historical_activity':{'primary_neural_runs':677,'original_initializations':674,'warm_starts':3,'reported_primary_epochs_heterogeneous':42385,'population_searches_not_neural_runs':6,'classical_search_runs_I1':24},'external_review':'Attributed Claude report, raw logs unavailable. No provider independence attested.'};(ROOT/'L1_inventory.json').write_text(json.dumps(result,indent=2)+'\n');print({k:v for k,v in result.items() if k not in ('archives','sources','inventory')},len(rows))
if __name__=='__main__':run()
