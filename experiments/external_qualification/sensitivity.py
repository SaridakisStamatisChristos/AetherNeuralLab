"""Post-hoc sensitivity only: centered crop and peak scaling, never primary gate evidence."""
import sys,zipfile,gzip,json,hashlib
from pathlib import Path
import numpy as np,torch
from threadpoolctl import threadpool_limits
from sklearn.datasets import load_digits
from evaluate import mod,load,save,sha

def main(root,artifact,out):
 torch.set_num_threads(1)
 with zipfile.ZipFile(artifact) as z:
  x=np.frombuffer(gzip.decompress(z.read('t10k-images-idx3-ubyte.gz'))[16:],np.uint8).reshape(-1,28,28);y=np.frombuffer(gzip.decompress(z.read('t10k-labels-idx1-ubyte.gz'))[8:],np.uint8)
 def area(a):
  n=a.shape[1];i=np.arange(8)[:,None];j=np.arange(n)[None,:];w=np.maximum(0,np.minimum(n*(i+1),8*(j+1))-np.maximum(n*i,8*j));return ((w@a.astype(np.int32)@w.T)/(n*n*255)).astype(np.float32)
 def peak(a):return a/np.maximum(a.max((1,2),keepdims=True),1e-8)
 base=area(x);crop=area(x[:,4:24,4:24]);variants={'primary':base,'peak':peak(base),'crop20':crop,'crop20_peak':peak(crop)};rows=[]
 for stage in ('D','E'):
  run=mod(stage+'_sens',root/stage/'run.py')
  for f in sorted((root/stage/'runs').glob(stage+'1*.json')):
   r=load(f);wp=f.with_suffix('.pt');assert sha(wp.read_bytes())==r['weight_sha256'];m=run.Net(r['kind'],8,r['hidden'],10) if stage=='D' else run.make(r['config']);m.load_state_dict(torch.load(wp,map_location='cpu',weights_only=True));m.eval();a={}
   with torch.no_grad():
    for key,v in variants.items():a[key]=float(np.mean(torch.cat([m(t).argmax(-1) for t in torch.tensor(v).split(256)]).numpy()==y))
   rows.append({'key':f.stem,'campaign':stage,'kind':r['kind'] if stage=='D' else r['config'][3],'accuracy':a})
 orig=load_digits().images/16;save(out/'sensitivity.json',{'post_hoc':True,'primary_not_replaced':True,'original_mean_pixel':float(orig.mean()),'original_mean_peak':float(orig.max((1,2)).mean()),'variants':{k:{'mean_pixel':float(v.mean()),'mean_peak':float(v.max((1,2)).mean())} for k,v in variants.items()},'rows':rows})
if __name__=='__main__':
 with threadpool_limits(limits=1):main(*map(Path,sys.argv[1:4]))
