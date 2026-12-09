"""Single-thread CPU timings, batch 16; algorithmic score storage, not peak RSS."""
import time,json,platform,statistics,torch,numpy as np
from pathlib import Path
from threadpoolctl import threadpool_limits
import run

def main():
 torch.manual_seed(7);rows=[]
 with threadpool_limits(limits=1),torch.no_grad():
  for L in (16,32,64,128,256,512):
   x=torch.randn(16,L,16)
   for mode in ('exact','local','linear'):
    m=run.Block(16,4,mode,'sin').eval()
    for _ in range(5):m(x)
    t=[]
    for _ in range(25):
     a=time.perf_counter();m(x);t.append(time.perf_counter()-a)
    # explicit principal intermediate sizes; local unfolded key/value views and other allocations not included
    rows.append(dict(length=L,mode=mode,median_ms=statistics.median(t)*1000,p25_ms=float(np.quantile(t,.25))*1000,p75_ms=float(np.quantile(t,.75))*1000,principal_elements=16*4*({'exact':L*L,'local':L*5,'linear':4*4+L}[mode])))
 run.savej(Path(__file__).parent/'benchmark.json',rows)
 print(json.dumps(rows,indent=2))
if __name__=='__main__':main()
