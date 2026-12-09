"""Selected same-host full deterministic repeat fits (excluded from primary counts)."""
import baselines as b
from mechanism import *
import multiprocessing as mp

def run(args):
 w,s,m=args;b.O=R/'N4_reproduction';b.O.mkdir(exist_ok=True);name=b.work(args);a=json.loads((R/'N4_runs'/name/'result.json').read_text());z=json.loads((b.O/name/'result.json').read_text());out=[]
 for x,y in zip(a['history'],z['history']):
  out.append(dict(updates=x['updates'],weights_byte_identical=x['weights_sha256']==y['weights_sha256'],validation_accuracy_exact=x['val_accuracy']==y['val_accuracy'],validation_nll_exact=x['val_nll']==y['val_nll']))
 assert all(t['weights_byte_identical'] and t['validation_accuracy_exact'] and t['validation_nll_exact'] for t in out);return dict(width=w,seed=s,mode=m,checkpoints=out)
if __name__=='__main__':
 with mp.get_context('fork').Pool(4) as p:rows=p.map(run,[(w,17,m) for w in WIDTHS for m in ('max1','sieve')])
 save('N6_repeat_fits.json',rows);print(rows)
