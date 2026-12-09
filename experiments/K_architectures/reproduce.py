"""Selected full same-host training reproductions, counted separately."""
import importlib.util,json,shutil
import k

def run():
 dst=k.ROOT/'reproduction';dst.mkdir(exist_ok=True);shutil.copyfile(k.ROOT/'k.py',dst/'k.py')
 for name in ('train','val'):shutil.copyfile(k.ROOT/f'data_{name}.npz',dst/f'data_{name}.npz')
 spec=importlib.util.spec_from_file_location('reproduction_k',dst/'k.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);out=[]
 for mode in ('stick','max1','max2','delta'):
  old=json.loads((k.ROOT/'runs'/f'{mode}_17'/'result.json').read_text());new=m.train(mode,17);assert old['history']==new['history'] and old['weights']==new['weights'] and old['best_epoch']==new['best_epoch'];out.append(dict(mode=mode,seed=17,history_exact=True,weights_byte_identical=True,sha256=new['weights'],epochs=18))
 k.save(k.ROOT/'K5_reproduction.json',out);print('reproduced',len(out))
if __name__=='__main__':run()
