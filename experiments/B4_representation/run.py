import hashlib, importlib.util, json, platform, sys, tempfile, zipfile
from pathlib import Path
import numpy as np
import torch, sklearn
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=Path(__file__).parent
EXPECTED='dbab89ddfa222e5da147efc29e1817a1b0f1a20e6019d3e97b9d349015e72422'

def main(archive):
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==EXPECTED
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)/'B3_cnn_optimization'; root.mkdir()
        with zipfile.ZipFile(archive) as z:
            for name in z.namelist():
                assert Path(name).parent.name==root.name and len(Path(name).parts)==2
                (root/Path(name).name).write_bytes(z.read(name))
        spec=importlib.util.spec_from_file_location('b3',root/'run.py')
        b3=importlib.util.module_from_spec(spec); spec.loader.exec_module(b3)
        prior=json.loads((root/'results.json').read_text())
        tr,va,te=(np.array(prior['split'][k]) for k in ('train','validation','test'))
        X,y=load_digits(return_X_y=True); x=torch.tensor(X.reshape(-1,1,8,8)/16,dtype=torch.float32); t=torch.tensor(y)
        assert len(set(tr)|set(va)|set(te))==len(y)==len(tr)+len(va)+len(te)
        rows=[]
        for pad,d in b3.ARMS:
            for seed in b3.SEEDS:
                key=f'{pad}_{d}_{seed}'; m=b3.Net(pad,d)
                m.load_state_dict(torch.load(root/f'{key}.pt',weights_only=True,map_location='cpu')); m.eval()
                with torch.no_grad():
                    def features(v):
                        p=[[],[],[]]
                        for b in v.split(128):
                            for i,layer in enumerate(m.features):
                                b=layer(b)
                                if i%3==2: p[i//3].append(torch.cat([b.mean((-2,-1)),b.amax((-2,-1))],1))
                        return [torch.cat(a) for a in p]
                    def acc(z,labels): return float((z.argmax(1)==labels).float().mean())
                    def ce(z,labels): return float(torch.nn.functional.cross_entropy(z,labels))
                    a,b,c=(features(x[idx]) for idx in (tr,va,te))
                    assert torch.allclose(m.head(c[-1]),m(x[te]),atol=1e-5,rtol=1e-5)
                    groups={'shift1':[b3.shift(x[te],i,j) for i,j in b3.D1], 'shift2':[b3.shift(x[te],i,j) for i,j in b3.D2], 'cyclic1':[torch.roll(x[te],(i,j),(-2,-1)) for i,j in b3.D1]}
                    shifted={k:[features(v) for v in vs] for k,vs in groups.items()}
                    old=next(r for r in prior['runs'] if (r['pad'],r['dilation'],r['seed'])==(pad,d,seed))
                    assert int((m.head(c[-1]).argmax(1)==t[te]).sum())==old['test']['clean']['correct'][0]
                    for k,fs in shifted.items():
                        assert [int((m.head(f[-1]).argmax(1)==t[te]).sum()) for f in fs]==old['test']['circular1' if k=='cyclic1' else k]['correct']
                    layers=[]
                    for l in range(3):
                        cent=torch.stack([a[l][t[tr]==k].mean(0) for k in range(10)])
                        def probe(f): return float((torch.cdist(f,cent).argmin(1)==t[te]).float().mean())
                        layers.append(dict(layer=l+1,dimensions=c[l].shape[1],centroid_clean=probe(c[l]),centroid_shift2=float(np.mean([probe(f[l]) for f in shifted['shift2']])),drift={k:float(np.mean([float(((f[l]-c[l]).norm(dim=1)/c[l].norm(dim=1).clamp_min(1e-8)).mean()) for f in fs])) for k,fs in shifted.items()}))
                    def mask(f,ids):
                        z=f.clone(); z[:,list(ids)+[i+40 for i in ids]]=0; return z
                    baseval=ce(m.head(b[-1]),t[va]); effects=[ce(m.head(mask(b[-1],[i])),t[va])-baseval for i in range(40)]
                    rank=np.argsort(effects,kind='stable'); rng=np.random.default_rng(seed)
                    masks={'top8':[rank[-8:].tolist()],'bottom8':[rank[:8].tolist()],'random8':[rng.choice(40,8,replace=False).tolist() for _ in range(10)],'none':[[]]}
                    def evaluate(ids): return [acc(m.head(mask(c[-1],ids)),t[te]),float(np.mean([acc(m.head(mask(f[-1],ids)),t[te]) for f in shifted['shift2']]))]
                    ablation={k:dict(channels=v,scores=[evaluate(ids) for ids in v]) for k,v in masks.items()}
                    row=dict(pad=pad,dilation=d,seed=seed,layers=layers,validation_channel_loss_delta=effects,ablation=ablation,replayed=True)
                    rows.append(row); (OUT/'partial.json').write_text(json.dumps(rows,indent=2)); print(key,layers[-1],ablation['top8']['scores'],flush=True)
                    if (pad,d,seed) in [('zeros',1,17),('circular',1,17)]:
                        pca=PCA(n_components=2).fit(a[-1].numpy()); coords=pca.transform(c[-1].numpy()); moved=pca.transform(shifted['shift2'][0][-1].numpy())
                        fig,ax=plt.subplots(figsize=(7,5)); sc=ax.scatter(coords[:,0],coords[:,1],c=y[te],cmap='tab10',vmin=-.5,vmax=9.5,s=15); ax.set(xlabel='PC1',ylabel='PC2',title=f'{key}: clean test embeddings (PCA fit on train)'); fig.colorbar(sc,ax=ax,ticks=range(10)); fig.tight_layout(); fig.savefig(OUT/f'{key}_pca.png',dpi=150); plt.close(fig)
                        np.savez_compressed(OUT/f'{key}_pca.npz',clean=coords,shifted=moved,labels=y[te],variance_ratio=pca.explained_variance_ratio_)
                        idx=int(te[0]); v=x[idx:idx+1]; w=torch.roll(v,(1,1),(-2,-1)); z=m.features(v)[0].numpy(); z2=m.features(w)[0].numpy(); chosen=np.argsort(z.max(axis=(1,2)))[-6:][::-1]
                        fig,axes=plt.subplots(2,7,figsize=(10,3))
                        for i,(im,feat) in enumerate([(v,z),(w,z2)]):
                            axes[i,0].imshow(im[0,0],cmap='gray',vmin=0,vmax=1); axes[i,0].set_title('Original' if i==0 else 'Cyclic +1,+1')
                            for j,ch in enumerate(chosen,1):
                                axes[i,j].imshow(feat[ch],cmap='viridis',vmin=0,vmax=max(z[ch].max(),z2[ch].max(),1e-8)); axes[i,j].set_title(f'Channel {ch}')
                        for ax in axes.flat: ax.set_axis_off()
                        fig.suptitle(f'{key}: final layer activations, digit {y[idx]}'); fig.tight_layout(); fig.savefig(OUT/f'{key}_features.png',dpi=150); plt.close(fig)
        report=dict(input_sha256=EXPECTED,environment=dict(python=platform.python_version(),torch=torch.__version__,sklearn=sklearn.__version__,numpy=np.__version__,matplotlib=matplotlib.__version__,device='CPU',threads=1),protocol='Frozen B3 models; no neural retraining; train-only nearest centroids; validation-only channel ranking; paired mean/max ablation; 10 random masks per model; descriptive reused holdout.',runs=rows)
        (OUT/'results.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__': main(Path(sys.argv[1]))
