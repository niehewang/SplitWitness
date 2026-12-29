"""Additional fixed simulations and high-precision dense export controls."""
from pathlib import Path
import numpy as np
import json,time,gc
import nullcheck,angles,power
from forensics import Gallery
from detector import loadpairs,quant

def bf(x):
    # finite binary32 -> bfloat16 round-to-nearest-even with exact reconstruction
    data=np.asarray(x,dtype=np.float32).view(np.uint32)
    rounded=(data+np.uint32(32767)+((data>>16)&np.uint32(1)))&np.uint32(0xffff0000)
    return rounded.view(np.float32).astype(np.float64)

def matrices(model):
    import safetensors
    base=Path('data/models')/model
    last=json.loads((base/'config.json').read_bytes())['num_hidden_layers']
    if model.startswith('bge'):
        prefix='encoder.layer.'
        names=['attention.self.query','attention.self.value','attention.output.dense','output.dense']
    else:
        prefix='model.layers.'
        names=['self_attn.q_proj','self_attn.k_proj','self_attn.v_proj','self_attn.o_proj']
    with safetensors.safe_open(str(base/'model.safetensors'),framework='pt',device='cpu') as f:
        for i in range(last-4,last):
            for name in names:
                W=f.get_tensor(f'{prefix}{i}.{name}.weight')
                yield bf(W.float().numpy())

def export_update(base,D,mode):
    if mode=='direct8':return quant(D,8)
    W=base+D
    if mode=='fp32':return W.astype('f').astype(float)-base
    if mode=='bf16':return bf(W)-base
    if mode=='int8':return quant(W,8)-base
    raise ValueError(mode)

def dense(seed,folder,bg,W,path):
    clean,H=[loadpairs(folder/f'weights_{i}.npz') for i in (seed,bg)]
    G=Gallery(clean,seed)
    assert len(W)==len(G.T)==16
    def combine(j,a):
        b,t=G.T[j];h,x=H[j]
        return a*(b@t)+(1-a)*(h@x)
    modes=[(1.,'bf16'),(.10,'fp32'),(.10,'bf16'),(.10,'int8'),(.10,'direct8'),(0.,'int8')]
    rows=[]
    for a,mode in modes:
        ys=[];ratios=[]
        for j,w in enumerate(W):
            d=combine(j,a)
            assert w.shape==d.shape
            y=export_update(w,d,mode)
            ys.append(y)
            ratios.append(np.linalg.norm(y-d)/np.linalg.norm(d))
        s=time.perf_counter()
        out=G.read(ys,dense=True)
        out['seconds']=time.perf_counter()-s
        out['relative_noise']=ratios
        rows.append(out)
    arrays={k:np.stack([z[k] for z in rows]) for k in rows[0]}
    with path.open('xb') as f:np.savez_compressed(f,names=[f'{mode}_{int(100*a)}' for a,mode in modes],uid=G.uid,**arrays)
    return dict(seed=seed,seconds=float(sum(arrays['seconds'])),target=arrays['L'][:,G.uid].tolist())

def execute(where):
    source=where.parent/json.loads((where/'files.json').read_text())['training']
    plan=json.loads((source/'plan.json').read_bytes())['tasks']
    report={'angles':angles.run(where/'angles.npz'),'null':{},'dense':[]}
    with np.load(where/'angles.npz') as a:
        delta,active=a['delta'],a['q_effective']
        pred=power.single_power(delta,angles.MU,angles.RANK,angles.D,active,
                                angles.ALPHA/len(angles.GRID),floor=angles.FLOOR,report=True)
        base=power.single_power(delta[...,0],angles.MU,angles.RANK,angles.D,active[...,0],
                                angles.ALPHA,floor=angles.FLOOR)
        measured=np.mean(a['local_p']<=angles.ALPHA/len(angles.GRID),axis=-2)
        assert pred.power.shape==measured.shape
        assert (a['power_floor']<=pred.power[...,5]+1.e-9).all()
        with (where/'power.npz').open('xb') as f:
            np.savez_compressed(f,**pred._asdict(),fixed0=base,observed=measured)
        report['power']=dict(gap=float(pred.refine_gap.max()),
                calibrated_mae=float(np.abs(pred.power-measured).mean()),
                lower_gap=float((a['rate_scan']-pred.power.max(axis=-1)).mean()),
                base_mae=float(np.abs(base-a['rate_q0']).mean()))
    print(time.strftime('%X'),'angles complete',flush=True)
    for c in plan:
        f=source/(c['dataset']+'_'+c['model'])
        for i,seed in enumerate(c['seeds']):
            bg=c['seeds'][(i+1)%4]
            report['null'][seed]=nullcheck.check(seed,f,bg,where/f'blank_{seed}.npz')
        print(time.strftime('%X'),'null',f.name,flush=True)
    previous=None
    for c in plan:
        f=source/(c['dataset']+'_'+c['model'])
        if previous!=c['model']:
            W=list(matrices(c['model']));previous=c['model']
        seed=c['seeds'][0]
        z=dense(seed,f,c['seeds'][1],W,where/f'export_{seed}.npz')
        report['dense'].append(z)
        print(time.strftime('%X'),'export',f.name,z['seconds'],flush=True)
        gc.collect()
    return report

