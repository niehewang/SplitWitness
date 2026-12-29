"""Predeclared gallery scoring and simultaneous-bound auditing."""
import numpy as np
from envelope import count

def top(scores,truth):
    mx=scores.max(axis=-1,keepdims=True)
    ties=np.abs(scores-mx)<=1.e-10+1.e-10*abs(mx)
    return np.sum(ties&truth,axis=-1)/ties.sum(axis=-1)

def evaluate(data,alpha=.01):
    p=np.array(data['p']); mask=data['mask'].astype(bool)
    k=mask.sum(-1);t=k>0
    c,m,n=p.shape
    assert p.shape==mask.shape and (m,n)==(32,16)
    assert np.isfinite(p).all() and np.array_equal(count(p,alpha/m),data['L'])
    L=data['L']; violations=count(np.where(mask,1.,p),alpha/m)
    hits=(L>0)&t
    out={'contributors':t.sum(-1),'k':k.sum(-1),
         'any':hits.any(-1),'all':np.all((~t)|hits,-1)&t.any(-1),
         'wrong':((L>0)&~t).any(-1),'over':(L>k).any(-1),
         'subset':(violations>0).any(-1),'excess':violations.max(-1),
         'reject':(L==0).all(-1),'responders':(L>0).sum(-1)}
    assert np.all(out['wrong']<=out['over']) and np.all(out['over']<=out['subset'])
    for name,v in data.items():
        if name.startswith('rank_'):
            assert np.isfinite(v).all()
            out[name]=top(v,t)
        elif name in ['L','Lbon','L8','L4','Lfixed']:
            for j,x in enumerate(v.swapaxes(0,1) if v.ndim==3 else [v]):
                tag=name+('_'+str(j) if v.ndim==3 else '')
                out[tag]=(x*t).sum(-1)
                out['hit_'+tag]=((x>0)&t).sum(-1)
    return out

