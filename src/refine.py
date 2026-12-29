"""Independent keys for a secondary, post-primary test. No changes to the main protocol."""
from pathlib import Path
import numpy as np,json,time
from detector import scan,compact,combine,recode,loadpairs,cap
from extract import isolate
from mark import key,residual
from envelope import count,envelope
from forensics import GRID,LEVEL,M
N=16
A=LEVEL/M
def adaptive(svd,Y,K):
    u,s,v=svd
    X,_=isolate(svd,Y,0)
    _,g=isolate(svd,Y,16)
    cuts=sorted(set(min(i,len(g)) for i in GRID))
    mag=np.linalg.norm(s)
    valid=sum(int(np.linalg.norm(residual(X,g[:q]))>1.e-8*mag) for q in cuts)
    p,z,pp,_=scan(svd,Y,K,grid=GRID)
    eff=np.minimum(1.,max(valid,1)*pp.min(0))
    if valid==0 or not len(g):return p,eff,eff,valid
    # Right spectral shrinkage with a key-independent scale.
    b,a=Y
    lam=np.sum((residual(b.T,u.T).T@(a@g.T))**2,axis=0)
    weights=lam/(lam+lam.min())
    W=X-((X@g.T)*weights)@g
    w=np.linalg.norm(W)
    soft=cap(K.reshape(M,-1)@(W.ravel()/w),v.size-len(s)**2) if w>1e-8*mag else np.ones(M)
    return p,eff,np.minimum(1.,(valid+1)*np.minimum(pp.min(0),soft)),valid

def mixed_count(p):
    # Spend 80 percent on the first crossing, reserving 20 percent for the balanced family.
    first=-np.expm1(np.log1p(-.8*A)/N)
    t=np.maximum(first,envelope(N,.2*A))
    return np.maximum(0,(np.arange(1,N+1)-np.searchsorted(t,np.sort(p,axis=-1))).max(-1))
def cases(T,H,order):
    def mix(lam,top,active=None):
        return [recode(combine([(lam,t),(1-lam,h)]) if active is None or i in active else h,
                       bits=8 if top is None else 0,top=top) for i,(t,h) in enumerate(zip(T,H))]
    full=list(range(N))
    yield 'blank',H,[]
    yield 'blank_f8',mix(0,None),[]
    yield 'f8_100',mix(.1,None),full
    yield 'support_4',mix(.1,None,order[:4]),order[:4]
    for x in [.02,.035,.05,.075,.10,.25]:
        yield f'r8_{int(round(x*1000)):03d}',mix(x,8),full
    for k in [4,6,10]:yield 'rank_'+str(k),mix(.1,k),full
    yield 'weak_four',mix(.1,8,order[:4]),order[:4]
    yield 'pure_f4',[recode(y,4) for y in T],full
def row(S,K,T,H,uid,order):
    out=[]
    for name,Y,sel in cases(T,H,order):
        rec=[adaptive(s,y,k) for s,y,k in zip(S,Y,K)]
        p=np.stack([np.stack(a,axis=-1) for a in list(zip(*rec))[:3]])
        mask=np.zeros((M,N),bool);mask[uid,sel]=True
        assert np.all(p[1]<=p[0])
        full=np.concatenate((count(p,A),mixed_count(p),np.sum(p<=A/N,axis=-1)))
        negative=np.where(mask,1.,p)
        vio=np.concatenate((count(negative,A),mixed_count(negative),np.sum(negative<=A/N,axis=-1)))
        out.append(dict(name=name,mask=mask,p=p,L=full,violation=vio,valid=np.array([a[-1] for a in rec])))
    return {k:np.stack([r[k] for r in out]) for k in out[0]}
def execute(where):
    source=where.parent/json.loads((where/'files.json').read_bytes())['training']
    log=[]
    for c in json.loads((source/'plan.json').read_bytes())['tasks']:
        folder=source/(c['dataset']+'_'+c['model'])
        for i,sd in enumerate(c['seeds']):
            D,H=[loadpairs(folder/f'weights_{j}.npz') for j in (sd,c['seeds'][(i+1)%4])]
            S=[compact(*d) for d in D]
            for rep in range(3):
                rng=np.random.default_rng([301401,sd,rep]);uid=int(rng.integers(M))
                K=[np.stack([key(v,[431011,sd,rep,j,m]) for m in range(M)]) for j,(_,_,v) in enumerate(S)]
                T=[(u,s[:,None]*v+.1*np.linalg.norm(s)*k[uid]) for (u,s,v),k in zip(S,K)]
                d=row(S,K,T,H,uid,rng.permutation(N))
                with (where/f'{sd}_{rep}.npz').open('xb') as f:np.savez_compressed(f,**d,uid=uid)
                log.append(dict(sd=sd,rep=rep,cases=len(d['name'])))
            print(time.strftime('%X'),sd,'complete',flush=True)
    return log

