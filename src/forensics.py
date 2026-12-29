"""Licensed LoRA experiments. Results are case vectors, not pre-averaged tables.
Use the same clean anchor, candidate family, and suspect for every comparison.
"""
from pathlib import Path
import numpy as np
import json, time, sys, gc
from detector import loadpairs, scan, compact, combine, recode, quant
from mark import key, lower
from envelope import count
import projections,rivals,signedls,witness
GRID=(0,3,4,6,7,8,11,16)
M=32
LEVEL=.01

class Gallery:
    def __init__(self,D,sd,eps=.10,M=M):
        self.sd=sd;self.M=M;self.D=D;self.eps=eps
        # Shuffle gallery order. The registered copy used for utility has stream 0.
        self.streams=np.random.default_rng([602281,sd]).permutation(M)
        self.uid=int(np.argwhere(self.streams==0)[0,0])
        self.sv=[compact(*d) for d in D]
        self.codes=[];self.refs=[[] for _ in range(M)]
        for j,(u,s,v) in enumerate(self.sv):
            keys=np.stack([key(v,sd*1000+j if i==0 else [723420,int(i),sd,j]) for i in self.streams])
            self.codes.append(keys)
            for H,ref in zip(keys,self.refs):
                ref.append((u,s[:,None]*v+eps*np.linalg.norm(s)*H))
        self.T=self.refs[self.uid]
    def prepare(self):
        self.P=projections.prepare(self.refs,self.D,3551+self.sd)
        self.R=rivals.prepare(self.refs,self.D,3551+self.sd)
        self.SL=signedls.Registry(self.sv,self.codes,self.eps)
        self.W=witness.prepare(self.refs,self.D)
    def read(self,S,dense=False):
        arr=[scan(svd,y,K,grid=GRID,dense=dense) for svd,y,K in zip(self.sv,S,self.codes)]
        assert len(arr)==len(self.D)
        p,z,pp,zz=[np.stack(a,axis=-1) for a in zip(*arr)]
        assert np.isfinite(z).all() and np.isfinite(p).all()
        assert np.allclose(p,np.minimum(1,len(GRID)*pp.min(0)),atol=1e-250)
        L=count(p,LEVEL/self.M)
        fixed=count(pp,LEVEL/self.M)
        base=(p<=LEVEL/(self.M*len(self.D))).sum(-1)
        four=count(np.minimum(1,4*pp[[0,2,5,7]].min(0)),LEVEL/self.M)
        return dict(p=p,z=z,local=pp,raw_z=zz[0],L=L,Lfixed=fixed,L4=four,Lbon=base,L8=lower(p,LEVEL/self.M))
    def score(self,S):
        t=time.perf_counter()
        out=self.read(S)
        elapsed=[time.perf_counter()-t]
        t=time.perf_counter()
        scores=self.R.score(S);elapsed.append(time.perf_counter()-t)
        t=time.perf_counter()
        scores.update(self.P.score(S));elapsed.append(time.perf_counter()-t)
        t=time.perf_counter()
        scores.update(self.SL.score(S));elapsed.append(time.perf_counter()-t)
        t=time.perf_counter()
        scores.update(self.W.score(S));elapsed.append(time.perf_counter()-t)
        # Rank first by count, then by total positive directional score.
        # Bounded tie breaker (one unit of count always dominates).
        w=np.maximum(0,out['z']).sum(-1)
        scores['sw']=out['L']+.5*w/(1+w)
        scores['sw_score']=w
        scores['sw_count']=out['L']
        # Extreme one-sided tails can underflow; use the raw standardized score for ranking.
        scores['no_cancel']=np.maximum(0,out['raw_z']).sum(-1)
        assert all(np.isfinite(v).all() and v.shape==(self.M,) for v in scores.values())
        out.update({('rank_'+k):v for k,v in scores.items()})
        out['times']=elapsed
        return out

def case_stream(G,H,J,tuned):
    n=len(G.D);full=list(range(n));M=G.M;T=G.T
    rng=np.random.default_rng([10427,G.sd])
    order=rng.permutation(n).tolist()
    def mixed(a,bits=0,rank=None,sel=full,bg=None):
        if bg is None:bg=H
        ans=[]
        for j,(x,y) in enumerate(zip(T,bg)):
            b=a if j in sel else 0.
            z=combine([(b,x),(1-b,y)]) if b else y
            ans.append(recode(z,bits,rank))
        return ans
    def case(name,Y,sel=full):
        return name,Y,{G.uid:sel} if len(sel) else {}
    yield case('clean',G.D,[])
    yield case('other',H,[])
    unknown=[]
    for j,(u,s,v) in enumerate(G.sv):
        unknown.append((u,s[:,None]*v+G.eps*np.linalg.norm(s)*key(v,[7361,G.sd,j])))
    yield case('unregistered',unknown,[])
    yield case('pure',T)
    yield case('pure_f8',mixed(1,8))
    yield case('pure_f4',mixed(1,4))
    yield case('pure_r4',mixed(1,rank=4))
    yield case('tuned',tuned)
    for x in [.005,.02,.05,.10,.25,.50]:
        ident=f'{round(x*1000):03d}'
        yield case('f8_'+ident,mixed(x,8))
        yield case('r8_'+ident,mixed(x,rank=8))
    for b in [0,4,6]:
        yield case('bits_'+str(b),mixed(.10,b))
    for k in [4,6,10,12,14,16]:
        yield case('rank_'+str(k),mixed(.10,rank=k))
    for k in [1,2,4,8,12]:
        yield case('support_'+str(k),mixed(.10,8,sel=order[:k]),order[:k])
    # Deliberate block concentration and interpolation of two independently fitted backgrounds.
    block=sorted([4*(G.sd%4)+j for j in range(4)])
    yield case('block',mixed(.10,8,sel=block),block)
    bg=[combine([(.5,h),(.5,j)]) for h,j in zip(H,J)]
    yield case('double',mixed(.10,8,bg=bg))
    # Same underlying adapter, unseen recipient, not a different task.
    yield case('sibling',mixed(.10,8,bg=unknown))
    yield case('sibling_null',mixed(0,8,bg=unknown),[])
    # A model owner who can restore the private clean right space.
    restored=[(b,(a@v.T)@v) for (b,a),(_,s,v) in zip(T,G.sv)]
    yield case('clean_restore',restored,[])
    # Selection by adversarially weakest directional evidence under truncation.
    raw=mixed(.25,rank=8)
    hard=np.argsort(G.read(raw)['z'][G.uid],kind='stable')[:4].tolist()
    yield case('selective',mixed(.25,rank=8,sel=hard),hard)
    yield case('rand_four',mixed(.25,rank=8,sel=order[:4]),order[:4])
    # Matrix-wise mosaics and averaged coalitions, same clean anchor.
    for t in [2,4,8]:
        ids=[(G.uid+i)%M for i in range(t)]
        support={k:order[i::t] for i,k in enumerate(ids)}
        snow=[None]*n
        for k,locs in support.items():
            for j in locs:snow[j]=recode(G.refs[k][j],8)
        yield f'mosaic_{t}',snow,support
        average=[recode(combine([(1./t,G.refs[k][j]) for k in ids]),8) for j in range(n)]
        yield f'coalition_{t}',average,{k:full for k in ids}

def encode(G,Y,support):
    o=G.score(Y)
    mask=np.zeros((G.M,len(G.D)),dtype=np.uint8)
    for u,slots in support.items():mask[u,slots]=1
    o['mask']=mask
    return o

def compute(sfolder,sd,background,extra,output,eps=.10):
    D,H,J=[loadpairs(sfolder/f'weights_{i}.npz') for i in [sd,background,extra]]
    tuned=loadpairs(sfolder/f'tuned_{sd}.npz')
    t=time.perf_counter()
    G=Gallery(D,sd,eps)
    G.prepare()
    prep=time.perf_counter()-t
    names=[];rows=[]
    for name,S,support in case_stream(G,H,J,tuned):
        if eps!=.10 and name not in ['f8_100','support_4','r8_100','pure','r8_250','pure_f4','bits_4','pure_r4']:continue
        names.append(name);rows.append(encode(G,S,support))
    assert len(set(names))==len(names) and len(names)==(47 if eps==.10 else 8),names
    arrays={k:np.stack([row[k] for row in rows]) for k in rows[0]}
    np.savez_compressed(output,names=names,sd=sd,streams=G.streams,prep=prep,**arrays)
    return len(names),time.perf_counter()-t
def execute(where):
    cfg=json.loads((where/'files.json').read_text())
    source=where.parent/cfg['training']
    todo=json.loads((source/'plan.json').read_text())['tasks']
    results=[]
    for c in todo:
        sfolder=source/(c['dataset']+'_'+c['model']);seeds=c['seeds']
        for i,sd in enumerate(seeds):
            for eps in (.1,.03):
                n,sec=compute(sfolder,sd,seeds[(i+1)%4],seeds[(i+2)%4],where/f'{sd}_{int(eps*100)}.npz',eps)
                print(time.strftime('%H:%M:%S'),sfolder.name,sd,eps,n,sec,flush=True)
                results.append(dict(cell=sfolder.name,seed=sd,strength=eps,cases=n,seconds=sec))
                gc.collect()
    return results

