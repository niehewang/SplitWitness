"""Exact conditional direction resampling for nested right projections.

Fix the suspect and anchor. Independent spherical keys are obtained by
normalizing a standard Gaussian. In each disjoint row-space band the
component along X contributes one N(0,1), the perpendicular squared length
contributes an independent chi square. The same components enter all caps.
"""
from pathlib import Path
import numpy as np
from detector import loadpairs, cap, recode, isolate
from forensics import GRID, LEVEL, M
from envelope import count
from mark import compact

def bands(svd,y):
    u,s,v=svd;r=len(s)
    X,_=isolate(svd,y,0)
    _,g=isolate(svd,y,max(GRID))
    cuts=np.unique(np.minimum(GRID,len(g)))
    width=np.diff(np.r_[cuts,v.shape[1]-r])*r
    mag=np.array([np.linalg.norm(X@g[a:b].T) for a,b in zip(cuts[:-1],cuts[1:])]+[np.linalg.norm(X-(X@g.T)@g)])
    assert width.sum()==r*(v.shape[1]-r) and (width>1).all()
    assert np.isclose(mag@mag,np.linalg.norm(X)**2,rtol=1.e-8,atol=1.e-15)
    return width,mag,np.linalg.norm(s)

def tails(x):
    return np.cumsum(x[...,::-1],axis=-1)[...,::-1]

def probabilities(width,mag,scale,z,orth2):
    dims=tails(width)
    xnorm=np.sqrt(tails(mag**2))
    knorm=np.sqrt(tails(z**2+orth2))
    active=xnorm>scale*1.e-8
    c=tails(mag*z)/(knorm*np.where(active,xnorm,1.))
    return np.where(active,cap(c,dims),1.)

def law(rng,B,inputs):
    p=[]
    for width,mag,scale in inputs:
        z=rng.standard_normal((B,M,len(width)))
        rest=rng.chisquare(width-1,size=z.shape)
        pp=probabilities(width,mag,scale,z,rest)
        p.append(np.stack((pp[...,0],pp.min(axis=-1)),axis=0))
    one,best=np.stack(p,axis=-1)
    a=LEVEL/M
    fixed=count(one,a)
    corrected=count(np.minimum(len(GRID)*best,1.),a)
    naive=count(best,a)
    return dict(one=fixed,unadjusted=naive,scan=corrected,min_p=best.min(axis=(-1,-2)))

def check(seed,folder,ids,path,B=256):
    clean,bg=[loadpairs(folder/f'weights_{i}.npz') for i in [seed,ids]]
    svd=[compact(*q) for q in clean]
    data={}
    for name,inputs in [('background',bg),('rounded',[recode(y,bits=8) for y in bg])]:
        obj=[bands(s,y) for s,y in zip(svd,inputs)]
        rng=np.random.default_rng([845193,seed,int(name=='rounded')])
        res=law(rng,B,obj)
        data.update({name+'_'+k:x for k,x in res.items()})
    with path.open('xb') as f:np.savez_compressed(f,**data)
    return {k:int((v>0).any(-1).sum()) for k,v in data.items() if v.ndim==2}

