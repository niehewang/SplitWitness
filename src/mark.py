"""Rank-preserving LoRA license marks. Factors in this module include scaling."""
import numpy as np
from scipy.special import betainc
from scipy.stats import binom
from math import sqrt

def compact(b,a):
    q,l=np.linalg.qr(np.asarray(b,dtype=np.float64),mode='reduced')
    w,h=np.linalg.qr(np.asarray(a,dtype=np.float64).T,mode='reduced')
    u,s,v=np.linalg.svd(l@h.T,full_matrices=False)
    if not s[0]>0:raise ValueError('empty update')
    keep=s>s[0]*1e-10
    u=q@u[:,keep];v=v[keep]@w.T
    # Pin signs to the largest absolute component for repeatability.
    sg=np.sign(u[np.abs(u).argmax(0),np.arange(u.shape[1])])
    return u*sg,s[keep],v*sg[:,None]

def residual(x,v):
    return x-(x@v.T)@v

def key(v,seed):
    k=residual(np.random.default_rng(seed).standard_normal(v.shape),v)
    return k/np.linalg.norm(k)

def issue(svd,seed,strength):
    u,s,v=svd
    return u,s[:,None]*v+strength*np.linalg.norm(s)*key(v,seed)

def cap(z,d):
    # Uniform direction in R^d. Survival of its first coordinate.
    z=np.clip(z,-1,1)
    a=.5*betainc(.5*(d-1),.5,np.maximum(0.,1.-z*z))
    return np.where(z>=0,a,1.-a)

def measure(svd,sus,keys):
    u,s,v=svd
    b,a=sus
    x=residual((u.T@b)@a,v)
    mag=np.linalg.norm(x)
    if mag<=1e-8*np.linalg.norm(s):return np.ones(len(keys)),np.zeros(len(keys))
    z=keys.reshape(len(keys),-1)@(x/mag).ravel()
    return cap(z,v.size-len(s)**2),z

def band(n,alpha=.01):
    tau=np.array([alpha/n/8,0.001,0.005,0.02,0.05,0.10,0.20,0.40])
    return tau,binom.isf(alpha/len(tau),n,tau).astype(int)

def lower(p,alpha=.01):
    tau,q=band(p.shape[-1],alpha)
    return np.maximum(0,((p[...,None]<=tau).sum(axis=-2)-q).max(axis=-1))

def selftest():
    from scipy.stats import t
    from itertools import combinations
    rng=np.random.default_rng(108)
    b=rng.normal(size=(16,4));a=rng.normal(size=(4,24))
    u,s,v=compact(b,a);D=b@a
    x,y=issue((u,s,v),57,.03)
    Y=x@y
    assert np.linalg.matrix_rank(Y)==4 and np.allclose(Y@v.T,u*s)
    assert np.isclose(np.linalg.norm(Y-D)/np.linalg.norm(D),.03)
    assert np.allclose(D,(u*s)@v)
    K=np.stack([key(v,j) for j in (57,65,86)])
    p,z=measure((u,s,v),(x,y),K)
    assert p[0]<1e-20 and np.isclose(z[0],1.0)
    assert np.all(measure((u,s,v),(b,a),K)[0]==1.)
    h=rng.normal(size=(4,4))
    assert np.allclose(measure((u,s,v),(x@h,np.linalg.solve(h,y)),K)[1],z)
    for d in [3,8,80,3008]:
        grid=np.array([-.9,-.05,0.,.01,.4])
        assert np.allclose(cap(grid,d),t.sf(grid*np.sqrt((d-1)/(1-grid**2)),d-1),atol=1e-11)
    assert np.allclose(cap(np.array([-1,0,1.]),3),[1,.5,0])
    for m in [4,12,16,24,32,48,64,96]:
        tau,q=band(m)
        assert np.all(binom.sf(q,m,tau)<=.01/len(tau)+1e-13)
        assert lower(np.ones(m))==0 and lower(np.zeros(m))==m
    for i in range(5):
        for ids in combinations(range(4),i):
            v0=np.ones(4);v0[list(ids)]=0
            assert lower(v0)==i
    print('SELFTEST compact, orthogonality, rank, scale, null, re-factorization, t survival, bands, exhaustive subset checks OK',flush=True)
if __name__=='__main__':selftest()

