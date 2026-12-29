"""Blind rejection of low-rank interference from the orthogonal output channel."""
import numpy as np
from mark import compact,residual,cap,key,issue

def isolate(svd,pair,k=None,rtol=1e-6):
    u,s,v=svd
    b,a=pair
    ub=u.T@b
    rv=residual(a,v)
    target=ub@rv
    if k==0:return target, v[:0]
    comp=b-u@ub
    if k is None:k=len(s)
    # Factor-only SVD: the leakage-free channel is comp @ rv.
    if np.linalg.norm(comp)<1e-11*np.linalg.norm(b) or np.linalg.norm(rv)<1e-11*np.linalg.norm(a):return target,v[:0]
    _,rb=np.linalg.qr(comp,mode='reduced')
    w,ra=np.linalg.qr(rv.T,mode='reduced')
    _,e,vt=np.linalg.svd(rb@ra.T,full_matrices=False)
    q=min(k,int((e>rtol*np.linalg.norm(s)).sum()),v.shape[1]-len(s)-1)
    nuisance=vt[:q]@w.T
    return residual(target,nuisance),nuisance

def readout(svd,pair,keys,k=None):
    u,s,v=svd
    x,g=isolate(svd,pair,k)
    m=np.linalg.norm(x)
    if m<1.e-8*np.linalg.norm(s):return np.ones(len(keys)),np.zeros(len(keys)),len(g)
    # Conditional on the unmarked evidence the direction of each secret
    # projected onto the fitted complement remains uniform in that complement.
    dot=keys.reshape(len(keys),-1)@(x.ravel()/m)
    norm=np.sqrt(np.maximum(1.e-16,1.-np.square(keys@g.T).sum((1,2))))
    cosine=dot/norm
    return cap(cosine,len(s)*(v.shape[1]-len(s)-len(g))),cosine,len(g)

def selfcheck():
    from mark import selftest
    selftest()
    gen=np.random.default_rng(987)
    for rank,other in [(2,1),(3,3),(4,6)]:
        b=gen.normal(size=(24,rank));a=gen.normal(size=(rank,50))
        h=gen.normal(size=(24,other));f=gen.normal(size=(other,50))
        u,s,v=svd=compact(b,a)
        C=np.stack([key(v,j) for j in (6,34,776)])
        x,y=issue(svd,6,.03)
        bb=np.c_[x,h];aa=np.r_[.002*y,.998*f]
        Y=bb@aa
        t,g=isolate(svd,(bb,aa),other)
        G=(np.eye(len(u))-u@u.T)@Y@(np.eye(v.shape[1])-v.T@v)
        R=np.linalg.svd(G,full_matrices=False)[2][:other]
        P=np.eye(v.shape[1])-v.T@v-R.T@R
        assert np.allclose(t,u.T@Y@P,atol=1e-10)
        assert np.allclose(g.T@g,R.T@R)
        p,z,k=readout(svd,(bb,aa),C,other)
        assert np.isclose(z[0],1.) and k==other
        assert np.all(readout(svd,(h,f),C,other)[0]==1)
        assert np.linalg.norm(isolate(svd,(bb,aa),0)[0]-t)>1.e-4
        assert np.allclose(readout(svd,(x,y),C)[1][0],1)
        H=gen.normal(size=(bb.shape[1],)*2)
        assert np.allclose(z,readout(svd,(bb@H,np.linalg.solve(H,aa)),C,other)[1])
    print('ORTHOGONAL CHANNEL fully expanded SVD, controls, rotations, rank cases OK')
if __name__=='__main__':selfcheck()

