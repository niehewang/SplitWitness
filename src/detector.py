import numpy as np
from mark import compact, key, issue, cap, residual
from envelope import count
from extract import isolate
def loadpairs(path):
    with np.load(path) as f:
        return [(f[str(j)+'B'].astype(float),f[str(j)+'A'].astype(float)) for j in range(sum(k.endswith('B') for k in f))]

def combine(items):
    return np.concatenate([b for t,(b,a) in items],axis=1),np.concatenate([t*a for t,(b,a) in items],axis=0)

def quant(x,bits):
    level=2**(bits-1)-1
    unit=np.maximum(abs(x).max(1,keepdims=True),1e-30)/level
    return np.rint(x/unit)*unit

def recode(pair,bits=0,top=None):
    u,s,v=compact(*pair)
    s=s[:top]**.5;b=u[:,:top]*s;a=s[:,None]*v[:top]
    if bits:return quant(b,bits),quant(a,bits)
    return b,a

def scan(svd,pair,keys,grid=None,dense=False):
    # No information from the codes enters the projector construction.
    u,s,v=svd;r=len(s)
    if grid is None:grid=[0,r//2,r,2*r]
    if dense:
        Y=pair
        X=residual(u.T@Y,v)
        L=residual(Y-u@(u.T@Y),v)
        _,e,g=np.linalg.svd(L,full_matrices=False)
        g=g[:min(max(grid),int((e>1e-6*np.linalg.norm(s)).sum()))]
    else:
        X,_=isolate(svd,pair,0)
        _,g=isolate(svd,pair,max(grid))
    base=keys.reshape(len(keys),-1)
    p=[];score=[]
    kg=np.square(keys@g.T).sum(1).cumsum(1)
    for q in grid:
        q=min(q,len(g))
        x=residual(X,g[:q]) if q else X
        mag=np.linalg.norm(x)
        if mag<=1.e-8*np.linalg.norm(s):
            p.append(np.ones(len(keys)));score.append(np.zeros(len(keys)));continue
        norm=np.sqrt(np.maximum(1e-15,1.-kg[:,q-1])) if q else 1.
        cos=(base@(x.ravel()/mag))/norm
        dim=r*(v.shape[1]-r-q)
        score.append(cos*np.sqrt(dim));p.append(cap(cos,dim))
    p=np.stack(p);score=np.stack(score)
    return np.minimum(1.,len(grid)*p.min(axis=0)),score.max(axis=0),p,score

def diagnostic():
    from extract import readout
    gen=np.random.default_rng(33887)
    for r in (4,8):
        b=gen.normal(size=(68,r));a=gen.normal(size=(r,96))
        h=gen.normal(size=(68,r));f=gen.normal(size=(r,96))
        u,s,v=svd=compact(b,a)
        K=np.stack([key(v,i) for i in range(8)])
        signal=issue(svd,3,.03)
        mixture=combine([(.01,signal),(.99,(h,f))])
        proxy=recode(mixture)
        Y=mixture[0]@mixture[1]
        assert np.allclose(proxy[0]@proxy[1],Y)
        p,z,pp,zz=scan(svd,proxy,K)
        assert p[3]<1.e-20 and z.argmax()==3
        assert np.allclose(scan(svd,Y,K,dense=True)[1],z,atol=1e-7)
        for i,j in enumerate([0,r//2,r,2*r]):
            assert np.allclose(readout(svd,proxy,K,j)[0],pp[i],atol=1.e-8)
        assert np.all(scan(svd,(b,a),K)[0]==1.)
        assert np.all(quant(np.zeros_like(a),8)==0)
        assert count(np.ones((4,16)),.01).sum()==0
        assert np.all(count(np.zeros((4,16)),.01)==16)
    print('SCAN tests passed: direct SVD, re-factor, nuisance caps, tie and decision extrema.')
if __name__=='__main__':diagnostic()
