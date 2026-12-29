"""PPMoE v1, Sec. IV-D.1, eqs. (14)-(15), weight decoding only.
One column per issued copy. Slots are represented by its difference from
the shared clean anchor. Aligned weights; no routing or codeword decoder.
"""
import numpy as np
from mark import residual

class Registry:
    def __init__(self,svd,keys,eps):
        self.bank=[]
        for (u,s,v),k in zip(svd,keys):
            E=eps*np.linalg.norm(s)*k.reshape(len(k),-1)
            gram=E@E.T
            self.bank.append((u,v,E,gram,np.linalg.pinv(gram,hermitian=True,rcond=1.e-12)))
        self.inverse=np.linalg.pinv(sum(row[3] for row in self.bank),hermitian=True,rcond=1.e-12)
    def score(self,suspect):
        col=[];beta=[]
        for (u,v,E,g,inv),(b,a) in zip(self.bank,suspect):
            # E annihilates the clean row space; project to remove roundoff.
            z=E@residual((u.T@b)@a,v).ravel()
            col.append(z);beta.append(inv@z)
        allcoef=self.inverse@np.sum(col,axis=0)
        b=np.stack(beta,axis=0)
        return {'slot_ls':allcoef,'local_ls':b.mean(axis=0),
                'sparse_ls':np.sort(b,axis=0)[-4:].mean(axis=0)}

