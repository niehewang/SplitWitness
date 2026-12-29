"""Train real LoRA attention projections on a frozen Transformer prefix.
All runs read normalized JSONL in official splits. A prefix cache is discarded after use.
"""
import os, json, time, random, hashlib, sys, gc
import numpy as np
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel,AutoTokenizer
from mark import compact,issue,selftest

def log(*a): print(time.strftime('%H:%M:%S'),*a,flush=True)
def thermal(dev):
    if dev!='cuda':return
    import subprocess
    def current():
        return int(subprocess.check_output(['nvidia-smi','--id=0','--query-gpu=temperature.gpu','--format=csv,noheader,nounits']).strip())
    if current()>=83:
        log('cooling GPU before continuation')
        while current()>74:time.sleep(20)
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for s in iter(lambda:f.read(2**20),b''):h.update(s)
    return h.hexdigest()

def seed(s):
    random.seed(s);np.random.seed(s);torch.manual_seed(s)

def sample(ds,ntrain,ntest,sd,exclude=None):
    root=Path('data/text')/ds
    def read(split):
        with (root/(split+'.jsonl')).open(encoding='utf-8') as f:
            for line in f:
                obj=json.loads(line);yield obj['text'],int(obj['label'])
    def norm(t):return ' '.join(t.casefold().split())
    rng=np.random.default_rng(sd)
    tests=list(read('test'));classes=sorted(set(y for _,y in tests))
    deny={norm(x) for x,y in tests}
    def choose(seq,N,ban,removed):
        pools={};used=set()
        for i,(x,y) in enumerate(seq):
            key=norm(x)
            if not key or key in ban or key in used:continue
            used.add(key)
            if i not in removed:pools.setdefault(y,[]).append((i,x,y))
        for group in pools.values():rng.shuffle(group)
        ordered=[]
        while len(ordered)<N:
            before=len(ordered)
            for k in rng.permutation(sorted(pools)):
                if pools[k]:ordered.append(pools[k].pop())
                if len(ordered)==N:break
            if before==len(ordered):raise RuntimeError('exhausted split')
        rng.shuffle(ordered)
        return ordered
    skip={'train':set(),'test':set()}
    if exclude:
        with np.load(exclude) as saved:
            skip={k:set(map(int,saved[k])) for k in skip}
    te=choose(tests,ntest,set(),skip['test'])
    tr=choose(read('train'),ntrain,deny,skip['train'])
    assert not (set(norm(x) for _,x,y in tr)&set(norm(x) for _,x,y in te))
    assert set(y for _,_,y in te)<=set(y for _,_,y in tr)
    return tr,te

class Add(nn.Module):
    def __init__(self,base,r):
        super().__init__()
        self.base=base
        self.a=nn.Parameter(torch.empty(r,base.in_features))
        self.b=nn.Parameter(torch.zeros(base.out_features,r))
        self.reset()
    def reset(self):
        nn.init.kaiming_uniform_(self.a,a=5**.5);nn.init.zeros_(self.b)
    def forward(self,x):
        return self.base(x)+F.linear(F.linear(x,self.a.to(dtype=x.dtype)),self.b.to(dtype=x.dtype))*2
    def get(self):
        return self.b.detach().cpu().numpy().astype(float)*2,self.a.detach().cpu().numpy().astype(float)
    @torch.no_grad()
    def put(self,b,a):
        k=b.shape[1]
        assert k<=self.a.shape[0] and a.shape[0]==k
        self.b.zero_();self.a.zero_()
        self.b[:,:k].copy_(torch.as_tensor(b/2));self.a[:k].copy_(torch.as_tensor(a))

class Tail(nn.Module):
    def __init__(self,m,bge,k,r,nc):
        super().__init__();self.bge=bge;self.parts={}
        if bge:
            self.layers=m.encoder.layer[-k:]
            m.encoder.layer=m.encoder.layer[:-k]
            names=['attention.self.query','attention.self.value','attention.output.dense','output.dense']
        else:
            self.layers=m.layers[-k:];m.layers=m.layers[:-k]
            self.norm=m.norm;m.norm=nn.Identity()
            self.rot=m.rotary_emb
            names=['self_attn.q_proj','self_attn.k_proj','self_attn.v_proj','self_attn.o_proj']
        for j,block in enumerate(self.layers):
            for name in names:
                parent,attr=name.rsplit('.',1)
                root=block.get_submodule(parent)
                mod=Add(getattr(root,attr),r)
                setattr(root,attr,mod);self.parts[str(j)+'.'+name]=mod
        self.fc=nn.Linear(m.config.hidden_size,nc)
        self.eval()
    def forward(self,x,mask,feat=False):
        if self.bge:
            att=(1.-mask[:,None,None,:].to(x.dtype))*torch.finfo(x.dtype).min
            for layer in self.layers:x=layer(x,attention_mask=att)[0]
            v=x[:,0].float()
        else:
            pos=torch.arange(x.shape[1],device=x.device)[None,:]
            rot=self.rot(x,pos)
            for layer in self.layers:x=layer(x,position_ids=pos,position_embeddings=rot,use_cache=False)[0]
            v=self.norm(x)[torch.arange(len(x),device=x.device),mask.sum(1)-1].float()
        return v if feat else self.fc(F.layer_norm(v,(v.size(-1),)))

def batches(n,b):return (slice(i,min(n,i+b)) for i in range(0,n,b))
def load_model(c):
    device=c['device'];bge=c['model'].startswith('bge')
    path='data/models/'+c['model'];dtype=torch.float32 if device=='cpu' else torch.bfloat16
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True);tok.padding_side='right'
    if tok.pad_token is None:tok.pad_token=tok.eos_token
    model=AutoModel.from_pretrained(path,local_files_only=True,torch_dtype=dtype,attn_implementation='sdpa')
    model.eval().requires_grad_(False).to(device)
    return model,tok,bge

def prepare(c,tr,te):
    device=c['device'];batch=c['batch']
    seed(c['split_seed']);model,tok,bge=load_model(c)
    texts=[t for _,t,_ in tr+te]
    inputs=tok(texts,padding='max_length',max_length=c['length'],truncation=True,return_tensors='pt')
    tokrows=inputs.input_ids.numpy()
    overlap=set(row.tobytes() for row in tokrows[:len(tr)])&set(row.tobytes() for row in tokrows[len(tr):])
    if overlap:raise RuntimeError('token leakage after truncation')
    mask=inputs.attention_mask
    y=torch.tensor([i for _,_,i in tr+te],dtype=torch.long)
    def base(g):
        kw={} if bge else dict(use_cache=False)
        return model(input_ids=inputs.input_ids[g].to(device),attention_mask=mask[g].to(device),**kw).last_hidden_state
    with torch.no_grad():
        h=base(slice(0,4))
        ctrl=h[:,0].float() if bge else h[torch.arange(4),mask[:4].sum(1)-1].float()
        tail=Tail(model,bge,c['depth'],c['rank'],int(y.max())+1).to(device)
        chk=tail(base(slice(0,4)),mask[:4].to(device),feat=True)
        sim=F.cosine_similarity(ctrl,chk).min().item();log('forward equivalence',sim)
        assert sim>(.99999 if device=='cpu' else .998)
        cache=torch.empty((len(y),c['length'],model.config.hidden_size),dtype=h.dtype)
        for i,g in enumerate(batches(len(y),batch)):
            if i%100==0:thermal(device)
            cache[g]=base(g).cpu()
            if i%30==0:log('prefix',g.stop,len(y))
    del model;gc.collect()
    if device=='cuda':torch.cuda.empty_cache()
    return tail,cache,mask,y,sim

def process(c,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    tr,te=sample(c['dataset'],c['ntrain'],c['ntest'],c['split_seed'],c.get('exclude'))
    # Exclude train duplicates of held-out inputs after truncation. Keep the
    # fixed test population. Report any smaller actual training counts.
    tok=AutoTokenizer.from_pretrained('data/models/'+c['model'],local_files_only=True)
    def unique(rows,seen):
        kept=[]
        for g in batches(len(rows),256):
            part=rows[g]
            inputs=tok([v[1] for v in part],truncation=True,max_length=c['length'])['input_ids']
            for row,ids in zip(part,inputs):
                key=tuple(ids)
                if key not in seen:kept.append(row);seen.add(key)
        return kept
    seen=set();te=unique(te,seen);tr=unique(tr,seen)
    assert set(y for _,_,y in te)<=set(y for _,_,y in tr)
    log('rows',len(tr),len(te))
    np.savez_compressed(out/'split.npz',train=[i for i,x,y in tr],test=[i for i,x,y in te],label=[y for i,x,y in tr+te])
    net,cache,mask,y,sim=prepare(c,tr,te)
    n=len(tr);dev=c['device'];b=c['batch']
    def predict(ids):
        return net(cache[ids].to(dev),mask[ids].to(dev))
    @torch.no_grad()
    def evaluate():
        logits=torch.cat([predict(slice(n+i.start,n+i.stop)).cpu() for i in batches(len(te),b)])
        assert torch.isfinite(logits).all()
        return logits.numpy(),float((logits.argmax(1)==y[n:]).float().mean())
    def workout(seed_id,raw,res,pred):
        from detector import recode
        issued=[issue(compact(*ba),seed_id*1000+j,.10) for j,ba in enumerate(raw)]
        for kind in ['rank4','factor4','tune']:
            thermal(dev)
            for m,pr in zip(net.parts.values(),issued):
                x,z=recode(pr,bits=4 if kind=='factor4' else 0,top=4 if kind=='rank4' else None)
                m.put(x*np.sqrt(2),z/np.sqrt(2))
            if kind=='tune':
                seed(7000000+seed_id)
                opt=torch.optim.AdamW([p for m in net.parts.values() for p in (m.a,m.b)],lr=c['lr']*.25,weight_decay=.01)
                order=torch.randperm(n)
                for i,g in enumerate(batches(n,b)):
                    ids=order[g]
                    net.zero_grad(set_to_none=True)
                    loss=F.cross_entropy(predict(ids),y[ids].to(dev));loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(),1.0,error_if_nonfinite=True)
                    opt.step()
                    if i%100==0:log('continuation',seed_id,i)
                vals={str(j)+z:x.astype('f') for j,m in enumerate(net.parts.values()) for z,x in zip('BA',m.get())}
                np.savez_compressed(out/f'tuned_{seed_id}.npz',**vals)
            pred[kind],res[kind]=evaluate()
    for sd in c['seeds']:
        seed(sd)
        for m in net.parts.values():m.reset()
        net.fc.reset_parameters()
        optim=torch.optim.AdamW([{'params':[p for m in net.parts.values() for p in (m.a,m.b)],'lr':c['lr']},{'params':net.fc.parameters(),'lr':c['head_lr']}],weight_decay=.01)
        logs=[]
        for epoch in range(c['epochs']):
            thermal(dev)
            order=torch.randperm(n);losses=[];start=time.time()
            for step,g in enumerate(batches(n,b)):
                ids=order[g]
                optim.zero_grad(set_to_none=True);o=predict(ids)
                loss=F.cross_entropy(o,y[ids].to(dev));loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.0,error_if_nonfinite=True)
                optim.step();losses.append(loss.item())
                if step%60==0:log(sd,epoch,step,round(loss.item(),4))
            logs.append([epoch,float(np.mean(losses)),time.time()-start]);log('trained',sd,logs[-1])
        raw=[m.get() for m in net.parts.values()]
        vals={str(j)+z:x.astype('f') for j,pair in enumerate(raw) for z,x in zip('BA',pair)}
        np.savez_compressed(out/f'weights_{sd}.npz',**vals,head=net.fc.weight.detach().cpu().numpy(),bias=net.fc.bias.detach().cpu().numpy())
        logits,acc=evaluate()
        res={'clean':acc};pred={'clean':logits}
        for eps in c['eps']:
            for j,(m,ba) in enumerate(zip(net.parts.values(),raw)):
                u,s,v=svd=compact(*ba)
                x,z=issue(svd,sd*1000+j,eps)
                m.put(x*s[None,:],z/s[:,None])
            z,rate=evaluate()
            key='mark'+str(eps);res[key]=rate;pred[key]=z
        if c.get('edits'):workout(sd,raw,res,pred)
        np.savez_compressed(out/f'logits_{sd}.npz',**pred)
        record=dict(config=c,seed=sd,accuracy=res,modules=list(net.parts),train=logs,prefix_check=sim)
        (out/f'model_{sd}.json').write_text(json.dumps(record,indent=2))
        log('accuracy',sd,res)
    return out

