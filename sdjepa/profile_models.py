"""Seed-matched depth-conditioned controls. No evaluation labels enter fitting."""
import json
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from .cv_neural import initialize,forward,clip_and_update,mlp
from .train import MODES
from .profiles import load_arrays


class Profiles:
    def __init__(self,a,task,info,device):
        self.task=task
        self.device=device
        self.mu=info['spt_mu']
        self.sd=info['spt_sd']
        def tensor(t):
            return torch.as_tensor(t,device=device)
        self.ids=[tensor(np.flatnonzero(a['role']==r)) for r in (0,1,2)]
        self.pos=tensor(a['pos'])
        self.ctx=tensor(a['ctx'])
        self.i=tensor(a['i'])
        self.z=tensor(a['d'])
        self.zd=tensor(a['zd'])
        self.values=tensor(a['x'])
        self.y=tensor(a['y']).long()
        assert (self.y[self.ids[2]]==-1).all() and (self.y[self.ids[1]]>=0).all()

    def features(self,v,z,zd):
        x=torch.zeros((*v.shape,20),device=self.device)
        if self.task=='layer':
            x[...,:9].scatter_(-1,v.long().clamp_min(0)[...,None],1.)
        else:
            x[...,0]=(v.float()-self.mu)/self.sd
        x[...,9]=z/20.
        x[...,10]=zd/20.
        return x*(v>=0)[...,None]

    def batch(self,ids):
        n=self.ctx[ids]
        valid=n>=0
        z=self.z[ids]
        x=self.features(self.values[ids],z[...,None],self.zd[ids])
        r=((self.pos[n]-self.pos[self.i[ids]][...,None,:])/1000).float()*valid[...,None]
        r=torch.cat([r,torch.linalg.vector_norm(r,dim=-1,keepdim=True)],-1)
        return x,valid,r,self.y[ids],z

    def objective(self,p,y):
        if self.task=='layer':
            return -p[...,:9].log_softmax(-1).gather(-1,y[...,None]).squeeze(-1)
        return (p[...,0]-(y.float()-self.mu)/self.sd)**2

    def decode(self,p):
        if self.task=='layer':
            return p[...,:9].softmax(-1)
        return (self.mu+self.sd*p[...,:1]).clamp(1,49)


@torch.no_grad()
def predict(data,w,spatial,role):
    values=[]
    for chunk in data.ids[role].split(256):
        x,v,r,y,_=data.batch(chunk.expand(len(spatial),-1))
        _,_,p=forward(w,spatial,x,v,r)
        values.append(data.objective(p,y) if role==1 else data.decode(p))
    return torch.cat(values,1)


def train(data,c,out,commit):
    seeds=c['seeds']
    device=data.device
    start=time.monotonic()
    w,spatial,jepa=initialize(seeds,c['hidden'],device,n=10)
    keys=[(s,m) for s in seeds for m in MODES]
    best={k:v.detach().clone() for k,v in w.items()}
    minimum=torch.full((len(keys),),float('inf'),device=device)
    rng=[np.random.default_rng(s) for s in seeds]
    history=[]
    out.mkdir()
    for phase,epochs in [('warmup',c['warmup_epochs']),('supervised',c['supervised_epochs'])]:
        warm=phase=='warmup'
        if not warm:
            with torch.no_grad():
                for k in w:
                    if k.startswith('head.'):
                        w[k][jepa]=best[k][jepa]
        opt=torch.optim.AdamW([v for v in w.values() if v.requires_grad],lr=.0005,fused=device=='cuda')
        for ep in range(1,epochs+1):
            draws=np.stack([r.integers(len(data.ids[0]),size=(c['steps_per_epoch'],c['batch'])) for r in rng],1)
            total=0
            for ind in torch.as_tensor(draws,device=device).repeat_interleave(4,dim=1):
                opt.zero_grad(set_to_none=True)
                x,v,r,y,z=data.batch(data.ids[0][ind])
                ctx,latent,p=forward(w,spatial,x,v,r)
                loss=data.objective(p,y).mean(1)
                if warm:
                    teacher=mlp(w,'target',data.features(y,z,z))
                    ok=v[...,None]
                    size=ok.sum((1,2))
                    center=(ctx*ok).sum((1,2))/size
                    var=((ctx-center[:,None,None,:]).square()*ok).sum((1,2))/size
                    penalty=F.relu(1.-var.clamp_min(1.e-16).sqrt()).mean(-1)
                    pre=(teacher-latent).square().mean((1,2))+.1*penalty
                    loss=torch.where(jepa,pre,loss)
                loss.sum().backward()
                clip_and_update(w,opt)
                total=total+loss.detach()
            val=predict(data,w,spatial,1).mean(1)
            std=latent.detach().std(1,unbiased=False).mean(-1)
            metrics=torch.stack([total/len(draws),val,std],1).cpu().numpy()
            if not np.isfinite(metrics).all():
                raise FloatingPointError('Nonfinite profile fit')
            for (s,m),(loss,validation,disp) in zip(keys,metrics):
                history.append(dict(task=data.task,seed=s,method=m,phase=phase,epoch=ep,
                     loss=loss,validation=validation,latent_std=disp))
            if not warm:
                with torch.no_grad():
                    improved=val<minimum
                    for k in w:
                        best[k][improved]=w[k][improved]
                    minimum=torch.minimum(minimum,val)
            torch.save(dict(weights=w,keys=keys,best=best,minimum=minimum,epoch=ep,phase=phase,
                       optimizer=opt.state_dict(),rng=[r.bit_generator.state for r in rng]),out/'latest.pt')
            pd.DataFrame(history).to_csv(out/'history.csv',index=False)
            commit()
            if ep==epochs:
                print(data.task,phase,round(time.monotonic()-start,2),flush=True)
    torch.save(dict(weights=best,keys=keys,loss=minimum),out/'best.pt')
    preds=predict(data,best,spatial,2).cpu().numpy()
    assert np.isfinite(preds).all()
    np.savez(out/'pred.npz',pred=preds,keys=MODES,seeds=seeds,rows=data.ids[2].cpu().numpy())
    commit()
    return dict(task=data.task,fits=len(keys),seconds=time.monotonic()-start,rows=preds.shape[1])
