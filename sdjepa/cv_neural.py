"""The pilot networks with independent parameters on a leading model dimension."""
import math
import time
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from .model import SDJEPA
from .train import MODES
from .cv_base import load_fold, episodes
from .data import checksum, save_json


CORRIDOR_MODES=MODES+['bedrock_'+name for name in MODES]


def initialize(seeds,h,device,n=6):
    states=[]
    for seed in seeds:
        torch.manual_seed(seed)
        single=SDJEPA(n=n,h=h).state_dict()
        states.extend([single]*len(MODES))
    weights={k:torch.stack([s[k] for s in states]).to(device).requires_grad_(not k.startswith('target.'))
             for k in states[0]}
    spatial=torch.tensor([1.,1.,0.,0.]*len(seeds),device=device)[:,None,None]
    jepa=torch.tensor([True,False,True,False]*len(seeds),device=device)
    return weights,spatial,jepa

def linear(w,key,x):
    # Preserve the separate batch dimension for each seed and architecture.
    a=w[key+'.weight']
    v=x.reshape(len(a),-1,x.shape[-1])
    return torch.baddbmm(w[key+'.bias'][:,None,:],v,a.transpose(1,2)).reshape(*x.shape[:-1],a.shape[1])

def mlp(w,key,x):
    z=linear(w,key+'.0',x)
    shape=(len(z),)+(1,)*(z.ndim-2)+(z.shape[-1],)
    z=F.layer_norm(z,(z.shape[-1],))*w[key+'.1.weight'].view(shape)+w[key+'.1.bias'].view(shape)
    return linear(w,key+'.3',F.gelu(z))

def forward(w,spatial,x,v,r):
    z=mlp(w,'encoder',x)
    score=(linear(w,'key',z)*w['query'][:,None,None,:]).sum(-1)/math.sqrt(z.shape[-1])
    bias=linear(w,'pos.2',F.gelu(linear(w,'pos.0',r))).squeeze(-1)
    attention=(score+spatial*bias).masked_fill(~v,-1e9).softmax(-1)
    summary=(attention[...,None]*linear(w,'value',z)).sum(-2)
    latent=mlp(w,'predictor',summary)
    return z,latent,linear(w,'head',latent)

def losses(w,spatial,pretrain,x,valid,r,y,mask):
    online,z,p=forward(w,spatial,x,valid,r)
    supervised=((p-y).square()*mask).sum((1,2))/mask.sum((1,2)).clamp(min=1)
    if pretrain is None:return supervised
    teacher=mlp(w,'target',torch.cat([y,mask],-1))
    ok=valid[...,None]
    n=ok.sum((1,2))
    avg=(online*ok).sum((1,2))/n
    variance=((online-avg[:,None,None,:]).square()*ok).sum((1,2))/n
    penalty=F.relu(1-variance.clamp_min(1e-16).sqrt()).mean(-1)
    return torch.where(pretrain,(z-teacher).square().mean((1,2))+.1*penalty,supervised)

@torch.no_grad()
def clip_and_update(w,optimizer):
    grads=[v.grad for v in w.values() if v.grad is not None]
    norm=sum(g.flatten(1).square().sum(1) for g in grads).sqrt()
    factor=(1/(norm+1e-6)).clamp(max=1)
    for g in grads:g.mul_(factor.view(len(g),*([1]*(g.ndim-1))))
    optimizer.step()
    for key,t in w.items():
        if key.startswith('target.'):
            t.mul_(.99).add_(w['encoder.'+key[7:]],alpha=.01)

class Episodes:
    def __init__(self,a,c,device):
        self.device=device
        def tensor(t):
            return torch.as_tensor(t,device=device)
        self.mu=tensor(a['mu'])
        self.sd=tensor(a['sd'])
        self.pos=tensor(a['pos'])
        v=tensor(a['values'])
        self.mask=v.isfinite().float()
        self.y=((v-self.mu)/self.sd).nan_to_num()
        self.x=torch.cat([self.y,self.mask],-1)
        self.ix=tensor(a['ix'].reshape(-1,c['k']))
        self.G=len(c['gaps_m'])
        self.indices={}
        for role in range(3):
            ii,gg=episodes(a,c,role)
            self.indices[role]=tensor(ii*self.G+gg)

    def batch(self,role,indices):
        flat=self.indices[role][indices]
        row=flat//self.G
        j=self.ix[flat]
        valid=j>=0
        x=self.x[j]*valid[...,None]
        dx=((self.pos[j]-self.pos[row][...,None,:])/1000.).float()*valid[...,None]
        r=torch.cat([dx,torch.linalg.vector_norm(dx,dim=-1,keepdim=True)],dim=-1)
        return x,valid,r,self.y[row],self.mask[row]

class CorridorEpisodes(Episodes):
    """Four full variants and four bedrock-only variants per seed."""
    def __init__(self,a,c,device):
        super().__init__(a,c,device)
        if not np.isnan(a['values'][a['split']==2]).all():
            raise ValueError('Test answers must be hidden')
        multi=torch.tensor([True]*4+[False]*4,device=device).repeat(len(c['training_seeds']))
        self.multi=multi[:,None,None]
        self.keep=self.multi | (torch.arange(6,device=device)==0)

    def batch(self,role,indices):
        x,valid,r,y,mask=super().batch(role,indices)
        # The univariate branch does not see secondary masks or the locations
        # of sites at which the primary variable is unobserved.
        valid=valid & (self.multi | x[...,6].bool())
        x=x*torch.cat([self.keep,self.keep],-1)[:,:,None,:]*valid[...,None]
        return x,valid,r*valid[...,None],y*self.keep,mask*self.keep


@torch.no_grad()
def validate(w,spatial,data):
    device=data.device
    all_z=[]; err=0; den=0
    for idx in torch.arange(len(data.indices[1]),device=device).split(256):
        args=data.batch(1,idx.expand(len(spatial),-1))
        _,z,p=forward(w,spatial,*args[:3])
        y,m=args[3:]
        if isinstance(data,CorridorEpisodes):
            p,y,m=p[...,:1],y[...,:1],m[...,:1]
        err=err+((p-y).square()*m).sum((1,2))
        den=den+m.sum((1,2))
        all_z.append(z)
    z=torch.cat(all_z,1)
    return err/den,z.std(1,unbiased=False).mean(1)

@torch.no_grad()
def infer(w,spatial,data):
    predictions=[]
    for idx in torch.arange(len(data.indices[2]),device=data.device).split(512):
        args=data.batch(2,idx.expand(len(spatial),-1))
        _,_,p=forward(w,spatial,*args[:3])
        predictions.append((p*data.sd+data.mu).clamp_min(0))
    return torch.cat(predictions,1).cpu().numpy()


def run(folder,c,meta,commit,device='cuda',corridor_output=None):
    start=time.monotonic()
    a=load_fold(folder,meta)
    corridor=corridor_output is not None
    data=(CorridorEpisodes if corridor else Episodes)(a,c,device)
    seeds=c['training_seeds']
    modes=CORRIDOR_MODES if corridor else MODES
    keys=[(s,m) for s in seeds for m in modes]
    init_seeds=[s for s in seeds for _ in range(2)] if corridor else seeds
    w,spatial,jepa=initialize(init_seeds,c['hidden'],device)
    warm_start={k:v.detach().clone() for k,v in w.items() if k.startswith('head.')}
    # Same draws across modes of a seed and independent draws between seeds.
    rng=[np.random.default_rng(s) for s in seeds]
    best=torch.full((len(keys),),torch.inf,device=device)
    best_weights={k:v.detach().clone() for k,v in w.items()}
    best_epoch=torch.zeros_like(best)
    history=[]
    out=corridor_output if corridor else folder/'neural'
    if not corridor:
        out.mkdir()
    timings={}
    for phase,n_epochs in [('warmup',c['epochs_pretrain']),('supervised',c['epochs_supervised'])]:
        phase_start=time.monotonic()
        opt=torch.optim.AdamW([p for p in w.values() if p.requires_grad],lr=c['lr'],fused=device=='cuda')
        warm=phase=='warmup'
        if not warm:
            # In the pilot AdamW did not decay inactive JEPA heads during pretraining.
            with torch.no_grad():
                for k,v in warm_start.items():w[k][jepa]=v[jepa]
        for epoch in range(1,n_epochs+1):
            shape=(c['steps_per_epoch'],c['batch'])
            draws=np.stack([r.integers(len(data.indices[0]),size=shape) for r in rng],axis=1)
            batches=torch.as_tensor(draws,device=device).repeat_interleave(len(modes),dim=1)
            total=0
            for batch in batches:
                opt.zero_grad(set_to_none=True)
                loss=losses(w,spatial,jepa if warm else None,*data.batch(0,batch))
                loss.sum().backward()
                clip_and_update(w,opt)
                total=total+loss.detach()
            val,dispersion=validate(w,spatial,data)
            stats=torch.stack([total/len(batches),val,dispersion],1).cpu().numpy()
            if not np.isfinite(stats).all():raise FloatingPointError('Nonfinite training statistics')
            for (seed,mode),(loss,score,std) in zip(keys,stats):
                history.append(dict(fold=meta['fold'],seed=seed,mode=mode,phase=phase,epoch=epoch,
                                    loss=loss,validation_mse=score,latent_std=std))
            if not warm:
                better=val<best
                with torch.no_grad():
                    for k,v in w.items():
                        best_weights[k][better]=v[better]
                    best_epoch[better]=epoch
                    best=torch.minimum(best,val)
            pd.DataFrame(history).to_csv(out/'history.csv',index=False)
            torch.save(dict(state=w,optimizer=opt.state_dict(),phase=phase,epoch=epoch,keys=keys,
                            rng=[r.bit_generator.state for r in rng],best=best_weights,best_epoch=best_epoch,
                            best_mse=best),out/'latest.pt')
            commit()
            if epoch in (1,4,8,12):
                print(meta['fold'],phase,epoch,'seconds',round(time.monotonic()-start,2),flush=True)
        timings[phase]=time.monotonic()-phase_start
    torch.save(dict(keys=keys,weights=best_weights,epochs=best_epoch,mse=best),out/'best.pt')
    p=infer(best_weights,spatial,data)
    if not np.isfinite(p).all():raise FloatingPointError('Invalid predictions')
    i,g=episodes(a,c,2)
    np.savez(out/'pred.npz',i=i,g=g,pred=p[:,:,0] if corridor else p,seeds=seeds,modes=modes)
    result=dict(fold=meta['fold'],fits=len(keys),seconds=time.monotonic()-start,
                min_val_dispersion=float(min(row['latent_std'] for row in history)),
                sha256=checksum(out/'pred.npz','sha256'))
    if corridor:
        result['phase_seconds']=timings
    save_json(out/'complete.json',result)
    commit()
    return result
