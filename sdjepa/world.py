"""Joint spatial distributions. Only measurements in the support mask enter inference."""
import copy
import itertools
import json
import time
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from .data import save_json

MODES=['sdjepa','supervised','jepa_plain','supervised_plain','sdjepa_25','supervised_25']
ROLES=['tune','cal','dev','external']


def dist(a,b):
    return np.linalg.norm(a[..., :,None,:]-b[...,None,:,:],axis=-1)


def weights(d,valid,power,k):
    valid=np.broadcast_to(valid[...,None,:],d.shape)
    order=np.where(valid,d,np.inf).argsort(-1,kind='stable').argsort(-1)
    w=(valid&(order<k))/np.maximum(.001,d)**power
    return w/w.sum(-1,keepdims=True)


def kernel(d,r,kind):
    x=d/r
    if kind=='exponential':return np.exp(-x)
    if kind=='spherical':return np.where(x>=1,0,1-1.5*x+.5*x**3)
    if kind=='matern32':
        x=3**.5*x
        return (1+x)*np.exp(-x)
    raise ValueError(kind)


def baseline(x,reveal,method,pars,var):
    p=x['qpos'][:,1:]
    u=x['upos']; y=x['depth']; visible=x['u']>=0
    if reveal is not None:
        u=np.concatenate([u,x['qpos'][:,:1]],1)
        y=np.column_stack([y,reveal])
        visible=np.column_stack([visible,np.ones(len(y),bool)])
    d=dist(p,u)
    eye=np.eye(p.shape[1])
    if method=='idw':
        w=weights(d,visible,*pars)
        return (w@y[...,None])[...,0],var*(.92*kernel(dist(p,p),90,'exponential')+.08*eye)
    r,nug,kind=pars
    cross=kernel(d,r,kind)*visible[:,None,:]
    C=kernel(dist(u,u),r,kind)*visible[:,None,:]*visible[:,:,None]+np.eye(y.shape[1])*nug
    V=kernel(dist(p,p),r,kind)+eye*nug
    z=np.linalg.solve(C,np.concatenate([cross.transpose(0,2,1),visible[:,:,None]],2))
    v=z[:,:,-1:]
    adj=(1-z[:,:,:-1].sum(1))[:,None,:]
    w=z[:,:,:-1]+v*adj/v.sum(1,keepdims=True)
    cov=V-cross@z[:,:,:-1]+adj.transpose(0,2,1)*adj/v.sum(1,keepdims=True)
    return (w.transpose(0,2,1)@y[...,None])[...,0],var*cov/(1+nug)


def tune(prep,out):
    x=dict(np.load(prep/'tune.npz'))
    y=np.load(prep/'tune_labels.npz')['y']
    a=np.load(prep/'train.npz')['q']
    _,idx=np.unique(a,return_index=True)
    var=float(np.nanvar(np.load(prep/'train_labels.npz')['y'].ravel()[idx]))
    sel={'variance':var}; trials=[]
    for name,grid in [('idw',itertools.product([.5,1.,2.,3.],[4,8,16,17])),
                      ('ordinary',itertools.product([20,60,150,350,700],[.005,.05,.2,.5],['exponential','spherical','matern32']))]:
        result=[]
        for pars in grid:
            losses=[]
            for obs in [None,y[:,0]]:
                mu,cov=baseline(x,obs,name,pars,var)
                assert np.linalg.eigvalsh(cov).min()>0
                losses.append(float(np.nanmean((np.maximum(0,mu)-y[:,1:])**2)))
            result.append((np.mean(losses),pars))
            trials.append(dict(method=name,params=str(pars),before=losses[0],after=losses[1],mean_mse=np.mean(losses)))
        sel[name]=min(result)[1]
    pd.DataFrame(trials).to_csv(out/'grid.csv',index=False)
    save_json(out/'choices.json',sel)
    return sel


def encode(x,pars):
    q=x['qpos'];u=x['upos'];valid=x['u']>=0
    delta=u[:,None]-q[:,:,None]
    d=np.linalg.norm(delta,axis=-1)
    w=weights(d,valid,*pars)
    anchor=(w*x['depth'][:,None]).sum(-1)
    diff=(x['depth'][:,None]-anchor[:,:,None])/8
    spread=np.sqrt((w*diff**2).sum(-1))
    body=np.stack([diff,np.broadcast_to(spread[...,None],diff.shape)],-1)
    geo=np.concatenate([delta/100,np.log1p(d[...,None]/25)],-1)
    kernel_bank=np.stack([np.exp(-dist(q,q)/r) for r in (20.,90.,350.)]+[np.broadcast_to(np.eye(q.shape[1]),(len(q),q.shape[1],q.shape[1]))],1)
    return dict(values=body,geo=geo,mask=valid,anchor=anchor,kernels=kernel_bank)


def tensorize(prep,role,params,device,labels=False):
    d=encode(dict(np.load(prep/(role+'.npz'))),params)
    if labels:
        assert role in ('train','tune')
        f=np.load(prep/(role+'_labels.npz'))
        for k in ('y','limit','mat'):d[k]=f[k]
    return {k:torch.as_tensor(v,dtype=torch.long if k=='mat' else torch.bool if k=='mask' else torch.float32,
                              device=device) for k,v in d.items()}


def take(x,index):
    return {k:v[index] for k,v in x.items()}


def mlp(inp,h,out):
    return nn.Sequential(nn.Linear(inp,h),nn.SiLU(),nn.Linear(h,out))


class Section(nn.Module):
    def __init__(self,h,spatial=True):
        super().__init__()
        self.spatial=spatial
        self.enc=mlp(2,h,h)
        self.geo=mlp(3,24,4)
        self.key=nn.Linear(h,4)
        self.predict=nn.Sequential(nn.Linear(h,h),nn.LayerNorm(h),nn.SiLU(),nn.Linear(h,h))
        self.head=mlp(h,h,50)
        self.ema=copy.deepcopy(self.enc).requires_grad_(False)

    def latent(self,d):
        v=self.enc(d['values'])
        score=self.key(v)
        if self.spatial:score=score+self.geo(d['geo'])
        w=score.masked_fill(~d['mask'][:,None,:,None],-torch.inf).softmax(2)
        pool=(w[...,None]*v.unflatten(-1,(4,-1))).sum(2).flatten(2)
        return self.predict(pool)

    def forward(self,d):
        pred=self.head(self.latent(d))
        loc=d['anchor']/8+pred[...,0]
        scale=.025+F.softplus(pred[...,1:5].transpose(1,2)-1)
        cov=(d['kernels']*scale[:,:,:,None]*scale[:,:,None,:]).sum(1)
        return loc,cov,pred[...,5:].unflatten(-1,(5,9))

    def pre(self,d):
        h=self.latent(d)
        y=d['y']
        visible=y.isfinite()
        diff=(y.nan_to_num()-d['anchor'])/8
        # The teacher sees a hidden normalized depth with the context-only channel blanked.
        target=self.ema(torch.stack([diff,torch.zeros_like(diff)],-1))
        wt=visible.float()
        n=wt.sum().clamp_min(1.)
        center=(h*wt[...,None]).sum((0,1))/n
        std=(((h-center).square()*wt[...,None]).sum((0,1))/n+1e-5).sqrt()
        return ((h-target).square().mean(-1)*wt).sum()/n+.1*F.relu(.5-std).mean(),std.mean()

    @torch.no_grad()
    def update(self):
        for a,b in zip(self.ema.parameters(),self.enc.parameters()):a.lerp_(b,.01)


def objective(pred,d,aux=True):
    mu,cov,mat=pred
    y=d['y']/8
    valid=y.isfinite()
    err=torch.where(valid,y-mu,0.)
    masked=cov*valid[...,None]*valid[:,None,:]+torch.diag_embed((~valid).float())
    L,info=torch.linalg.cholesky_ex(masked)
    white=torch.linalg.solve_triangular(L,err[...,None],upper=False)[...,0]
    n=valid.sum().clamp_min(1.)
    loss=(.5*white.square()+L.diagonal(dim1=-2,dim2=-1).log()+.15*err.square()).sum()/n
    if aux:
        cens=d['limit'].isfinite()
        z=(mu-d['limit'].nan_to_num()/8)/cov.diagonal(dim1=-2,dim2=-1).sqrt()
        surv=-(torch.special.log_ndtr(z)*cens).sum()/n
        ca=F.cross_entropy(mat.flatten(0,2),d['mat'].flatten(),ignore_index=-1,reduction='sum')
        loss=loss+.25*surv+.08*ca/(d['mat']>=0).sum().clamp_min(1)
    return loss


def fit(prep,check,out,c,commit,device):
    t0=time.monotonic()
    params=json.loads((check/'choices.json').read_text())['idw']
    train=tensorize(prep,'train',params,device,True)
    tune_set=tensorize(prep,'tune',params,device,True)
    p=pd.read_csv(prep/'train.csv',dtype={'project':str}).project
    projects=np.random.default_rng(817).permutation(sorted(p.unique()))
    sub=torch.tensor(np.flatnonzero(p.isin(projects[:len(projects)//4])),device=device)
    hist=[]; models={}; results=[]
    for seed in c['seeds']:
        for name in MODES:
            start=time.monotonic()
            torch.manual_seed(seed)
            model=Section(c['hidden'],'plain' not in name).to(device)
            jepa=not name.startswith('supervised')
            best=float('inf'); best_epoch=None
            for stage in ['pretrain','supervised']:
                warm=stage=='pretrain'
                optimizer=torch.optim.AdamW(model.parameters(),lr=c['lr'],fused=True)
                rng=torch.Generator(device=device).manual_seed(seed+1000*int(warm))
                restricted=name.endswith('_25') and not (warm and jepa)
                count=len(sub) if restricted else len(p)
                for epoch in range(c[stage]):
                    idx=torch.randint(count,(c['steps'],c['batch']),device=device,generator=rng)
                    if restricted:idx=sub[idx]
                    running=0.
                    for ix in idx:
                        d=take(train,ix)
                        optimizer.zero_grad(set_to_none=True)
                        if warm and jepa:loss,_=model.pre(d)
                        else:loss=objective(model(d),d)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                        optimizer.step()
                        if warm and jepa:model.update()
                        running=running+loss.detach()
                    with torch.no_grad():
                        val=objective(model(tune_set),tune_set,False).item()
                        _,spread=model.pre(tune_set)
                        row=dict(seed=seed,method=name,stage=stage,epoch=epoch+1,loss=float(running/c['steps']),
                                 validation=val,dispersion=spread.item())
                        if not np.isfinite([row['loss'],val,row['dispersion']]).all():raise ArithmeticError(row)
                        hist.append(row)
                        if not warm and val<best:
                            best=val;best_epoch=epoch+1; models[name,seed]=copy.deepcopy(model.state_dict())
                    torch.save(dict(epoch=row,state=model.state_dict(),optimizer=optimizer.state_dict()),out/'latest.pt')
                    if epoch==c[stage]-1:commit()
            torch.save(models,out/'models.pt')
            results.append(dict(seed=seed,method=name,epoch=best_epoch,loss=best,seconds=time.monotonic()-start))
            print('Completed',name,seed,best_epoch,round(results[-1]['seconds'],2),flush=True)
    pd.DataFrame(hist).to_csv(out/'history.csv',index=False)
    pd.DataFrame(results).to_csv(out/'training.csv',index=False)
    return dict(model_count=len(models),small_projects=len(projects)//4,small_episodes=len(sub),
                training_seconds=time.monotonic()-t0,minimum_dispersion=float(pd.DataFrame(hist).dispersion.min()))


def condition(mu,cov,reveal):
    gain=cov[:,1:,0]/cov[:,0,0,None]
    mean=mu[:,1:]+gain*(reveal-mu[:,0])[:,None]
    return mean,cov[:,1:,1:]-gain[:,:,None]*cov[:,None,0,1:]


def ensemble(means,covs):
    m=means.mean(0)
    e=means-m
    return m,(covs+e[...,None]*e[...,None,:]).mean(0)


@torch.no_grad()
def infer(prep,choices,models,role,c):
    d=tensorize(prep,role,choices['idw'],'cpu')
    ans={}
    for name in MODES:
        model=Section(c['hidden'],'plain' not in name)
        mus=[];covs=[];probs=[]
        for seed in c['seeds']:
            model.load_state_dict(models[name,seed])
            mu,v,p=model(d)
            mus.append(mu.numpy().astype(float)*8)
            covs.append(v.numpy().astype(float)*64)
            probs.append(p.softmax(-1).numpy())
        ans[name]=(np.stack(mus),np.stack(covs),np.mean(probs,axis=0))
    return ans
