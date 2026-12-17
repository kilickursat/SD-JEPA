"""Spatial residual representation and heteroscedastic prediction for bedrock depth."""
import json
import time
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from .cv_base import episodes
from .cv_neural import initialize,forward,mlp,clip_and_update
from .train import MODES

NEW=['residual_sdjepa','residual_supervised','residual_jepa_no_distance','residual_supervised_no_distance']


def project_split(q,seed):
    rng=np.random.default_rng(seed)
    tune=np.zeros(len(q),bool)
    for s in [1,2]:
        projects=rng.permutation(sorted(q.project[q.sides==s].unique()))
        tune |= q.project.isin(projects[:len(projects)//2]).to_numpy()
    assert not set(q.project[tune])&set(q.project[~tune])
    return tune


def features(a,i,g,c):
    ctx=a['ix'][i,g]
    valid=ctx>=0
    values=a['values'][ctx].astype(float)
    values[~valid]=np.nan
    measured=np.isfinite(values[...,0])
    delta=a['pos'][ctx]-a['pos'][i,None,:]
    dist=np.linalg.norm(delta,axis=-1)
    w=(measured&(measured.cumsum(1)<=16))/np.maximum(dist,1.e-6)
    assert (w.sum(1)>0).all()
    w/=w.sum(1,keepdims=True)
    anchor=(w*np.nan_to_num(values[...,0])).sum(1)
    diff=values[...,0]-anchor[:,None]
    spread=np.sqrt((w*np.nan_to_num(diff)**2).sum(1))
    scale=c['correction_m']
    def encode(v,b,s):
        logn=(np.log1p(v[...,1:])-3.)/1.5
        x=np.concatenate([((v[...,0]-b)/scale)[...,None],logn,
                          np.broadcast_to(np.log1p(s)/2.,v[...,0].shape)[...,None]],-1)
        return np.concatenate([np.nan_to_num(x),np.isfinite(x)],axis=-1)
    x=encode(values,anchor[:,None],spread[:,None])*valid[...,None]
    teacher=encode(a['values'][i],anchor,spread)
    teacher[:,[6,13]]=0.  # A context spread is never a target feature.
    r=np.concatenate([delta,dist[...,None]],-1)/100.*valid[...,None]
    return dict(x=x.astype('float32'),valid=valid,r=r.astype('float32'),
                y=teacher.astype('float32'),anchor=anchor)


def get_data(folder,c):
    with np.load(folder/'episodes.npz') as z:
        a=dict(z)
    phase=json.loads((folder/'config.json').read_text())
    q=pd.read_csv(folder/'queries.csv',dtype={'project':str})
    data=[]
    for role in range(3):
        i,g=episodes(a,phase,role)
        if role:
            m=q[(q.role==role)&q.paired].reset_index(drop=True)
            assert np.array_equal(m.i,i) and np.array_equal(m.g,g)
        if role==1:
            tuning=project_split(m,c['split_seed'])
        if role==2:
            assert np.isnan(a['values'][i]).all()
        data.append(features(a,i,g,c))
    return data,tuning


def law(p):
    # Return the residual location and strictly positive t scale in normalized units.
    return p[...,0],.05+F.softplus(p[...,6])


def objective(p,y,c,aux=True):
    mu,sigma=law(p)
    df=c['student_df']
    e=mu-y[...,0]
    nll=sigma.log()+.5*(df+1)*torch.log1p((e/sigma).square()/df)
    loss=nll+c['mse_weight']*e.square()
    if aux:
        mask=y[...,8:13]
        extra=((p[...,1:6]-y[...,1:6]).square()*mask).sum(-1)/mask.sum(-1).clamp_min(1.)
        loss=loss+c['aux_weight']*extra
    return loss.mean(1)


def training_loss(w,spatial,jepa,x,v,r,y,c):
    online,latent,p=forward(w,spatial,x,v,r)
    supervised=objective(p,y,c)
    if jepa is None:
        return supervised,latent
    target=mlp(w,'target',y)
    n=v.sum((1,2))[:,None]
    center=(online*v[...,None]).sum((1,2))/n
    var=((online-center[:,None,None,:]).square()*v[...,None]).sum((1,2))/n
    penalty=F.relu(1.-var.clamp_min(1.e-16).sqrt()).mean(-1)
    pre=(target-latent).square().mean((1,2))+.1*penalty
    return torch.where(jepa,pre,supervised),latent


@torch.no_grad()
def infer(w,spatial,data,idx,c,score=False):
    stack=[]
    for j in idx.split(256):
        index=j.expand(len(spatial),-1)
        _,_,p=forward(w,spatial,data['x'][index],data['valid'][index],data['r'][index])
        stack.append(p)
    pred=torch.cat(stack,1)
    if score:
        return objective(pred,data['y'][idx.expand(len(spatial),-1)],c,aux=False)
    loc,scale=law(pred)
    depth=(data['anchor'][idx][None,:]+c['correction_m']*loc).clamp_min(0.)
    return depth.cpu().numpy(),(c['correction_m']*scale).cpu().numpy()


def train(data,tuning,c,out,commit,device):
    start=time.monotonic()
    seeds=c['seeds']
    keys=[(s,name) for s in seeds for name in NEW]
    datasets=[{k:torch.as_tensor(v,device=device) for k,v in d.items()} for d in data]
    tr,va,te=datasets
    valid=torch.as_tensor(np.flatnonzero(tuning),device=device)
    w,spatial,jepa=initialize(seeds,c['hidden'],device,n=7)
    best={k:v.detach().clone() for k,v in w.items()}
    minimum=torch.full((len(keys),),torch.inf,device=device)
    rng=[np.random.default_rng(s) for s in seeds]
    rows=[]
    for phase in ['warmup','supervised']:
        warm=phase=='warmup'
        if not warm:
            with torch.no_grad():
                for k in w:
                    if k.startswith('head.'):
                        w[k][jepa]=best[k][jepa]
        opt=torch.optim.AdamW([v for v in w.values() if v.requires_grad],lr=c['lr'],fused=device=='cuda')
        for ep in range(1,c[phase]+1):
            draws=np.stack([r.integers(len(tr['y']),size=(c['steps_per_epoch'],c['batch'])) for r in rng],1)
            total=0
            for ix in torch.as_tensor(draws,device=device).repeat_interleave(len(NEW),dim=1):
                opt.zero_grad(set_to_none=True)
                loss,z=training_loss(w,spatial,jepa if warm else None,
                           tr['x'][ix],tr['valid'][ix],tr['r'][ix],tr['y'][ix],c)
                loss.sum().backward()
                clip_and_update(w,opt)
                total=total+loss.detach()
            val=infer(w,spatial,va,valid,c,True)
            stats=torch.stack([total/len(draws),val,z.detach().std(1,unbiased=False).mean(-1)],1).cpu().numpy()
            if not np.isfinite(stats).all():
                raise ArithmeticError('Unstable model')
            for (seed,model),(loss,score,std) in zip(keys,stats):
                rows.append(dict(seed=seed,model=model,phase=phase,epoch=ep,loss=loss,validation=score,dispersion=std))
            if not warm:
                with torch.no_grad():
                    improve=val<minimum
                    for k in w:
                        best[k][improve]=w[k][improve]
                    minimum=torch.minimum(minimum,val)
            pd.DataFrame(rows).to_csv(out/'history.csv',index=False)
            torch.save(dict(weights=w,optimizer=opt.state_dict(),phase=phase,epoch=ep,keys=keys,best=best,
                       minima=minimum,rng=[r.bit_generator.state for r in rng]),out/'latest.pt')
            commit()
        print(phase,'elapsed',round(time.monotonic()-start,2),flush=True)
    torch.save(dict(keys=keys,weights=best,minimum=minimum),out/'best.pt')
    pred={}
    for name,d in [('valid',va),('test',te)]:
        mu,s=infer(best,spatial,d,torch.arange(len(d['y']),device=device),c)
        assert np.isfinite(mu).all() and np.isfinite(s).all() and (s>0).all()
        pred[name+'_pred']=mu
        pred[name+'_scale']=s
    np.savez(out/'pred.npz',**pred,tune=tuning,seeds=seeds,methods=NEW)
    commit()
    return dict(elapsed=time.monotonic()-start,fits=len(keys),validation=int(tuning.sum()),
                calibration=int((~tuning).sum()),test=len(te['y']))
