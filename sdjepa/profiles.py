"""Conditional vertical prediction on development corridors. All arrays remain on Modal."""
import itertools
import numpy as np
import pandas as pd
from .study import read_rows
from .corridor import training_contexts
from .data import save_json


def depth_labels(layers,ns,c):
    z=layers[layers.LRE=='O']
    ids=z.row.to_numpy()
    top=z.LTOP.to_numpy(float)
    bot=z.LBOT.to_numpy(float)
    ty=pd.Categorical(z.LTYP,categories=c['classes']).codes
    labels=np.full((ns,len(c['depths'])),-1,np.int8)
    thin=np.zeros_like(labels,bool)
    for k,d in enumerate(c['depths']):
        ok=(top<=d)&(bot>d)&(top>=0)&(ty>=0)
        ii=ids[ok]
        unique=np.bincount(ii,minlength=ns)[ii]==1
        labels[ii[unique],k]=ty[ok][unique]
        thin[ii[unique],k]=((bot-top)[ok][unique]<1.)
    return labels,thin


def nearest_tests(site,depth,values,ctx,d,tol):
    key=site*100.+depth
    assert (np.diff(key)>0).all()
    pos=np.searchsorted(key,ctx*100.+d[:,None])
    lo=np.maximum(pos-1,0)
    hi=np.minimum(pos,len(key)-1)
    q=ctx*100.+d[:,None]
    idx=np.where(abs(key[lo]-q)<=abs(key[hi]-q),lo,hi)
    valid=(ctx>=0)&(site[idx]==ctx)&(abs(depth[idx]-d[:,None])<=tol+1.e-8)
    return np.where(valid,values[idx],-1),np.where(valid,depth[idx],0.)


def build_profiles(base,p,c,out):
    conf=__import__('json').loads((p['prepare']/'config.json').read_text())
    prep=p['prepare']
    sites=pd.read_csv(prep/'sites.csv',dtype={'project_id':str,'site_id':str})
    with np.load(prep/'episodes.npz') as z:
        pos=z['pos']
        train=z['split']==0
    sites['x'],sites['y']=pos.T
    masks=pd.read_csv(prep/'masks.csv',dtype={'project':str})
    ix=np.full((len(sites),2,conf['k']),-1,np.int32)
    training_contexts(sites,train,ix,conf,geometry_only=True)
    role=np.where(train,0,3)
    selected=train.copy()
    selections=[]
    for project,g in masks.groupby('project'):
        j=g.i[g.kind=='support'].to_numpy()
        selected[j]=True
        for r in g[g.kind=='queries'].itertuples():
            selected[r.i]=True
            role[r.i]=r.role
            js=j[np.argsort(np.linalg.norm(pos[j]-pos[r.i],axis=1),kind='stable')]
            ix[r.i,r.g,:len(j)]=js
            selections.append((r.i,r.g))
    train_i,train_g=np.where((ix[:,:,0]>=0)&train[:,None])
    i,g=np.concatenate([np.column_stack([train_i,train_g]),np.array(selections)]).T
    ctx=ix[i,g]
    for r in (0,1,2):
        part=ctx[role[i]==r]
        assert (role[part[part>=0]]==(0 if r==0 else 3)).all()
    sid=sites.site_id
    loc=dict(zip(sid[selected],sites.index[selected]))
    layers=read_rows(base,'layer',set(loc),['LRE','LTYP','LTOP','LBOT'])
    layers['row']=layers.STID.map(loc)
    y,thin=depth_labels(layers,len(sites),c)
    assert set(np.unique(y[train]))>=set(range(len(c['classes'])))
    raw=read_rows(base,'spt',set(loc),['SRE','DEPTH','N','PEN'])
    raw['row']=raw.STID.map(loc)
    pr=np.zeros(len(sites),bool)
    pr[raw.loc[raw.SRE.str.contains('PR'),'row']]=True
    for k in ['DEPTH','N','PEN']:
        raw[k]=pd.to_numeric(raw[k],errors='coerce')
    ok=(raw.SRE=='O')&(raw.PEN==30)&raw.N.between(1,49)&raw.DEPTH.between(0,c['depth_max_m'],inclusive='right')
    spt=raw[ok].drop_duplicates(['row','DEPTH'],keep=False).sort_values(['row','DEPTH'])
    ids=spt.row.to_numpy()
    depths=spt.DEPTH.to_numpy(float)
    n=spt.N.to_numpy(float)
    scale=n[train[ids]]
    project=pd.factorize(sites.project_id,sort=True)[0]
    info=dict(raw_tests=len(raw),eligible_tests=len(n),eligible_layers=int((y>=0).sum()),
              spt_mu=scale.mean(),spt_sd=scale.std(),pr_sites=int(pr.sum()))
    rows=[]
    for task in ('layer','spt'):
        if task=='layer':
            src,k=np.where(y[i]>=0)
            d=np.asarray(c['depths'])[k]
            target=y[i[src],k]
            short=thin[i[src],k]
        else:
            v=pd.DataFrame(dict(site=i,src=np.arange(len(i)))).merge(
                pd.DataFrame(dict(site=ids,d=depths,target=n)),on='site',how='inner')
            src,d,target=v.src.to_numpy(),v.d.to_numpy(),v.target.to_numpy()
            short=np.zeros(len(src),bool)
        buf=[]
        for a in range(0,len(src),20000):
            sl=slice(a,a+20000)
            near=ctx[src[sl]]
            if task=='layer':
                vals=np.where(near>=0,y[near,k[sl,None]],-1)
                dep=np.broadcast_to(d[sl,None],vals.shape)
            else:
                vals,dep=nearest_tests(ids,depths,n,near,d[sl],c['spt_tolerance_m'])
            keep=(vals>=0).any(1)
            order=np.argsort(vals[keep]<0,axis=1,kind='stable')
            vals=np.take_along_axis(vals[keep],order,1)
            ind=np.take_along_axis(near[keep],order,1)
            dep=np.take_along_axis(dep[keep],order,1)
            good=vals>=0
            buf.append((src[sl][keep],d[sl][keep],target[sl][keep],short[sl][keep],
                        np.where(good,ind,-1).astype(np.int32),vals.astype(np.int8),dep.astype(np.float32)))
        at,depth,truth,th,nb,x,zd=map(np.concatenate,zip(*buf))
        r=i[at]
        rrole=role[r]
        assert (x[:,0]>=0).all() and (nb[:,0]>=0).all()
        clean=(~pr[r])&~((nb>=0)&pr[nb]).any(1)
        for code in [0,1,2]:
            m=rrole==code
            rows.append(dict(task=task,role=code,eligible=int((role[i[src]]==code).sum()),paired=int(m.sum()),
                             sites=len(np.unique(r[m])),projects=len(np.unique(project[r[m]]))))
        test=rrole==2
        np.savez(out/(task+'_truth.npz'),truth=truth[test],thin=th[test],clean=clean[test],site=r[test],depth=depth[test])
        np.savez(out/(task+'.npz'),i=r,g=g[at],ctx=nb,x=x,zd=zd,d=depth.astype(np.float32),
                 y=np.where(test,-1,truth),role=rrole,project=project[r],pos=pos)
        print(task,rows[-3:],flush=True)
    pd.DataFrame(rows).to_csv(out/'profile_counts.csv',index=False)
    save_json(out/'profile_info.json',info)
    return rows


def baseline(a,task):
    # Ordinary kriging of raw indicators. Apply the same weights to all categories.
    names=['idw','ordinary']
    grids=[list(itertools.product([1.,1.5,2.,3.],[4,8,24])),
           list(itertools.product([50.,150.,350.,800.],[.01,.15,.5]))]
    def compute(role,grid):
        keep=np.flatnonzero(a['role']==role)
        nb=a['ctx'][keep]
        count=(nb>=0).sum(1)
        res=np.zeros((len(grid),len(keep),9 if task=='layer' else 1),float)
        for n in np.unique(count):
            rows=np.flatnonzero(count==n)
            for start in range(0,len(rows),1024):
                take=rows[start:start+1024]
                query=keep[take]
                p=a['pos'][nb[take,:n]]-a['pos'][a['i'][query],None,:]
                dist=np.linalg.norm(p,axis=2)
                pair=np.linalg.norm(p[:,None,:,:]-p[:,:,None,:],axis=3)
                v=a['x'][query,:n]
                y=np.eye(9)[v] if task=='layer' else v[...,None].astype(float)
                for k,(s,t) in enumerate(grid):
                    if s<=3:
                        w=np.maximum(dist,1.e-8)**(-s)
                        w[:,int(t):]=0
                        w/=w.sum(1,keepdims=True)
                    else:
                        cov=np.exp(-pair/s)+(t+1.e-7)*np.eye(n)
                        rhs=np.stack([np.exp(-dist/s),np.ones_like(dist)],axis=-1)
                        sol=np.linalg.solve(cov,rhs)
                        u,vv=sol[:,:,0],sol[:,:,1]
                        w=u+vv*((1-u.sum(1))/vv.sum(1))[:,None]
                    pred=np.einsum('bn,bnc->bc',w,y)
                    if task=='layer':
                        pred=np.maximum(pred,0)
                        pred/=pred.sum(1,keepdims=True)
                    else:
                        pred=np.clip(pred,1.,49.)
                    res[k,take]=pred
        assert np.isfinite(res).all()
        return res
    vy=a['y'][a['role']==1].astype(int)
    truth=np.eye(9)[vy] if task=='layer' else vy[:,None]
    settings=[]
    rows=[]
    for name,grid in zip(names,grids):
        val=compute(1,grid)
        loss=((val-truth[None,:,:])**2).sum(-1).mean(1)
        win=np.argmin(loss)
        settings.append(grid[win])
        for j,choice in enumerate(grid):
            rows.append(dict(task=task,method=name,parameters=str(choice),validation_loss=loss[j],
                             selected=j==win))
    return compute(2,settings),rows


def load_arrays(folder,task):
    with np.load(folder/(task+'.npz')) as z:
        return dict(z)
