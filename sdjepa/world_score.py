"""One-time forecasts and held-out spatial distribution comparisons."""
import json
import numpy as np
import pandas as pd
import torch
from .world import MODES,infer,baseline,ensemble,condition,dist
from .corridor import sha
from .data import save_json
from .residual_score import bands

METHODS=MODES+['idw','ordinary']
SETS=['cal','dev','external']


def sd(v):
    return np.sqrt(v.diagonal(axis1=-2,axis2=-1))


def factors(y,m,v,levels):
    # One row per project, fixed set of evaluated targets.
    z=np.nanmax(np.abs(y-np.maximum(0,m))/sd(v),axis=1)
    assert np.isfinite(z).all()
    ranks=np.ceil((len(z)+1)*np.array(levels)).astype(int)
    assert max(ranks)<=len(z)
    return np.sort(z)[ranks-1]


def freeze(prep,check,fit,out,c,commit):
    models=torch.load(fit/'models.pt',map_location='cpu',weights_only=True)
    choices=json.loads((check/'choices.json').read_text())
    assert len(models)==len(MODES)*len(c['seeds'])
    for role in SETS:
        x=dict(np.load(prep/(role+'.npz')))
        f=infer(prep,choices,models,role,c)
        pre={}
        for name,(mu,cov,p) in f.items():
            pre[name+'_mean']=mu;pre[name+'_cov']=cov;pre[name+'_class']=p
        for name in ['idw','ordinary']:
            pre[name+'_mean'],pre[name+'_cov']=baseline(x,None,name,choices[name],choices['variance'])
        np.savez(out/(role+'_prior.npz'),**pre)
    # No reveal values have been read when the forecasts are first committed.
    save_json(out/'prior.json',{p.name:sha(p) for p in out.glob('*_prior.npz')})
    commit()
    schedules=[]
    for role in SETS:
        x=dict(np.load(prep/(role+'.npz')))
        reveal=np.load(prep/(role+'_labels.npz'))['y'][:,0].copy()
        prior=np.load(out/(role+'_prior.npz'))
        forecast={}
        for name in METHODS:
            mu=prior[name+'_mean'];cov=prior[name+'_cov']
            if name in MODES:
                pairs=[(name,*ensemble(mu,cov))]+[(name+'_'+str(seed),m,v) for seed,m,v in zip(c['seeds'],mu,cov)]
                for tag,m,v in pairs:
                    pred=[(m[:,1:],v[:,1:,1:]),condition(m,v,reveal)]
                    forecast[tag+'_m']=np.stack([k[0] for k in pred])
                    forecast[tag+'_v']=np.stack([k[1] for k in pred])
            else:
                m,v=baseline(x,reveal,name,choices[name],choices['variance'])
                forecast[name+'_m']=np.stack([mu,m]);forecast[name+'_v']=np.stack([cov,v])
        for key,val in forecast.items():
            assert np.isfinite(val).all()
            if key.endswith('_v'):
                assert np.linalg.eigvalsh(val).min()>0
                if role=='cal':
                    name=key[:-2]
                    for k,state in enumerate(['before','after']):
                        y=np.load(prep/'cal_labels.npz')['y'][:,1:]
                        for level,factor in zip(c['levels'],factors(y,forecast[name+'_m'][k],val[k],c['levels'])):
                            schedules.append(dict(method=name,state=state,nominal=level,factor=factor,projects=len(y)))
        np.savez(out/(role+'_forecasts.npz'),**forecast)
    pd.DataFrame(schedules).to_csv(out/'calibration.csv',index=False)
    return dict(prior=sha(out/'prior.json'),calibration=sha(out/'calibration.csv'))


def sample(m,v,noise):
    return np.maximum(0,m[:,None,:]+noise@np.linalg.cholesky(v).transpose(0,2,1))


def variogram(draw,y):
    a,b=np.triu_indices(y.shape[1],1)
    target=np.sqrt(abs(y[:,a]-y[:,b]))
    simulated=np.sqrt(abs(draw[:,:,a]-draw[:,:,b])).mean(1)
    loss=(target-simulated)**2
    n=np.isfinite(loss).sum(1)
    return np.divide(np.nansum(loss,axis=1),n,out=np.full(len(y),np.nan),where=n>0)


def paired(ref,other,groups,seed,reps):
    ok=np.isfinite(ref)&np.isfinite(other)
    unique,ix=np.unique(np.array(groups)[ok],return_inverse=True)
    n=len(unique)
    sums=np.stack([np.bincount(ix,weights=w[ok]) for w in [ref,other]],1)
    if n<5 or min(sums.sum(0))<=0:return (np.nan,)*3
    draws=np.random.default_rng(seed).integers(n,size=(reps,n))
    a,b=sums[draws].sum(1).T
    return (1-ref[ok].sum()/other[ok].sum(),*np.nanpercentile(1-a/np.where(b>0,b,np.nan),[1.25,98.75]))


def evaluate(prep,frozen,out,c):
    cal=pd.read_csv(frozen/'calibration.csv')
    rows=[]; paired_rows=[]; by=[]; distances=[]; seedrows=[]; materials=[]; spans=[]
    for role in ['dev','external']:
        df=pd.read_csv(prep/(role+'.csv'))
        assert df.project.is_unique
        y=np.load(prep/(role+'_labels.npz'))['y'][:,1:]
        x=np.load(prep/(role+'.npz'))
        d0=dist(x['qpos'][:,1:],x['upos'])
        near=np.where(x['u'][:,None,:]>=0,d0,np.inf).min(-1)
        reveal=dist(x['qpos'][:,1:],x['qpos'][:,:1])[...,0]
        data=np.load(frozen/(role+'_forecasts.npz'))
        noise=np.random.default_rng(7811).normal(size=(len(y),c['draws'],y.shape[1]))
        mask=np.isfinite(y)
        if role=='dev':
            truth=np.load(prep/'dev_labels.npz')['mat'][:,1:]
            for name in MODES:
                pred=np.load(frozen/'dev_prior.npz')[name+'_class'][:,1:]
                for i,z in enumerate(c['depths']):
                    select=(truth[:,:,i]>=0)&mask
                    p=pred[:,:,i][select]
                    code=truth[:,:,i][select]
                    if len(code):
                        materials.append(dict(method=name,depth=z,n=len(code),accuracy=(p.argmax(1)==code).mean(),
                              brier=((p-np.eye(len(c['classes']))[code])**2).sum(1).mean()))
        store={}
        for name in METHODS+[m+'_'+str(s) for m in MODES for s in c['seeds']]:
            for k,state in enumerate(['before','after']):
                m=data[name+'_m'][k];v=data[name+'_v'][k]
                point=np.maximum(0,m)
                err=point-y
                q=cal[(cal.method==name)&(cal.state==state)].sort_values('nominal')
                assert np.allclose(q.nominal,c['levels'])
                wis=.5*abs(err)
                bands_out=[]
                for lev,f in zip(q.nominal,q.factor):
                    hit,w,iscore=bands(f,sd(v),point,y,lev)
                    wis+=(1-lev)*.5*iscore
                    bands_out.append((lev,hit,w,iscore))
                wis/=len(q)+.5
                pwis=np.nanmean(wis,1)
                info=dict(country=role,method=name,state=state)
                if name not in METHODS:
                    method,seed=name.rsplit('_',1)
                    seedrows.append(dict(country=role,method=method,seed=seed,state=state,
                        wis=pwis.mean(),rmse=np.sqrt(np.nanmean(err**2))))
                    continue
                vg=variogram(sample(m,v,noise),y)
                store[name,k]=(pwis,vg,err)
                for group,ix in [('all',np.ones(len(y),bool)),('both',df.sides.to_numpy()==2),('one',df.sides.to_numpy()==1)]:
                    for lev,hit,width,iscore in bands_out:
                        sel=mask&ix[:,None]
                        rows.append(dict(**info,group=group,nominal=lev,sites=sel.sum(),projects=ix.sum(),
                              rmse=np.sqrt(np.mean(err[sel]**2)),mae=np.mean(abs(err[sel])),bias=err[sel].mean(),
                              wis=pwis[ix].mean(),project_coverage=(hit|~mask).all(1)[ix].mean(),site_coverage=hit[sel].mean(),
                              width=width[sel].mean(),interval_score=iscore[sel].mean(),joint_projects=np.isfinite(vg[ix]).sum(),
                              variogram=np.nanmean(vg[ix])))
                effective=near if not k else np.minimum(near,reveal)
                for kind,metric in [('nearest',effective),('reveal',reveal)]:
                    for lo,hi in [(0,25),(25,50),(50,100),(100,200),(200,500)]:
                        sel=mask&(metric>=lo)&(metric<hi)
                        if sel.any():
                            distances.append(dict(**info,kind=kind,from_m=lo,below_m=hi,sites=sel.sum(),
                                  rmse=np.sqrt((err[sel]**2).mean()),wis_site=wis[sel].mean()))
                for kind in ['span','chain']:
                    for lo in range(0,800,100):
                        ix=(df[kind]>=lo)&(df[kind]<lo+100)
                        if ix.any():spans.append(dict(**info,kind=kind,from_m=lo,below_m=lo+100,
                                 projects=ix.sum(),sites=mask[ix].sum(),rmse=np.sqrt(np.nanmean(err[ix]**2)),wis=pwis[ix].mean()))
        for name in METHODS:
            for key,a,b in [('post_wis',store['sdjepa',1][0],store[name,1][0]),
                            ('post_variogram',store['sdjepa',1][1],store[name,1][1]),
                            ('reveal_wis',store[name,1][0],store[name,0][0])]:
                for group in ['project','cell']:
                    skill,lo,hi=paired(a,b,df[group],945,c['bootstrap'])
                    paired_rows.append(dict(country=role,method=name,endpoint=key,cluster=group,
                         groups=df[group][np.isfinite(a)&np.isfinite(b)].nunique(),gain=skill,lo975=lo,hi975=hi))
            pre,post=store[name,0][0],store[name,1][0]
            by.append(dict(country=role,method=name,projects=len(y),improved=int((post<pre).sum()),
                           worse=int((post>pre).sum()),median_change=np.median(post-pre)))
    for name,table in [('performance',rows),('paired',paired_rows),('changes',by),('distance',distances),('spacing',spans),
                      ('seeds',seedrows),('materials',materials)]:
        pd.DataFrame(table).to_csv(out/(name+'.csv'),index=False)
    return dict(cohorts=['dev','external'],methods=len(METHODS),rows=len(rows))
