"""Profile metrics and bedrock calibration learned solely on validation data."""
import json
import math
import torch
import numpy as np
import pandas as pd
from .cv_neural import forward
from .cv_base import grouped,estimate
from .corridor_base import samples,predict
from .profiles import load_arrays
from .train import MODES
from .data import save_json

METHODS=['idw','selected_kriging','sdjepa','supervised_spatial','fallback']
GAP_METHODS=METHODS+['cokriging']


def profile_metrics(root,c,out):
    rows=[]; classes=[]; contacts=[]; details=[]
    for task in ['layer','spt']:
        folder=root/'develop'
        z=load_arrays(folder,task)
        true=np.load(folder/(task+'_truth.npz'))
        base=np.load(folder/(task+'_base.npy'))
        net=np.load(root/'fit'/task/'pred.npz')
        idx=np.flatnonzero(z['role']==2)
        assert np.array_equal(net['rows'],idx) and list(net['keys'])==MODES and list(net['seeds'])==c['seeds']
        i=z['i'][idx]
        d=true['depth']
        y=true['truth'].astype(int)
        assert (true['site']==i).all() and np.allclose(d,z['d'][idx])
        preds=net['pred'].reshape(len(c['seeds']),4,len(idx),-1)
        methods=dict(idw=base[0:1],ordinary=base[1:2],**{m:preds[:,j] for j,m in enumerate(MODES)})
        masks=dict(all=np.ones(len(d),bool),shallow=d<=5,mid=(d>5)&(d<=10),deep=d>10,
                   gap100=z['g'][idx]==0,gap200=z['g'][idx]==1)
        if task=='spt':
            masks['no_PR']=true['clean']
        else:
            masks['thin']=true['thin']
        for name,ps in methods.items():
            if task=='layer':
                assert (ps>=0).all() and np.allclose(ps.sum(-1),1,atol=1.e-5)
            for subset,m in masks.items():
                if not m.any():
                    continue
                metrics=[]
                for seed,p in enumerate(ps):
                    if task=='layer':
                        lab=p.argmax(1)
                        cm=np.bincount(y[m]*9+lab[m],minlength=81).reshape(9,9)
                        recall=np.diag(cm)/np.maximum(1,cm.sum(1))
                        f1=2*np.diag(cm)/np.maximum(1,cm.sum(0)+cm.sum(1))
                        stats=dict(macro_f1=float(f1[cm.sum(1)>0].mean()),accuracy=(lab[m]==y[m]).mean(),
                              brier=((np.eye(9)[y[m]]-p[m])**2).sum(1).mean())
                        if subset=='all':
                            for k,key in enumerate(c['classes']):
                                classes.append(dict(method=name,replica=seed,code=key,n=cm[k].sum(),
                                           recall=recall[k] if cm[k].sum() else np.nan,f1=f1[k]))
                            pair=np.flatnonzero((np.diff(i)==0)&np.isclose(np.diff(d),1.))
                            observed=y[pair]!=y[pair+1]
                            flagged=lab[pair]!=lab[pair+1]
                            tp=int((observed&flagged).sum())
                            contacts.append(dict(method=name,replica=seed,pairs=len(pair),
                              observed=int(observed.sum()),detected=int(flagged.sum()),tp=tp,
                              recall=tp/max(1,observed.sum()),precision=tp/max(1,flagged.sum()),
                              f1=2*tp/max(1,observed.sum()+flagged.sum())))
                    else:
                        e=p[m,0]-y[m]
                        stats=dict(mse=np.mean(e**2),mae=np.mean(abs(e)),bias=np.mean(e))
                    metrics.append(stats)
                    if subset=='all':
                        details.append(dict(task=task,method=name,seed=c['seeds'][seed] if len(ps)>1 else -1,**stats))
                agg=pd.DataFrame(metrics).mean().to_dict()
                if 'mse' in agg:
                    agg['rmse']=np.sqrt(agg['mse'])
                rows.append(dict(task=task,subset=subset,method=name,n=m.sum(),sites=len(np.unique(i[m])),
                                  projects=len(np.unique(z['project'][idx][m])),**agg))
    pd.DataFrame(rows).to_csv(out/'profiles.csv',index=False)
    pd.DataFrame(details).to_csv(out/'profile_seeds.csv',index=False)
    pd.DataFrame(contacts).groupby('method').mean().drop(columns='replica').to_csv(out/'contacts.csv')
    pd.DataFrame(classes).groupby(['method','code']).mean().drop(columns='replica').to_csv(out/'classes.csv')


@torch.no_grad()
def neural(folder,a,i,g):
    # Use only context rows; no query answers enter features.
    state=torch.load(folder/'best.pt',map_location='cpu',weights_only=True)
    keys=state['keys']
    needed=['sdjepa','supervised_spatial']
    take=[j for j,(_,m) in enumerate(keys) if m in needed]
    assert [keys[j][1] for j in take]==needed*5
    w={k:x[take] for k,x in state['weights'].items()}
    pred=[]
    for t in range(0,len(i),128):
        sl=slice(t,t+128)
        ctx=a['ix'][i[sl],g[sl]]
        valid=ctx>=0
        v=a['values'][ctx]
        f=np.concatenate([np.nan_to_num((v-a['mu'])/a['sd']),np.isfinite(v)],-1)*valid[:,:,None]
        r=(a['pos'][ctx]-a['pos'][i[sl],None,:])/1000.*valid[...,None]
        r=np.concatenate([r,np.linalg.norm(r,axis=-1,keepdims=True)],-1)
        args=[torch.as_tensor(x).unsqueeze(0).expand(len(take),*x.shape) for x in [f.astype('float32'),valid,r.astype('float32')]]
        p=forward(w,torch.ones((len(take),1,1)),*args)[2]
        depth=(p[:,:,0]*float(a['sd'][0])+float(a['mu'][0])).clamp_min(0).numpy()
        pred.append(depth.reshape(5,2,-1).astype(float))
    return np.concatenate(pred,axis=2)


def bedrock(p,a,q):
    meta=json.loads((p['baselines']/'manifest.json').read_text())['summary']
    pars=meta['settings']
    corr=pd.read_csv(p['baselines']/'correlation.csv').to_numpy()
    i=q.i.to_numpy()
    g=q.g.to_numpy()
    net=neural(p['fit'],a,i,g).mean(0)
    r=q[['project','gap_m','sides','euclidean_span_m','nearest_m','cluster']].reset_index(drop=True).copy()
    r['sdjepa'],r['supervised_spatial']=net
    r['idw']=estimate(grouped(a,i,g,0),len(i),pars['idw'])
    for label,key in [('selected_kriging',meta['selected_kriging']),('cokriging','cokriging')]:
        r[label]=predict(samples(a,i,g,key=='cokriging'),corr,a['mu'][0],a['sd'][0],pars[key])
    r['fallback']=np.where(r.sides==1,r.idw,r.sdjepa)
    assert np.isfinite(r[GAP_METHODS].to_numpy()).all()
    return r


def threshold(df,distance,step=100):
    # Spacing is measured in metres. Bands are half open.
    rows=[]
    valid=df[df[distance].notna()].copy()
    valid['squared']=(valid.idw-valid.truth)**2
    for k,m in valid.groupby(np.floor(valid[distance]/step).astype(int)):
        mse=m.squared.mean()
        r=dict(from_m=int(k*step),below_m=int((k+1)*step),sites=len(m),projects=m.project.nunique(),
               idw_mse=mse,required_reduction=np.nan)
        if rows:
            last=rows[-1]
            if (last['below_m']==r['from_m'] and min(r['projects'],last['projects'])>=5
                  and mse>last['idw_mse']):
                r['required_reduction']=1-last['idw_mse']/mse
        rows.append(r)
    return pd.DataFrame(rows)


def calibrate(valid,methods,nominal,by_support=True):
    q={}
    for side,part in valid.groupby('sides') if by_support else [(0,valid)]:
        q[str(side)]={}
        for name in methods:
            scores=abs(part[name]-part.truth).groupby(part.project).max().sort_values()
            k=math.ceil((len(scores)+1)*nominal)
            if k>len(scores):
                raise ValueError('Underpowered calibration')
            q[str(side)][name]=float(scores.iloc[k-1])
    return q


def metrics(d,calibration,methods,kind,nominal):
    rows=[]
    for group in ['all','both','one','both100','both200','one100','one200']:
        m=d
        if group!='all':
            m=m[m.sides==(2 if group.startswith('both') else 1)]
            if group[-1]=='0':
                m=m[m.gap_m==int(group[-3:])]
        if m.empty:
            continue
        for name in methods:
            q=np.array([calibration[str(s)][name] for s in m.sides])
            lower=np.maximum(m[name]-q,0.)
            upper=m[name]+q
            miss=np.maximum(lower-m.truth,0)+np.maximum(m.truth-upper,0)
            hit=miss==0
            e=m[name]-m.truth
            rows.append(dict(study=kind,group=group,method=name,n=len(m),projects=m.project.nunique(),
                       rmse=np.sqrt((e**2).mean()),mae=abs(e).mean(),bias=e.mean(),coverage=hit.mean(),
                       project_coverage=hit.groupby(m.project).all().mean(),width=(upper-lower).mean(),
                       interval_score=(upper-lower+2*miss/(1-nominal)).mean()))
    return pd.DataFrame(rows)


def review(p,root,c,out):
    profile_metrics(root,c,out)
    prep=p['prepare']
    q=pd.read_csv(prep/'queries.csv',dtype={'project':str})
    with np.load(prep/'episodes.npz') as z:
        a=dict(z)
    frames=[]
    for role in (1,2):
        part=q[(q.role==role)&q.paired]
        r=bedrock(p,a,part)
        if role==1:
            r['truth']=a['values'][part.i,0]
            val=r
        else:
            answers=np.load(prep/'truth.npz')
            assert np.array_equal(answers['i'],part.i)
            r['truth']=answers['bedrock']
            test=r
            s=np.load(p['fit']/'pred.npz')
            np.testing.assert_allclose(test.sdjepa,s['pred'][::8].mean(0),rtol=0.0002,atol=.003)
    cal=calibrate(val,GAP_METHODS,c['nominal_coverage'])
    save_json(out/'calibration.json',cal)
    threshold(val[val.sides==2],'euclidean_span_m').to_csv(out/'distance_targets.csv',index=False)
    by=[]
    for k,part in test[test.sides==2].groupby(np.floor(test.loc[test.sides==2,"euclidean_span_m"]/100).astype(int)):
        err=(part.idw-part.truth)**2
        by.append(dict(from_m=100*k,sites=len(part),projects=part.project.nunique(),
                    idw_rmse=np.sqrt(err.mean()),sdjepa_rmse=np.sqrt(((part.sdjepa-part.truth)**2).mean()),
                    gain=1-((part.sdjepa-part.truth)**2).mean()/err.mean() if err.mean()>0 else np.nan))
    pd.DataFrame(by).to_csv(out/'spacing.csv',index=False)
    res=metrics(test,cal,GAP_METHODS,'development',c['nominal_coverage'])
    res.to_csv(out/'uncertainty.csv',index=False)
    return dict(valid=len(val),test=len(test))
