"""Outcome-blind geographic forecasts, followed by one immutable held-out analysis."""
import ast
import json
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from .study import paths
from .corridor import sha,checked,query_metadata
from .cv_base import grouped,estimate
from .study_metrics import neural,bedrock,metrics,GAP_METHODS
from .data import TARGETS,save_json
from .geo import xy,blocks

GM=['sdjepa','idw','selected_kriging','supervised_spatial']


def inputs(base,root,c):
    geo=base/'runs'/c['geographic']
    checked(geo/'artifacts.json',c['geographic_digest'])
    inv=json.loads((geo/'artifacts.json').read_text())
    for name in ['reserve.csv','config.json','frozen.json','partition.csv']:
        checked(geo/name,inv[name])
    d=pd.read_csv(geo/'reserve.csv',dtype={'site_id':str,'project_id':str})
    mask=pd.read_csv(root/'audit/reserve_masks.csv',dtype={'project':str})
    excluded=d.project_id.isin(mask.project)
    assert mask.i.is_unique and excluded[mask.i].all()
    assert np.array_equal(d.project_id.to_numpy()[mask.i],mask.project)
    return geo,inv,d,mask,excluded


def forecast(base,root,c,out):
    geo,inv,d,mask,excluded=inputs(base,root,c)
    keep=d[~excluded].copy()
    keep['cluster']=blocks(xy(keep),10000)
    forecasts=[]; distances=[]; settings=[]
    for k in range(5):
        f=geo/f'fold{k}'
        for rel in ['episodes.npz','grid.csv','baseline.json','neural/best.pt']:
            checked(f/rel,inv[f'fold{k}/'+rel])
        grid=pd.read_csv(f/'grid.csv')
        family=json.loads((f/'baseline.json').read_text())['selected'][0]
        with np.load(f/'episodes.npz') as z:
            tr=z['split']==0
            pos=z['pos'][tr]
            val=z['values'][tr]
            mu,sd=z['mu'],z['sd']
        dist,ctx=cKDTree(pos).query(xy(keep),k=24,distance_upper_bound=5000.)
        assert dist.min()>=249.999
        ctx[~np.isfinite(dist)]=-1
        ok=(ctx>=0)&np.isfinite(val[ctx,0])
        nearest=np.where(ok,dist,np.inf).min(1)
        good=ok.any(1)&((ctx>=0).sum(1)>=4)
        distances.append(nearest)
        np.savez(out/f'support{k}.npz',indices=ctx,eligible=good)
        n=len(pos)
        i=n+np.flatnonzero(good)
        g=np.zeros(len(i),int)
        # Query labels are unavailable. Only input contexts are indexed.
        a=dict(pos=np.vstack([pos,xy(keep)]),values=val,mu=mu,sd=sd,
               ix=np.vstack([np.full((n,24),-1,dtype=np.int32),ctx])[:,None,:])
        pred=np.full((len(keep),4),np.nan)
        pred[good,0],pred[good,3]=neural(f/'neural',a,i,g).mean(0)
        batch=grouped(a,i,g,0)
        for col,key in [(1,'idw'),(2,family)]:
            choices=grid[(grid.target=='BRDPG')&(grid.method==key)]
            r=choices.loc[choices.validation_mse.idxmin()]
            par=ast.literal_eval(r.params)
            pred[good,col]=estimate(batch,len(i),par)
            settings.append(dict(fold=k,method=key,params=r.params,validation_mse=r.validation_mse))
        assert np.isfinite(pred[good]).all()
        forecasts.append(pred)
    keep[GM]=np.stack(forecasts).mean(0)
    keep['nearest_m']=np.median(np.stack(distances),0)
    keep['eligible']=keep[GM].notna().all(axis=1)
    assert not set(keep.project_id)&set(mask.project)
    keep.to_csv(out/'forecast.csv',index=False)
    pd.DataFrame(settings).to_csv(out/'regional_choices.csv',index=False)
    # Exercise the complete scoring path with fictional outcomes before opening truth.
    dry=keep[keep.eligible].copy()
    dry['truth']=np.arange(len(dry))%37
    assert len(regional(dry,50)[0])==4
    run=paths(base,c)
    demo=np.random.default_rng(1).uniform(1,12,(len(d),6)).astype('float32')
    a,q=arrange(d,mask,demo,run)
    demo_pred=bedrock(run,a,q)
    demo_pred['truth']=demo[q.i,0]
    cal=json.loads((root/'review2/calibration.json').read_text())
    assert len(metrics(demo_pred,cal,GAP_METHODS,'dry',.9))
    return dict(geographic_candidates=len(keep),eligible=int(keep.eligible.sum()),
                projects=keep.project_id.nunique(),forecast_sha=sha(out/'forecast.csv'),
                mask_sha=sha(root/'audit/reserve_masks.csv'))


def arrange(d,mask,values,p):
    with np.load(p['prepare']/'episodes.npz') as z:
        mu,sd=z['mu'],z['sd']
    c=json.loads((p['prepare']/'config.json').read_text())
    pos=xy(d)
    ix=np.full((len(d),2,24),-1,int)
    rows=[]
    for project,group in mask.groupby('project'):
        m=dict(project=project,g=int(group.g.iloc[0]),role=2,center=group[['cx','cy']].iloc[0].to_numpy(),
               support=group.i[group.kind=='support'].to_numpy(),s=dict(zip(group.i,group.s)),
               offset=dict(zip(group.i,group.offset)),geometric_sides=0)
        for i in group.i[group.kind=='queries']:
            j,row=query_metadata(m,i,pos,values,c)
            ix[i,m['g'],:len(j)]=j
            rows.append(row)
    q=pd.DataFrame(rows)
    locked=np.full_like(values,np.nan)
    support=mask.i[mask.kind=='support'].to_numpy()
    locked[support]=values[support]
    assert np.isnan(locked[q.i]).all()
    return dict(values=locked,ix=ix,pos=pos,mu=mu,sd=sd),q


def resample(loss,cluster,rng,reps):
    _,index=np.unique(cluster,return_inverse=True)
    by=np.array([np.bincount(index,weights=s) for s in loss.T]).T
    draw=[]
    for j in range(0,reps,100):
        r=by[rng.integers(len(by),size=(min(reps-j,100),len(by)))].sum(1)
        draw.append(1-r[:,:1]/r)
    return np.quantile(np.vstack(draw),[.0125,.9875],axis=0)


def regional(part,reps):
    e=part[GM].to_numpy()-part.truth.to_numpy()[:,None]
    mse=(e**2).mean(0)
    rng=np.random.default_rng(310721)
    l,h=resample(e**2,part.project_id,rng,reps)
    sl,sh=resample(e**2,part.cluster,rng,reps)
    res=pd.DataFrame(dict(method=GM,sites=len(part),projects=part.project_id.nunique(),
          cells=part.cluster.nunique(),rmse=np.sqrt(mse),mae=abs(e).mean(0),bias=e.mean(0),
          gain=1-mse[0]/mse,lo975=l,hi975=h,cell_lo975=sl,cell_hi975=sh))
    rows=[]
    for a,b in [(0,500),(500,1000),(1000,2000),(2000,5001)]:
        keep=(part.nearest_m>=a)&(part.nearest_m<b)
        if keep.any():
            rows.append(dict(from_m=a,below_m=b,n=int(keep.sum()),
                    **dict(zip(GM,np.sqrt((e[keep]**2).mean(0))))))
    return res,pd.DataFrame(rows)


def evaluate(base,root,c,out):
    geo,inv,d,mask,excluded=inputs(base,root,c)
    cfg=json.loads((geo/'config.json').read_text())
    cohort=base/'runs'/cfg['pilot']/'prepared/sites.csv'
    checked(cohort,json.loads((geo/'frozen.json').read_text())['partition']['cohort_sha256'])
    ledger=pd.read_csv(geo/'partition.csv',dtype={'site_id':str,'project_id':str})
    region=pd.read_csv(root/'freeze/forecast.csv',dtype={'site_id':str,'project_id':str})
    assert np.array_equal(region.site_id,d[~excluded].site_id)
    p=paths(base,c)
    # No development data or decisions are changed after this join.
    selected=ledger.site_id.isin(set(region.site_id)|set(d.site_id[mask.i]))
    raw=pd.read_csv(cohort,skiprows=(np.flatnonzero(~selected.to_numpy())+1).tolist(),
              dtype={'site_id':str,'project_id':str})
    assert set(raw.site_id)==set(ledger.site_id[selected])
    v=raw.set_index('site_id').reindex(d.site_id)[TARGETS].to_numpy(dtype=np.float32)
    region['truth']=v[~excluded,0]
    region.to_csv(out/'regional_pairs.csv',index=False)
    paired=region[region.eligible&region.truth.notna()]
    result,bins=regional(paired,c['bootstrap_reps'])
    result.to_csv(out/'regional.csv',index=False)
    bins.to_csv(out/'regional_bins.csv',index=False)
    a,q=arrange(d,mask,v,p)
    q['paired']=q.observed&(q.sides>0)
    q.groupby(['gap_m','sides']).agg(sites=('i','size'),observed=('observed','sum'),
        paired=('paired','sum'),projects=('project','nunique')).to_csv(out/'transfer_counts.csv')
    actual=q[q.paired]
    if len(actual):
        pred=bedrock(p,a,actual)
        pred['truth']=v[actual.i,0]
        pred.to_csv(out/'transfer_pairs.csv',index=False)
        cal=json.loads((root/'review2/calibration.json').read_text())
        metrics(pred,cal,GAP_METHODS,'transfer',c['nominal_coverage']).to_csv(out/'transfer.csv',index=False)
        bins=[]
        for k,z in pred[pred.sides==2].groupby(np.floor(pred.loc[pred.sides==2,'euclidean_span_m']/100).astype(int)):
            den=((z.idw-z.truth)**2).sum()
            bins.append(dict(from_m=100*k,sites=len(z),projects=z.project.nunique(),
                        gain=1-((z.sdjepa-z.truth)**2).sum()/den if den>0 else np.nan))
        pd.DataFrame(bins,columns=['from_m','sites','projects','gain']).to_csv(out/'transfer_spacing.csv',index=False)
    info=dict(geographic_queries=len(region),observed=int(region.truth.notna().sum()),paired=len(paired),
              projects=int(paired.project_id.nunique()),median_nearest_m=float(paired.nearest_m.median()),
              corridor_queries=len(q),corridor_paired=len(actual),corridor_projects=int(actual.project.nunique()))
    save_json(out/'counts.json',info)
    return info
