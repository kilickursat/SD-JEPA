"""Source checks and strictly location-only candidate identification."""
import json
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.spatial import cKDTree
from .geo import gaps_for_line, xy
from .corridor import choose_windows, checked, sha
from .cv_neural import CORRIDOR_MODES


def paths(base,c):
    prev=base/'runs'/c['previous']
    checked(prev/c['score_stage']/'manifest.json',c['score_digest'])
    stages=json.loads((prev/c['score_stage']/'manifest.json').read_text())['summary']['stages']
    mapped={}
    for stage,digest in stages.items():
        folder=prev/stage
        checked(folder/'manifest.json',digest)
        files=json.loads((folder/'manifest.json').read_text())['files']
        for f,h in files.items():
            checked(folder/f,h)
        mapped[stage.split('-')[0]]=folder
    return mapped


def read_rows(base,table,ids,cols):
    name='koreageotechdb_'+table+'_v1.0.csv'
    f=base/'sources/19777659/raw'/name
    schema=json.loads(Path('/root/configs/schema.json').read_text())
    checked(f,schema['sha256'][name])
    it=pd.read_csv(f,usecols=['STID']+cols,dtype={'STID':str},chunksize=90000,keep_default_na=False)
    return pd.concat([d[d.STID.isin(ids)] for d in it],ignore_index=True)


def summary(x):
    x=np.array(x,float)
    x=x[np.isfinite(x)]
    if not len(x):
        return dict(n=0)
    return dict(n=len(x),low=float(x.min()),median=float(np.median(x)),high=float(x.max()))


def inspect_failure(base,p):
    prep=p['prepare']
    q=pd.read_csv(prep/'queries.csv',dtype={'project':str})
    q=q[(q.role==2)&q.paired].reset_index(drop=True)
    t=np.load(prep/'truth.npz')
    n=np.load(p['fit']/'pred.npz')
    b=np.load(p['baselines']/'pred.npz')
    for z in (n,b,t):
        assert np.array_equal(z['i'],q.i) and np.array_equal(z['g'],q.g)
    assert list(n['modes'])==CORRIDOR_MODES
    y=t['bedrock'].astype(float)
    nn=n['pred'].reshape(len(n['seeds']),len(n['modes']),len(y))[:,0,:].astype(float)
    q['sq']=np.mean((nn-y)**2,0)
    sub=q[(q.sides==1)&(q.gap_m==100)]
    scores=sub.groupby('project').sq.sum()
    sel=sub[sub.project==scores.idxmax()]
    frac=float(scores.max()/scores.sum())
    assert abs(frac-.8900932593395637)<1e-6
    sites=pd.read_csv(prep/'sites.csv',dtype=str)
    masks=pd.read_csv(prep/'masks.csv',dtype={'project':str})
    sup=masks[(masks.project==scores.idxmax())&(masks.kind=='support')]
    ids=set(sites.site_id.loc[list(sel.i)+list(sup.i)])
    source=read_rows(base,'site',ids,['BRDPG','BBOT','STRE','LREC','SREC','VREC']).set_index('STID')
    layers=read_rows(base,'layer',ids,['LTOP','LBOT','LTYP','LRE'])
    first=layers[ layers.LTYP.isin(['SR','MR','HR']) ].groupby('STID').LTOP.min().reindex(source.index)
    last=layers.groupby('STID').LBOT.max().reindex(source.index)
    raw=source.BRDPG.replace(-999,np.nan)
    a=np.load(prep/'episodes.npz')
    training=a['values'][a['split']==0,0]
    obs=raw.loc[sites.site_id.loc[sel.i]]
    np.testing.assert_allclose(obs,y[sel.index],atol=.0001)
    context=raw.loc[sites.site_id.loc[sup.i]]
    np.testing.assert_allclose(context,a['values'][sup.i,0],atol=.0001,equal_nan=True)
    finite=training[np.isfinite(training)]
    return dict(query=summary(obs),support=summary(context),support_holes=len(context),
         mean_sdjepa=float(nn[:,sel.index].mean()),mean_truth=float(obs.mean()),
         mean_idw=float(b['pred'][sel.index,list(b['names']).index('idw')].mean()),
         max_error_share=frac,nearest_m=summary(sel.nearest_m),
         training_range=summary(training),training_p99=float(np.quantile(finite,.99)),
         observed_above_training_p99=int((obs>np.quantile(finite,.99)).sum()),
         unique_records=int(len(source)),unreached=int(raw.isna().sum()),
         first_rock_matches=int(np.isclose(first,raw,atol=.001,equal_nan=True).sum()),
         termination_matches=int(np.isclose(last,source.BBOT,atol=.001).sum()),
         too_deep=int((raw>source.BBOT).sum()),bad_layers=int((layers.LRE!='O').sum()),
         qc_errors=int((source[['LREC','SREC','VREC']]>0).any(axis=1).sum()),
         positions_ok=int(source.STRE.isin(['O','C']).sum()))


def geometry(base,c,p,out):
    geo=base/'runs'/c['geographic']
    checked(geo/'artifacts.json',c['geographic_digest'])
    files=json.loads((geo/'artifacts.json').read_text())
    for name in ['reserve.csv','partition.csv','config.json','frozen.json']:
        checked(geo/name,files[name])
    ids=dict(site_id=str,project_id=str)
    reserve=pd.read_csv(geo/'reserve.csv',dtype=ids)
    assert set(reserve)=={'x','y','site_id','project_id','block'}
    cfg=json.loads((geo/'config.json').read_text())['virtual']
    dev=pd.read_csv(geo/'partition.csv',dtype=ids)
    dev=dev[dev.fold>=0]
    for col in ['site_id','project_id','block']:
        assert not set(reserve[col])&set(dev[col])
    ls=[]
    for project,part in reserve.groupby('project_id',sort=True):
        if len(part)<cfg['min_sites']:
            continue
        shape=gaps_for_line(xy(part),cfg)
        if shape is None:
            continue
        idx,s,t=shape
        ls.append(pd.DataFrame(dict(project=project,site_id=part.site_id.to_numpy()[idx],s_m=s,offset_m=t)))
    conf=json.loads((p['prepare']/'config.json').read_text())
    conf['split_seed']=c['seed']
    windows=choose_windows(reserve,pd.concat(ls),conf,assign_roles=False) if ls else []
    rows=[]
    counts=[]
    for m in windows:
        for kind in ('queries','support','buffer'):
            for r in m[kind]:
                rows.append(dict(project=m['project'],i=int(r),kind=kind,g=m['g'],s=m['s'][r],
                                 offset=m['offset'][r],cx=m['center'][0],cy=m['center'][1]))
        counts.append(dict(gap_m=conf['gaps_m'][m['g']],sides=m['geometric_sides'],queries=len(m['queries'])))
    mask=pd.DataFrame(rows,columns=['project','i','kind','g','s','offset','cx','cy'])
    assert mask.i.is_unique
    mask.to_csv(out/'reserve_masks.csv',index=False)
    if counts:
        counts=pd.DataFrame(counts).groupby(['gap_m','sides']).agg(projects=('queries','size'),
                                    sites=('queries','sum')).reset_index().to_dict('records')
    return dict(candidate_sites=len(reserve),projects=reserve.project_id.nunique(),blocks=reserve.block.nunique(),
                lines=len(ls),windows=len(windows),geometry=counts,mask_sha=sha(out/'reserve_masks.csv'),
                positions_sha=files['reserve.csv'])
