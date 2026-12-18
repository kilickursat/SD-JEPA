"""Development masks and an external catalogue, all on the remote worker."""
import json
import numpy as np
import pandas as pd
from .corridor import sha
from .data import save_json


def inspect(out,c):
    import requests
    j=requests.Session()
    url=c['catalog']
    def get(path,name,params):
        r=j.get(url+path,params=params,headers={'Accept':'application/geo+json,application/json'},timeout=35)
        print(name,r.status_code,len(r.content),flush=True)
        if not r.ok:
            print(r.text[:350],flush=True)
            return None
        (out/name).write_bytes(r.content)
        return r.json()
    schema=get('/schema','schema.json',dict(f='json'))
    if schema is None:
        return dict(status='schema unavailable')
    assert schema['$defs']['BorlengdeTilBerg']['properties']['borlengdeKvalitet']['enum']==['1','2']
    opts=dict(bbox=','.join(map(str,c['bbox'])),limit=2500,f='json')
    opts['filter']="boretLengdeTilBerg.borlengdeKvalitet='2'"
    r=get('/items','page0.json',opts)
    if r is None:
        opts.pop('filter')
        r=get('/items','page0.json',opts)
    if not r or not r.get('features'):
        return dict(status='no features')
    props=r['features'][0]['properties']
    summary=dict(fields=list(props),feature_keys=list(r['features'][0]),total=r.get('numberMatched'),
                 page_size=len(r['features']),filter=opts.get('filter'))
    print(summary,flush=True)
    print('Group reference',str(props.get('undersOmr'))[:240],flush=True)
    print('Depth keys',list(props.get('boretLengdeTilBerg') or {}),flush=True)
    print('Pagination',[(k.get('rel'),k.get('href','')[-90:]) for k in r.get('links',[])][:5],flush=True)
    return summary


def snapshot(audit,out,c):
    import requests,time
    from pyproj import Transformer
    from scipy.spatial import cKDTree
    session=requests.Session()
    r=json.loads((audit/'page0.json').read_bytes())
    total=r['numberMatched']
    assert total<=40000 and len(r['features'])==1000
    rows=[]
    for offset in range(0,total,1000):
        if offset:
            opts={'bbox':','.join(map(str,c['bbox'])),'offset':offset,'limit':1000,'f':'json',
                  'filter':"boretLengdeTilBerg.borlengdeKvalitet='2'"}
            for trial in range(3):
                try:
                    res=session.get(c['catalog']+'/items',params=opts,timeout=32,
                            headers={'Accept':'application/geo+json,application/json'})
                    res.raise_for_status()
                    r=res.json()
                    break
                except (ValueError,requests.RequestException):
                    if trial==2:raise
                    time.sleep(2)
            (out/f'page{offset}.json').write_bytes(res.content)
        assert r['numberMatched']==total and len(r['features'])==min(1000,total-offset)
        for f in r['features']:
            p=f['properties']
            assert str(p['boretLengdeTilBerg.borlengdeKvalitet'])=='2'
            if not f.get('geometry') or f['geometry']['type']!='Point':continue
            lon,lat=f['geometry']['coordinates'][:2]
            assert 10.39<lon<11.26 and 59.69<lat<60.16
            rows.append(dict(fid=f['id'],lon=lon,lat=lat,project=p.get('undersOmr.1.href'),
                multiple=bool(p.get('undersOmr.2.href')),title=p.get('undersOmr.1.title'),
                owner=p.get('opphav'),datum=p.get('høydeReferanse'),z=p.get('høyde'),
                depth=p.get('boretLengdeTilBerg.borlengdeTilBerg'),end=p.get('maksBoretLengde')))
        print('Snapshot progress',offset,len(rows),flush=True)
    d=pd.DataFrame(rows)
    meta=dict(total=total,points=len(d),unique=d.fid.nunique(),grouped=int(d.project.notna().sum()),
              multiple=int(d.multiple.sum()),owners=d.owner.nunique(),references=d.datum.value_counts().head(6).to_dict())
    print(meta,flush=True)
    d=d.drop_duplicates('fid')
    d=d[d.project.notna()&~d.multiple&d.depth.ge(0)&np.isfinite(d.depth)].reset_index(drop=True)
    d['x'],d['y']=Transformer.from_crs('EPSG:4326','EPSG:25832',always_xy=True).transform(d.lon.to_numpy(),d.lat.to_numpy())
    pairs=cKDTree(d[['x','y']]).query_pairs(1.,output_type='ndarray')
    d=d.drop(index=np.unique(pairs)).reset_index(drop=True)
    meta.update(retained=len(d),projects=d.project.nunique(),close_excluded=len(np.unique(pairs)),
                usable_owner=int(d.owner.notna().sum()),groups10=int((d.groupby('project').size()>=10).sum()))
    d.to_csv(out/'norway.csv',index=False)
    return meta


def choose_support(s,js,cap):
    js=np.array(js,dtype=int)
    # Include the nearest measured hole on each available side.
    near=js[np.argsort(abs(s[js]),kind='stable')]
    if len(near)<=cap:return near
    need=[next(k for k,j in enumerate(near) if s[j]*z>0) for z in [-1,1] if np.any(s[near]*z>0)]
    return near[sorted(need+[j for j in range(len(near)) if j not in need][:cap-len(need)])]


def pick_targets(s,inside,center,cap):
    ii=inside[inside!=center]
    ii=ii[np.argsort(s[ii],kind='stable')]
    if len(ii)>cap-1:
        ii=ii[np.rint(np.linspace(0,len(ii)-1,cap-1)).astype(int)]
    return np.r_[center,ii]


def windows(pos,ids,observed,external=False):
    # Window candidates use only along-axis and lateral positions.
    p=pos[ids]
    delta=p-p.mean(0)
    axis=np.linalg.svd(delta,full_matrices=False)[2][0]
    if axis[np.argmax(abs(axis))]<0:axis=-axis
    t=delta@np.array([-axis[1],axis[0]])
    s=delta@axis
    ok=abs(t)<=50 if external else np.ones(len(s),bool)
    if ok.sum()<3:return
    for j in np.flatnonzero(ok):
        feasible=ok if external else abs(t-t[j])<=50
        ds=s-s[j]
        for gap in ([200] if external else [100,200]):
            h=gap/2
            q=np.flatnonzero(feasible&(abs(ds)<=h))
            flank=np.flatnonzero(feasible&(abs(ds)>h+25)&(abs(ds)<=h+275)&observed[ids])
            if not len(flank) or len(q)<(2 if external else 1):continue
            if not external and not observed[ids[q]].any():continue
            yield q,j,flank,gap,ds,t if external else t-t[j]


def pack(pos,y,limit,material,items,c,role,out):
    n=len(items)
    assert n>0,role
    q=np.full((n,c['cap']),-1,int)
    u=np.full((n,c['context']),-1,int)
    along=np.zeros((n,c['cap']+c['context']))
    off=along.copy()
    rows=[]
    for k,(ids,a,center,b,gap,s,t,project) in enumerate(items):
        a=pick_targets(s,a,center,c['cap'])
        b=choose_support(s,b,c['context'])
        qi,ui=ids[a],ids[b]
        q[k,:len(a)],u[k,:len(b)]=qi,ui
        assert not set(qi)&set(ui) and (abs(s[a])<=gap/2+.0001).all()
        assert (abs(s[b])>gap/2+25).all() and np.isfinite(y[ui]).all()
        idx=np.r_[a,b]
        slots=np.r_[np.arange(len(a)),c['cap']+np.arange(len(b))]
        along[k,slots]=s[idx]
        off[k,slots]=t[idx]
        left=b[s[b]<0]; right=b[s[b]>0]
        sides=int(len(left)>0)+int(len(right)>0)
        span=np.nan; chain=np.nan
        if sides==2:
            span=np.linalg.norm(pos[ids[left[0]]]-pos[ids[right[0]]])
            chain=s[right[0]]-s[left[0]]
        xy=pos[qi[0]]
        rows.append(dict(project=project,gap=gap,sides=sides,support=len(b),targets=len(a)-1,
                span=span,chain=chain,east=xy[0],north=xy[1],cell=f'{int(xy[0]//10000)}-{int(xy[1]//10000)}'))
    probe=np.where(u>=0,u,u[:,0:1])
    qpos=pos[np.where(q>=0,q,q[:,0:1])]
    assert np.isfinite(y[probe]).all()
    truth=dict(y=np.where(q>=0,y[q],np.nan),limit=np.where(q>=0,limit[q],np.nan),
               mat=np.where(q[:,:,None]>=0,material[q],-1))
    if role!='train':
        assert np.isfinite(truth['y'][:,0]).all()
        assert np.isfinite(truth['y'][:,1:]).any(1).all()
        assert len(np.unique(q[q>=0]))==(q>=0).sum()
        assert not np.intersect1d(q[q>=0],u[u>=0]).size
    np.savez(out/(role+'.npz'),q=q,u=u,qpos=qpos,upos=pos[probe],depth=y[probe],s=along,t=off)
    np.savez(out/(role+'_labels.npz'),**truth)
    pd.DataFrame(rows).to_csv(out/(role+'.csv'),index=False)
    return dict(gaps=n,projects=len(set(r['project'] for r in rows)),two_sided=sum(r['sides']==2 for r in rows),
          scored=int(np.isfinite(truth['y'][:,1:]).sum()),multisite=int((np.isfinite(truth['y'][:,1:]).sum(1)>=2).sum()),
          bounds=int(np.isfinite(truth['limit']).sum()))


def prepare(base,snapshot,out,c):
    from .study import paths,read_rows
    from .profiles import depth_labels
    prep=paths(base,c)['prepare']
    sites=pd.read_csv(prep/'sites.csv',dtype={'project_id':str,'site_id':str})
    masks=pd.read_csv(prep/'masks.csv',dtype={'project':str})
    pos=np.load(prep/'episodes.npz')['pos']
    tr=sites.split.to_numpy()==0
    selected=tr.copy()
    selected[masks.i]=True
    ids=dict(zip(sites.site_id[selected],sites.index[selected]))
    raw=read_rows(base,'site',set(ids),['BBOT','BRDPG']).set_index('STID').reindex(sites.site_id)
    y=raw.BRDPG.where(raw.BRDPG>=0).to_numpy(float)
    end=raw.BBOT.to_numpy(float)
    observed=np.isfinite(y)
    layer=read_rows(base,'layer',set(ids),['LRE','LTOP','LBOT','LTYP'])
    layer['row']=layer.STID.map(ids)
    mat,_=depth_labels(layer,len(sites),c)
    z=layer.sort_values(['row','LTOP']).copy()
    z['ok']=(z.LRE=='O')&z.LTYP.isin(c['classes'])&~z.LTYP.isin(['SR','MR','HR'])&(z.LBOT>z.LTOP)&np.isclose(
                z.LTOP,z.groupby('row').LBOT.shift().fillna(0),atol=.001,rtol=0)
    reliable=z.groupby('row').ok.all().reindex(sites.index,fill_value=False).to_numpy()
    last=z.groupby('row').LBOT.max().reindex(sites.index).to_numpy()
    limit=np.where((~observed)&reliable&(end>0)&np.isclose(last,end,atol=.001,rtol=0),end,np.nan)
    stats={}
    train=[]
    for project,g in sites[tr].groupby('project_id',sort=True):
        ids0=g.index.to_numpy()
        if len(ids0)<3:continue
        for a,j,b,h,s,t in windows(pos,ids0,observed):
            if len(a)>c['cap']:a=pick_targets(s,a,j,c['cap'])
            if observed[ids0[a]].any():
                keep=np.unique(np.r_[a,b])
                train.append((ids0[keep],np.searchsorted(keep,a),np.searchsorted(keep,j),np.searchsorted(keep,b),
                              h,s[keep],t[keep],project))
    stats['train']=pack(pos,y,limit,mat,train,c,'train',out)
    print('Training structure',stats,flush=True)
    del train
    assert not set(sites[tr].project_id)&set(masks.project)
    parts={'tune':[],'cal':[],'dev':[]}
    rng=np.random.default_rng(c['mask_seed'])
    dev=rng.permutation(sorted(masks[masks.role==2].project.unique()))
    cal=set(dev[:len(dev)//2])
    exclusion=[]
    for project,g in masks.groupby('project'):
        role='tune' if g.role.iat[0]==1 else ('cal' if project in cal else 'dev')
        s=g.s.to_numpy(); t=g.offset.to_numpy()
        ids0=g.i.to_numpy()
        a=np.flatnonzero(g.kind=='queries')
        j=a[np.argmin(abs(s[a]))]
        a=pick_targets(s,a,j,c['cap'])
        b=np.flatnonzero((g.kind=='support')&observed[ids0])
        gap=[100,200][g.g.iat[0]]
        reason=('single' if len(a)<2 else 'no_support' if len(b)==0 else 'reveal_unknown' if not observed[ids0[j]]
                else 'no_other_encounter' if not observed[ids0[a[1:]]].any() else 'eligible')
        exclusion.append(dict(role=role,gap=gap,status=reason))
        if reason=='eligible':parts[role].append((ids0,a,j,b,gap,s,t,project))
    pd.DataFrame(exclusion).groupby(['role','gap','status']).size().reset_index(name='projects').to_csv(out/'eligibility.csv',index=False)
    for role,items in parts.items():
        stats[role]=pack(pos,y,limit,mat,items,c,role,out)
    # Only geometry and grouping inform the choice of display projects.
    np.savez(out/'korea_map.npz',train=pos[tr],centers=masks.groupby('project')[['cx','cy','role']].first().to_numpy())
    active=set(masks[masks.project.isin([i[-1] for i in parts['dev']])].i)
    layer[layer.row.isin(active)&(layer.LRE=='O')][['row','LTOP','LBOT','LTYP']].to_csv(out/'logs.csv',index=False)
    print('Korean development',stats,flush=True)
    nor=pd.read_csv(snapshot/'norway.csv')
    pos=nor[['x','y']].to_numpy()
    picked=[]; centers=[]
    groups=list(nor.groupby('project',sort=True))
    for k in rng.permutation(len(groups)):
        key,d=groups[k]
        ids0=d.index.to_numpy()
        if len(d)<3:continue
        best=None
        for a,j,b,h,s,t in windows(pos,ids0,np.ones(len(pos),bool),True):
            rank=(int(np.any(s[b]<0))+int(np.any(s[b]>0)),min(len(a),8),min(len(b),16))
            if best is None or rank>best[0]:best=rank,(ids0,a,j,b,h,s,t,key)
        if best is None:continue
        item=best[1]; center=pos[ids0[item[2]]]
        if centers and np.linalg.norm(np.array(centers)-center,axis=1).min()<800:continue
        centers.append(center); picked.append(item)
    y=nor.depth.to_numpy()
    stats['external']=pack(pos,y,np.full(len(y),np.nan),np.full((len(y),len(c['depths'])),-1,int),picked,c,'external',out)
    np.savez(out/'norway_map.npz',all_points=pos)
    nor[nor.project.isin([x[-1] for x in picked])][['project','owner','title']].drop_duplicates().to_csv(out/'sources.csv',index=False)
    save_json(out/'counts.json',stats)
    return stats
