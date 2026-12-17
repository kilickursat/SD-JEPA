"""Spatial development partitions and coordinate-only feasibility. Executed on Modal."""
import json
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from pyproj import Transformer
from .data import checksum, save_json, TARGETS

def xy(d):
    return d[['x','y']].to_numpy(dtype=float)

def blocks(points,width):
    ij=np.floor(points/width).astype(np.int64)
    return ij[:,0]*10**6+ij[:,1]

def partition(d,prior,c):
    rng=np.random.default_rng(c['split_seed'])
    coords=xy(d)
    b=blocks(coords,c['block_m'])
    old=blocks(xy(prior),c['block_m'])
    retired=np.unique(old[prior.split.to_numpy()!=0])
    fresh=~np.isin(b,old)&~d.project_id.isin(prior.project_id).to_numpy()
    fresh &= cKDTree(xy(prior)).query(coords)[0]>=c['reserve_buffer_m']
    candidates=np.unique(b[fresh])
    rng.shuffle(candidates)
    reserve=candidates[:int(len(candidates)*c['holdout_fraction_unused'])]
    locked=fresh&np.isin(b,reserve)
    if not locked.any(): raise ValueError('No unexposed candidates')
    frozen=d.loc[locked,['site_id','project_id','x','y']].copy()
    frozen['block']=b[locked]
    quarantine=np.union1d(retired,reserve)
    dist=cKDTree(coords[locked]).query(coords)[0]
    dev=~np.isin(b,quarantine)&~d.project_id.isin(frozen.project_id).to_numpy()&(dist>=c['reserve_buffer_m'])
    pool=np.unique(b[dev])
    rng.shuffle(pool)
    lookup={block:i%c['folds'] for i,block in enumerate(pool)}
    folds=np.array([lookup.get(k,-1) for k in b])
    folds[~dev]=-1
    pairs=cKDTree(coords).query_pairs(1.,output_type='ndarray')
    cross=pairs[folds[pairs[:,0]]!=folds[pairs[:,1]]]
    removed=np.unique(cross)
    folds[removed]=-1
    assert not set(frozen.site_id)&set(prior.site_id)
    assert not set(frozen.project_id)&set(prior.project_id)
    assert not np.isin(b[folds>=0],quarantine).any()
    assert not d.loc[folds>=0,'project_id'].isin(frozen.project_id).any()
    ledger=d[['site_id','project_id']].assign(block=b,fold=folds)
    stats=dict(input_sites=len(d),retired_blocks=len(retired),reserved_blocks=len(reserve),
               reserved_candidates=len(frozen),reserved_projects=frozen.project_id.nunique(),
               development_blocks=len(pool),development_sites=int((folds>=0).sum()),
               minimum_separation_m=float(dist[folds>=0].min()),near_duplicate_exclusions=len(removed))
    return frozen,quarantine,ledger,stats

def gaps_for_line(points,c):
    centered=points-points.mean(0)
    _,sv,axes=np.linalg.svd(centered,full_matrices=False)
    if sv[0]<c['aspect']*sv[1]: return None
    u=axes[0]
    if u[np.argmax(abs(u))]<0: u=-u
    along=centered@u
    offsets=centered@np.array([-u[1],u[0]])
    idx=np.flatnonzero(abs(offsets)<=c['half_width_m'])
    idx=idx[np.argsort(along[idx],kind='stable')]
    s=along[idx]
    if len(s)<c['min_sites'] or np.ptp(s)<c['min_span_m']:return None
    return idx,s-s[0],offsets[idx]

def windows(s,length,c):
    edge=length/2+c['buffer_m']
    left=np.searchsorted(s,s-edge,side='left')-1
    right=np.searchsorted(s,s+edge,side='right')
    lo=(left>=0)&(s-s[left.clip(0)]<=edge+c['max_flank_m'])
    hi=(right<len(s))&(s[right.clip(max=len(s)-1)]-s<=edge+c['max_flank_m'])
    return np.where(lo,left,-1),np.where(hi,right,-1)

def corridor(raw,out,frozen,quarantine,c):
    # No measured values or target availability indicators enter the geometry audit.
    keys=['STID','PJID','STRE','LONK','LATK']
    d=pd.read_csv(raw/'koreageotechdb_site_v1.0.csv',usecols=keys,dtype=str,keep_default_na=False)
    projects=pd.read_csv(raw/'koreageotechdb_project_v1.0.csv',usecols=['PJID'],dtype=str)
    d=d[d.STRE.isin(['O','C'])&d.PJID.isin(projects.PJID)&~d.PJID.isin(frozen.project_id)].copy()
    d['x'],d['y']=Transformer.from_crs(5186,5179,always_xy=True).transform(d.LONK.astype(float).to_numpy(),d.LATK.astype(float).to_numpy())
    lon,lat=Transformer.from_crs(5179,4326,always_xy=True).transform(*xy(d).T)
    d=d[(lon>=124)&(lon<=132)&(lat>=32)&(lat<=40)]
    d=d[~np.isin(blocks(xy(d),c['block_m']),quarantine)&(cKDTree(xy(frozen)).query(xy(d))[0]>=c['reserve_buffer_m'])]
    d=d[~d.duplicated(['x','y'],keep=False)]
    cfg=c['virtual']
    rows=[]; lines=[]; eligible=0
    for project,g in d.groupby('PJID',sort=True):
        if len(g)<cfg['min_sites']:continue
        eligible+=1
        pos=xy(g)
        line=gaps_for_line(pos,cfg)
        if line is None: continue
        idx,s,offset=line
        ids=g.STID.to_numpy()[idx]
        pos=pos[idx]
        lines.append(pd.DataFrame(dict(project=project,site_id=ids,s_m=s,offset_m=offset)))
        for length in cfg['lengths_m']:
            left,right=windows(s,length,cfg)
            both=(left>=0)&(right>=0)
            rows.append(pd.DataFrame(dict(project=project,site_id=ids,length_m=length,
                left_index=left,right_index=right,flanks=(left>=0).astype(int)+(right>=0).astype(int),
                along_span_m=np.where(both,s[right]-s[left],np.nan),
                euclidean_span_m=np.where(both,np.linalg.norm(pos[right]-pos[left],axis=1),np.nan))))
    if not rows:raise ValueError('No virtual lines')
    all_rows=pd.concat(rows,ignore_index=True)
    pd.concat(lines,ignore_index=True).to_csv(out/'lines.csv.gz',index=False)
    all_rows.to_csv(out/'windows.csv.gz',index=False)
    stats=[]
    for length,g in all_rows.groupby('length_m'):
        two=g[g.flanks==2]
        stats.append(dict(length_m=int(length),centers=len(g),two=len(two),one=int((g.flanks==1).sum()),
            neither=int((g.flanks==0).sum()),projects_two=two.project.nunique(),
            median_span_m=round(float(two.along_span_m.median()),2) if len(two) else None,
            median_euclidean_m=round(float(two.euclidean_span_m.median()),2) if len(two) else None))
    return dict(unique_positions=len(d),projects=d.PJID.nunique(),size_eligible_projects=eligible,
                lines=len(lines),windows=stats)

def make_fold(d,ledger,fold,c,path):
    path.mkdir()
    rng=np.random.default_rng(c['split_seed']+fold)
    f=ledger.fold.to_numpy()
    test=np.flatnonzero(f==fold)
    v=np.flatnonzero(f==(fold+1)%c['folds'])
    valid=rng.choice(v,min(len(v),c['max_validation_sites']),replace=False)
    tr=np.flatnonzero((f>=0)&(f!=fold)&(f!=(fold+1)%c['folds']))
    keep=np.concatenate([tr,valid,test])
    data=d.iloc[keep]
    split=np.repeat([0,1,2],[len(tr),len(valid),len(test)])
    pos=xy(data); b=ledger.block.to_numpy()[keep]
    assert len(set(b[split==0])&set(b[split!=0]))==0
    assert not set(b[split==1])&set(b[split==2])
    val=data[TARGETS].to_numpy(dtype=np.float32)
    mu=np.nanmean(val[:len(tr)],0); sd=np.nanstd(val[:len(tr)],0)
    assert np.isfinite(mu).all() and (sd>0).all()
    k=c['k']; gaps=c['gaps_m']
    ix=np.full((len(data),len(gaps),k),-1,np.int32)
    dist=np.full(ix.shape,np.inf,np.float32)
    tree=cKDTree(pos[:len(tr)])
    # Sort once per site and reuse the ordering across all nested masks.
    for i,p in enumerate(pos):
        rows=np.asarray(tree.query_ball_point(p,c['max_radius_m']),dtype=int)
        delta=np.linalg.norm(pos[rows]-p,axis=1)
        order=np.lexsort((rows,delta)); rows=rows[order]; delta=delta[order]
        for j,start in enumerate(np.searchsorted(delta,np.maximum(gaps,1))):
            selection=rows[start:start+k]
            ix[i,j,:len(selection)]=selection
            dist[i,j,:len(selection)]=delta[start:start+k]
    assert (ix<len(tr)).all()
    for j,g in enumerate(gaps):assert (dist[:,j]>=max(g,1)-1e-4).all()
    np.savez(path/'episodes.npz',pos=pos,values=val,split=split,block=b,
             cluster=blocks(pos,c['bootstrap_block_m']),mu=mu,sd=sd,ix=ix,dist=dist)
    data[['site_id','project_id']].assign(split=split,block=b).to_csv(path/'sites.csv',index=False)
    return dict(fold=fold,train=len(tr),validation=len(valid),test=len(test),test_blocks=len(np.unique(b[split==2])),
                sha256=checksum(path/'episodes.npz','sha256'),sites_sha256=checksum(path/'sites.csv','sha256'))

def setup(root,base,c):
    pilot=base/'runs'/c['pilot']
    raw=base/'sources/19777659/raw'
    assert checksum(pilot/'config.json','sha256')==c['pilot_config_sha256']
    conf=json.loads((pilot/'config.json').read_text())
    for name in ['prepared/sites.csv','splits/manifest.csv']:
        assert checksum(pilot/name,'sha256')==conf['inputs'][name]
    for name,digest in conf['schema']['sha256'].items():
        if 'site_' in name or 'project_' in name:assert checksum(raw/name,'sha256')==digest
    types={'site_id':str,'project_id':str}
    prior=pd.read_csv(pilot/'splits/manifest.csv',dtype=types,usecols=['site_id','project_id','x','y','split'])
    source=pilot/'prepared/sites.csv'
    positions=pd.read_csv(source,dtype=types,usecols=['site_id','project_id','x','y'])
    frozen,quarantine,ledger,stats=partition(positions,prior,c)
    frozen.to_csv(root/'reserve.csv',index=False)
    ledger.to_csv(root/'partition.csv',index=False)
    stats.update(reserve_sha256=checksum(root/'reserve.csv','sha256'),partition_sha256=checksum(root/'partition.csv','sha256'),
                 cohort_sha256=conf['inputs']['prepared/sites.csv'])
    save_json(root/'partition.json',stats)
    print('Partition',stats,flush=True)
    geo=corridor(raw,root,frozen,quarantine,c)
    save_json(root/'corridor.json',geo)
    print('Virtual lines',geo,flush=True)
    # Only development rows are loaded with scalar target values.
    selected=ledger.fold.to_numpy()>=0
    d=pd.read_csv(source,dtype=types,skiprows=(np.flatnonzero(~selected)+1).tolist())
    ledger=ledger.loc[selected].reset_index(drop=True)
    assert d.site_id.equals(ledger.site_id)
    folds=[]
    for fold in range(c['folds']):
        info=make_fold(d,ledger,fold,c,root/f'fold{fold}')
        print('Split',info,flush=True);folds.append(info)
    return dict(partition=stats,corridor=geo,folds=folds)
