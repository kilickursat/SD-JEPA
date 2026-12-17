import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from pathlib import Path
from .data import TARGETS, save_json

def build(root,cfg):
    if cfg['split_mode'] not in ('block','project'):
        raise ValueError('Unknown partition strategy')
    d=pd.read_csv(Path(root)/'prepared/sites.csv',dtype={'site_id':str,'project_id':str}); rng=np.random.default_rng(cfg['seed']); xy=d[['x','y']].to_numpy()
    block=(xy//cfg['block_m']).astype(int); blocks=np.array([f'{a}:{b}' for a,b in block]); groups=blocks if cfg['split_mode']=='block' else d.project_id.astype(str).to_numpy()
    unique=np.unique(groups); rng.shuffle(unique); n=len(unique); assert n>=10
    split=np.where(np.isin(groups,unique[:max(1,int(.15*n))]),2,np.where(np.isin(groups,unique[max(1,int(.15*n)):max(2,int(.3*n))]),1,0))
    # Remove both ends of cross-partition near duplicates before capping or fitting.
    # Calculated from geometry alone. The exclusion threshold matches the episode filter.
    pairs = cKDTree(xy).query_pairs(1., output_type='ndarray')
    cross = pairs[split[pairs[:,0]] != split[pairs[:,1]]]
    excluded = np.unique(cross)
    split[excluded] = -1
    # Pilot caps only after full group assignment. Group membership never crosses partitions.
    keep=np.concatenate([rng.choice(np.flatnonzero(split==s),min(np.sum(split==s),cfg['max_sites'] if s==0 else cfg['max_eval']),replace=False) for s in range(3)])
    d=d.iloc[keep].reset_index(drop=True); split=split[keep]; blocks=blocks[keep]; groups=groups[keep]; xy=d[['x','y']].to_numpy(); vals=d[TARGETS].to_numpy(dtype=np.float32)
    train=np.flatnonzero(split==0); mu=np.nanmean(vals[train],axis=0); sd=np.nanstd(vals[train],axis=0); assert np.isfinite(mu).all() and np.isfinite(sd).all(); sd=np.maximum(sd,1e-3)
    # Exclude coincident/near duplicate observations in every episode; all neighbors exclusively train.
    tree=cKDTree(xy[train]); gaps=np.array(cfg['gaps_m']); k=cfg['k']; contexts=np.full((len(d),len(gaps),k),-1,np.int32); distances=np.full_like(contexts,np.inf,dtype=np.float32)
    for i,pt in enumerate(xy):
        ids=np.asarray(tree.query_ball_point(pt,cfg['max_radius_m']),dtype=int); ids=train[ids]; dist=np.linalg.norm(xy[ids]-pt,axis=1); order=np.argsort(dist,kind='stable'); ids=ids[order]; dist=dist[order]
        for j,g in enumerate(gaps):
            valid=(dist>=max(float(g),1.0))&(ids!=i); idx=ids[valid][:k]; dd=dist[valid][:k]; contexts[i,j,:len(idx)]=idx; distances[i,j,:len(idx)]=dd
    assert np.all(split[contexts[contexts>=0]]==0)
    root=Path(root); p=root/'splits'; p.mkdir(exist_ok=False); d.assign(split=split,block=blocks).to_csv(p/'manifest.csv',index=False)
    np.savez_compressed(p/'episodes.npz',spt_upper=float(cfg.get("spt_upper",np.inf)),xy=xy,vals=vals,split=split,blocks=blocks,groups=groups.astype(str),mu=mu,sd=sd,contexts=contexts,distances=distances,gaps=gaps)
    report={'excluded_near_duplicates':int(len(excluded)),'counts':{str(i):int(sum(split==i)) for i in range(3)},'eligible':{str(s):{str(g):int(np.sum((split==s)&((contexts[:,j]>=0).sum(1)>=cfg['min_neighbors']))) for j,g in enumerate(gaps)} for s in range(3)},'meaning':'gap is minimum radial query-to-visible-borehole distance, not chainage spacing; corridor extension required for manuscript'}; save_json(p/'summary.json',report); return report

def load(root): return dict(np.load(Path(root)/'splits/episodes.npz',allow_pickle=False))
