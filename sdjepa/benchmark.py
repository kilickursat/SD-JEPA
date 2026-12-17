import itertools, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from .data import TARGETS,save_json
from .split import load

def episodes(a,cfg,split):
    ids,gs=np.where((a['split'][:,None]==split)&((a['contexts']>=0).sum(-1)>=cfg['min_neighbors']))
    return ids,gs

def idw(x,y,v,p,k=None):
    if k is not None: x,v=x[:k],v[:k]  # frozen contexts are sorted by distance
    dist=np.linalg.norm(x-y,axis=1); w=np.maximum(dist,1e-6)**(-p); return float(w@v/w.sum())

def krige(x,y,v,range_m,nugget,ratio=1.,angle=0.,family="exponential"):
    # Exponential covariance, unit sill (scale cancels from ordinary kriging mean).
    c,s=np.cos(angle),np.sin(angle); mat=np.array([[c,-s],[s,c]])@np.diag([1.,ratio]); x=x@mat; y=y@mat
    def covariance(distance):
        r=distance/range_m
        if family=='exponential': return np.exp(-r)
        if family=='spherical': return np.where(r<1,1-1.5*r+0.5*r**3,0.)
        if family=='matern32':
            z=np.sqrt(3.)*r
            return (1+z)*np.exp(-z)
        raise ValueError(family)
    C=covariance(cdist(x,x)); C.flat[::len(v)+1]+=nugget+1e-7
    c0=covariance(np.linalg.norm(x-y,axis=1))
    sol=np.linalg.solve(C,np.stack([c0,np.ones(len(v))],axis=1)); w=sol[:,0]+sol[:,1]*(1-sol[:,0].sum())/sol[:,1].sum()
    return float(w@v)

def predict(a,i,g,t,method,params):
    ix=a['contexts'][i,g]; ix=ix[ix>=0]; ix=ix[np.isfinite(a['vals'][ix,t])]
    if len(ix)==0:return np.nan
    x=a['xy'][ix]; y=a['xy'][i]; v=a['vals'][ix,t].astype(float)
    p=idw(x,y,v,*params) if method=='idw' else krige(x,y,v,*params)
    return float(max(p,0) if t==0 else np.clip(p,0,float(a['spt_upper'])))

def baseline(root,cfg):
    a=load(root); root=Path(root); out=root/'baseline'; out.mkdir(exist_ok=False); start=time.monotonic(); rng=np.random.default_rng(cfg['seed']); vi,vg=episodes(a,cfg,1)
    # Bound validation search; sample paired episodes once. Hyperparameters per output, no test access.
    pick=rng.choice(len(vi),min(cfg.get('validation_search_cap',400),len(vi)),replace=False); vi,vg=vi[pick],vg[pick]
    candidates={'idw':[(1.,),(2.,),(3.,)],'kriging':list(itertools.product([50.,200.,800.,2000.],[.01,.15,.5])), 'anisotropic_kriging':list(itertools.product([200.,800.],[.05,.3],[2.,4.],[0.,np.pi/4,np.pi/2]))}
    if cfg.get('extended_grid'):
        candidates['idw']=list(itertools.product([1.,1.5,2.,3.],[4,8,16,cfg['k']]))
        candidates['kriging']=list(itertools.product([50.,200.,800.,2000.],[.01,.15,.5],[1.],[0.],
                                                   ['exponential','spherical','matern32']))
        candidates['anisotropic_kriging']=list(itertools.product([200.,800.,2000.],[.05,.3],[2.,4.],
                                                                  [0.,np.pi/4,np.pi/2,3*np.pi/4]))
    settings={}; records=[]; tuning=[]
    for method,grid in candidates.items():
        settings[method]={}
        for t,name in enumerate(TARGETS):
            obs=[(i,g) for i,g in zip(vi,vg) if np.isfinite(a['vals'][i,t]) and np.isfinite(predict(a,i,g,t,'idw',(2.,)))]
            if not obs: raise RuntimeError(f'No validation support: {name}')
            losses=[np.mean([(predict(a,i,g,t,method,p)-a['vals'][i,t])**2 for i,g in obs]) for p in grid]; settings[method][name]=grid[int(np.argmin(losses))]
            tuning.extend(dict(method=method,target=name,params=str(params),n=len(obs),validation_mse=loss)
                          for params,loss in zip(grid,losses))
        print('Validation selected',method,settings[method],flush=True)
        for split in [1,2]:
            ii,gg=episodes(a,cfg,split)
            for i,g in zip(ii,gg):
                for t,name in enumerate(TARGETS):
                    if np.isfinite(a['vals'][i,t]):
                        p=predict(a,i,g,t,method,settings[method][name]); records.append(record(a,i,g,t,method,p))
        pd.DataFrame(records).to_csv(out/'predictions.csv',index=False); save_json(out/'settings.json',settings)
    pd.DataFrame(tuning).to_csv(out/'validation.csv',index=False)
    save_json(out/'runtime.json',{'seconds':time.monotonic()-start,'validation_sample_episodes':len(vi)}); return settings

def record(a,i,g,t,method,p):
    ix=a['contexts'][i,g]; ix=ix[ix>=0]; supported=np.isfinite(a['vals'][ix,t]); nearest=float(a['distances'][i,g,0]); target_dist=float(np.min(a['distances'][i,g,:len(ix)][supported])) if supported.any() else np.nan
    return {'row':int(i),'split':int(a['split'][i]),'block':str(a['blocks'][i]),'cluster':str(a['groups'][i]),'neighbors':int(len(ix)),'target_neighbors':int(supported.sum()),'gap_m':int(a['gaps'][g]),'nearest_m':nearest,'target_nearest_m':target_dist,'target':TARGETS[t],'truth':float(a['vals'][i,t]),'method':method,'pred':float(p)}
