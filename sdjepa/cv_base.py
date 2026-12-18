"""Vectorized versions of the pilot estimators. Return NaN when the property is absent."""
import itertools
import time
import numpy as np
import pandas as pd
from .data import TARGETS,save_json,checksum

METHODS=('idw','kriging','anisotropic_kriging')

def load_fold(folder,meta):
    fn=folder/'episodes.npz'
    if checksum(fn,'sha256')!=meta['sha256'] or checksum(folder/'sites.csv','sha256')!=meta['sites_sha256']:
        raise RuntimeError('Split digest mismatch')
    with np.load(fn,allow_pickle=False) as z:
        a=dict(z)
    return a

def episodes(a,c,role):
    return np.where((a['split'][:,None]==role)&((a['ix']>=0).sum(-1)>=c['min_neighbors']))

def grids():
    return dict(idw=list(itertools.product([1.,1.5,2.,3.],[4,8,16,24])),
                kriging=list(itertools.product([50.,200.,800.,2000.],[.01,.15,.5],[1.],[0.],
                                                ['exponential','spherical','matern32'])),
                anisotropic_kriging=list(itertools.product([200.,800.,2000.],[.05,.3],[2.,4.],
                                                           [0.,np.pi/4,np.pi/2,3*np.pi/4])))

def grouped(a,i,g,t):
    ix=a['ix'][i,g]
    mask=(ix>=0)&np.isfinite(a['values'][ix,t])
    n=mask.sum(1)
    ids=np.take_along_axis(ix,np.argsort(~mask,axis=1,kind='stable'),axis=1)
    batches=[]
    for k in np.unique(n[n>0]):
        subset=np.flatnonzero(n==k)
        for start in range(0,len(subset),1024):
            r=subset[start:start+1024]
            j=ids[r,:k]
            delta=a['pos'][j]-a['pos'][i[r],None,:]
            batches.append((r,delta,a['values'][j,t].astype(float)))
    return batches

def estimate(batches,size,params):
    dest=np.full(size,np.nan)
    for rows,delta,values in batches:
        if len(params)==2:
            power,k=params
            w=np.maximum(np.linalg.norm(delta[:,:k],axis=-1),1e-6)**(-power)
            y=(w*values[:,:k]).sum(1)/w.sum(1)
        else:
            scale,nugget,ratio,angle=params[:4]
            family=params[4] if len(params)>4 else 'exponential'
            co,si=np.cos(angle),np.sin(angle)
            p=delta@np.array([[co,-si*ratio],[si,co*ratio]])/scale
            def cov(d):
                if family=='exponential':return np.exp(-d)
                if family=='spherical':return np.where(d<1,1-1.5*d+.5*d**3,0.)
                z=np.sqrt(3.)*d
                return (1+z)*np.exp(-z)
            C=cov(np.linalg.norm(p[:,:,None,:]-p[:,None,:,:],axis=-1))
            C+=np.eye(C.shape[-1])*(nugget+1e-7)
            rhs=cov(np.linalg.norm(p,axis=-1))
            sol=np.linalg.solve(C,np.stack([rhs,np.ones_like(rhs)],axis=-1))
            weights=sol[:,:,0]+sol[:,:,1]*((1-sol[:,:,0].sum(1))/sol[:,:,1].sum(1))[:,None]
            y=(weights*values).sum(1)
        if not np.isfinite(y).all(): raise ArithmeticError('Invalid estimate')
        dest[rows]=np.maximum(y,0)
    return dest

def run(folder,c,meta):
    start=time.monotonic()
    a=load_fold(folder,meta)
    vi,vg=episodes(a,c,1)
    pick=np.random.default_rng(c['split_seed']+meta['fold']).choice(len(vi),min(c['validation_search_cap'],len(vi)),replace=False)
    vi,vg=vi[pick],vg[pick]
    ii,gg=episodes(a,c,2)
    # Cache the many repeated supports across thresholds without changing the paired cohort.
    ix=a['ix'][ii,gg]
    change=np.r_[True,(ii[1:]!=ii[:-1])|np.any(ix[1:]!=ix[:-1],1)]
    inverse=np.cumsum(change)-1
    keep_i,keep_g=ii[change],gg[change]
    estimates=np.full((len(ii),len(TARGETS),len(METHODS)),np.nan)
    results=[]; winners=[]
    for t,target in enumerate(TARGETS):
        fit=grouped(a,vi,vg,t)
        test=grouped(a,keep_i,keep_g,t)
        settings={}
        for j,(method,grid) in enumerate(grids().items()):
            losses=[]
            for params in grid:
                pred=estimate(fit,len(vi),params)
                e=pred-a['values'][vi,t]
                loss=float(np.nanmean(e**2))
                if not np.isfinite(loss):raise ValueError(target)
                results.append(dict(fold=meta['fold'],target=target,method=method,params=str(params),
                                    validation_mse=loss,n=int(np.isfinite(e).sum())))
                losses.append(loss)
            choice=int(np.argmin(losses))
            settings[method]=losses[choice]
            estimates[:,:,j][:,t]=estimate(test,len(keep_i),grid[choice])[inverse]
        winners.append(min(METHODS[1:],key=settings.get))
    assert np.array_equal(np.isfinite(estimates[:,:,0]),np.isfinite(estimates[:,:,1]))
    assert np.array_equal(np.isfinite(estimates[:,:,0]),np.isfinite(estimates[:,:,2]))
    fn=folder/'conventional.npz'
    pd.DataFrame(results).to_csv(folder/'grid.csv',index=False)
    np.savez(fn,i=ii,g=gg,pred=estimates,selected=winners)
    summary=dict(fold=meta['fold'],n=len(ii),unique_supports=len(keep_i),selected=winners,seconds=time.monotonic()-start,
                 sha256=checksum(fn,'sha256'))
    save_json(folder/'baseline.json',summary)
    return summary
