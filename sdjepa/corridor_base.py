"""Common-context geostatistical controls for observed depth in virtual intervals."""
from itertools import product
import time
import numpy as np
import pandas as pd
from .cv_base import episodes, load_fold, grouped, grids, estimate

NAMES = ['idw','kriging','anisotropic_kriging','simple_kriging','cokriging','selected_kriging']


def training_correlation(a):
    # Missing values contribute zero after centering. Diagonal rescaling of the
    # resulting Gram matrix preserves positive semidefiniteness with missing data.
    z=(a['values'][a['split']==0].astype(float)-a['mu'])/a['sd']
    z=np.nan_to_num(z)
    norm=np.linalg.norm(z,axis=0)
    if (norm<=0).any():
        raise ValueError('Unidentified training variance')
    b=(z/norm).T@(z/norm)
    assert np.linalg.eigvalsh(b).min()>-1e-9
    return b


def weights(dist, near, prop, corr, scale, noise, fraction, ordinary):
    # Cov[(s,p),(t,q)] = exp(-||s-t||/scale) B[p,q] + noise I.
    # B interpolates between independent properties and training correlation.
    b=fraction*corr+(1.-fraction)*np.eye(len(corr))
    cov=np.exp(-dist/scale)*b[prop[:,None],prop]+np.eye(len(prop))*noise
    rhs=np.exp(-near/scale)*b[prop,0]
    if not ordinary:
        return np.linalg.solve(cov,rhs)
    # One unknown constant mean per observed variable. The primary weights
    # must sum to one, and each secondary variable's weights sum to zero.
    labels,k=np.unique(prop,return_inverse=True)
    if labels[0]!=0:
        raise ValueError('Primary absent')
    f=np.eye(len(labels))[k]
    sol=np.linalg.solve(cov,np.column_stack([rhs,f]))
    w,u=sol[:,0],sol[:,1:]
    return w+u@np.linalg.solve(f.T@u,np.eye(len(labels))[0]-f.T@w)


def samples(a,i,g,multi):
    for row,gap in zip(i,g):
        ctx=a['ix'][row,gap]
        ctx=ctx[ctx>=0]
        v=a['values'][ctx]
        if not multi:
            v=v[:,:1]
        site,prop=np.where(np.isfinite(v))
        assert (prop==0).any()
        pos=a['pos'][ctx[site]]
        dist=np.linalg.norm(pos[:,None,:]-pos[None,:,:],axis=-1)
        near=np.linalg.norm(pos-a['pos'][row],axis=-1)
        z=(v[site,prop].astype(float)-a['mu'][prop])/a['sd'][prop]
        yield dist,near,prop,z


def predict(data,corr,mu,sd,params):
    q=np.array([weights(d,n,p,corr,*params)@z for d,n,p,z in data])
    if not np.isfinite(q).all():
        raise ArithmeticError('Co-kriging failed')
    return np.maximum(0.,mu+sd*q)


def fit(folder,out,c,meta):
    t0=time.monotonic()
    a=load_fold(folder,meta)
    vi,vg=episodes(a,c,1)
    i,g=episodes(a,c,2)
    assert np.isnan(a['values'][i]).all()
    y=a['values'][vi,0].astype(float)
    corr=training_correlation(a)
    pd.DataFrame(corr).to_csv(out/'correlation.csv',index=False)
    params=grids()
    params['simple_kriging']=list(product([25,75,150,350,800,2000],[.01,.1,.5,1.],[0.],[False]))
    params['cokriging']=list(product([25,75,150,350,800,2000],[.01,.1,.5,1.],[.5,1.],[False,True]))
    trial=[]
    scores={}
    preds={}
    choices={}
    for method,grid in params.items():
        if method in ('simple_kriging','cokriging'):
            valid=list(samples(a,vi,vg,method=='cokriging'))
            test=list(samples(a,i,g,method=='cokriging'))
            def fn(b,n,par):
                return predict(b,corr,a['mu'][0],a['sd'][0],par)
        else:
            valid=grouped(a,vi,vg,0)
            test=grouped(a,i,g,0)
            fn=estimate
        losses=[]
        for par in grid:
            p=fn(valid,len(y),par)
            assert np.isfinite(p).all()
            loss=float(np.mean((p-y)**2))
            trial.append(dict(method=method,parameters=str(par),validation_mse=loss,n=len(y)))
            losses.append(loss)
        winner=int(np.argmin(losses))
        par=grid[winner]
        choices[method]=par
        scores[method]=losses[winner]
        preds[method]=fn(test,len(i),par)
    chosen=min(['kriging','anisotropic_kriging','simple_kriging'],key=scores.get)
    preds['selected_kriging']=preds[chosen]
    pred=np.column_stack([preds[k] for k in NAMES])
    assert np.isfinite(pred).all()
    np.savez(out/'pred.npz',i=i,g=g,pred=pred,names=NAMES)
    pd.DataFrame(trial).to_csv(out/'grid.csv',index=False)
    return dict(validation_mse=scores,settings=choices,selected_kriging=chosen,
                rows=len(i),seconds=time.monotonic()-t0)
