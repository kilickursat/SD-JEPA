"""Post hoc influence diagnostics only. No tuning, filtering or fitting."""
import numpy as np
import pandas as pd
from .corridor_score import ALL, CORRIDOR_MODES, NAMES


def influence(projects,sq):
    _,idx,counts=np.unique(projects,return_inverse=True,return_counts=True)
    if len(counts)<2:
        raise ValueError('Need two projects for influence analysis')
    by=np.stack([np.bincount(idx,weights=y) for y in sq.T],axis=1)
    total=by.sum(0)
    loo=np.sqrt(np.maximum(total-by,0)/(len(idx)-counts[:,None]))
    return np.sqrt(total/len(idx)),by.max(0)/total,loo,counts


def diagnostics(root,processed,stages,out):
    prep=root/'prepare'
    baselines=root/next(p for p in stages if p.startswith('baselines-'))
    fit=root/next(p for p in stages if p.startswith('fit-'))
    q=pd.read_csv(prep/'queries.csv',dtype={'project':str})
    q=q[(q.role==2)&q.paired].reset_index(drop=True)
    with np.load(prep/'truth.npz') as t,np.load(baselines/'pred.npz') as b,np.load(fit/'pred.npz') as n:
        for z in [b,n,t]:
            assert np.array_equal(z['i'],q.i) and np.array_equal(z['g'],q.g)
        assert list(b['names'])==NAMES and list(n['modes'])==CORRIDOR_MODES
        y=t['bedrock'].astype(float)
        models=n['pred'].astype(float).reshape(len(n['seeds']),len(CORRIDOR_MODES),len(y))
        sq=np.column_stack([np.mean((models-y)**2,axis=0).T,(b['pred']-y[:,None])**2])
    scores=pd.read_csv(processed/'performance.csv',dtype={'gap_m':str})
    data=[]
    for (support,gap),part in scores.groupby(['support','gap_m']):
        m=np.ones(len(q),bool)
        if gap!='pooled':
            m &= q.gap_m.to_numpy()==int(gap)
        if support!='any':
            m &= q.sides.to_numpy()=={'one':1,'both':2}[support]
        rmse,share,loo,counts=influence(q.project[m],sq[m])
        np.testing.assert_allclose(rmse,part.set_index('method').loc[ALL,'rmse_m'],rtol=1.e-10)
        for j,name in enumerate(ALL):
            diff=loo[:,0]-loo[:,j]
            data.append(dict(support=support,gap_m=gap,method=name,sites=int(m.sum()),projects=len(loo),
                        full_rmse_m=rmse[j],largest_project_sse_fraction=share[j],
                        min_loo_rmse_m=loo[:,j].min(),max_loo_rmse_m=loo[:,j].max(),
                        min_loo_sdjepa_minus_method_m=diff.min(),max_loo_sdjepa_minus_method_m=diff.max(),
                        omit_one_sdjepa_better=int((diff<0).sum()),max_sites_per_project=int(counts.max())))
    pd.DataFrame(data).to_csv(out/'influence.csv',index=False)
    return len(data)
