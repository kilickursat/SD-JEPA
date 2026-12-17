import numpy as np
import pandas as pd
from sdjepa.holdout import regional,GM,arrange

def test_fixed_ratio():
    x=pd.DataFrame(dict(project_id=np.arange(100),cluster=np.arange(100)//2,
                        nearest_m=510.,truth=np.ones(100)))
    for name,v in zip(GM,[2.,3.,4.,5.]):
        x[name]=v
    result,bins=regional(x,200)
    np.testing.assert_allclose(result.gain,[0.,.75,1-1/9,1-1/16])
    np.testing.assert_allclose(result.gain,result.lo975)
    np.testing.assert_allclose(result.gain,result.cell_hi975)
    assert bins.n.sum()==100

def test_holdout_context(tmp_path):
    import json
    np.savez(tmp_path/'episodes.npz',mu=np.ones(6),sd=np.ones(6))
    (tmp_path/'config.json').write_text(json.dumps(dict(gaps_m=[100,200],bootstrap_block_m=10000)))
    d=pd.DataFrame(dict(x=[0.,85.,100.,200.],y=0.))
    mask=pd.DataFrame(dict(project='X',g=0,cx=100.,cy=0.,s=[-100.,-15.,0.,100.],offset=0.,
                      kind=['support','queries','queries','support'],i=np.arange(4)))
    vals=np.ones((4,6))
    vals[-1,0]=np.nan
    a,q=arrange(d,mask,vals,{'prepare':tmp_path})
    assert np.isnan(a['values'][1:3]).all()
    assert (q.sides==1).all() and q.euclidean_span_m.isna().all()
    assert set(a['ix'][a['ix']>=0])=={0,3}
