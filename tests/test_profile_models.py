import numpy as np
import pytest
from sdjepa.profile_models import Profiles,train

@pytest.mark.parametrize('task',['spt','layer'])
def test_profile_fit(task,tmp_path):
    rng=np.random.default_rng(4)
    v=dict(role=np.repeat([0,1,2],[24,8,8]),i=np.arange(40),ctx=np.tile([40,41,-1],(40,1)),
           pos=rng.normal(size=(42,2)),x=np.tile([2,4,-1],(40,1)),d=np.ones(40),zd=np.ones((40,3)),
           y=np.r_[rng.integers(1,8,32),[-1]*8])
    data=Profiles(v,task,dict(spt_mu=7,spt_sd=2),'cpu')
    c=dict(seeds=[11,25],batch=8,hidden=8,steps_per_epoch=2,warmup_epochs=1,supervised_epochs=2)
    out=tmp_path/task
    info=train(data,c,out,lambda:None)
    assert info['fits']==8 and info['rows']==8
    preds=np.load(out/'pred.npz')['pred']
    assert np.isfinite(preds).all()
    if task=='layer':
        np.testing.assert_allclose(preds.sum(-1),1,atol=1e-6)
    else:
        assert ((preds>=1)&(preds<=49)).all()
