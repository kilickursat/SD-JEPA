import numpy as np
import torch
from sdjepa.residual import features,train,law,objective

def sample():
    rng=np.random.default_rng(37)
    a=dict(pos=rng.normal(size=(60,2))*100,values=rng.uniform(0,30,(60,6)),
           ix=np.tile([0,1,2,-1],(60,1,1)))
    a['values'][1,0]=np.nan
    a['values'][2,2:]=np.nan
    return a


def test_common_vertical_shift():
    a=sample()
    ids=np.arange(4,60)
    g=np.zeros(len(ids),int)
    before=features(a,ids,g,dict(correction_m=8))
    a['values'][:,0]+=150.
    after=features(a,ids,g,dict(correction_m=8))
    for key in ['x','valid','y','r']:
        np.testing.assert_allclose(before[key],after[key],atol=1.e-5)
    np.testing.assert_allclose(after['anchor'],before['anchor']+150.)
    a['values'][ids]=np.nan
    no_target=features(a,ids,g,dict(correction_m=8))
    np.testing.assert_allclose(no_target['x'],after['x'])
    assert not no_target['y'].any()


def test_student_objective():
    p=torch.randn(4,32,7)
    y=torch.randn(4,32,14)
    mu,s=law(p)
    dist=torch.distributions.StudentT(4,loc=mu,scale=s)
    loss=objective(p,y,dict(student_df=4,mse_weight=0),False)
    ref=-dist.log_prob(y[...,0]).mean(1)
    torch.testing.assert_close(loss-loss.mean(),ref-ref.mean(),atol=1.e-5,rtol=1.e-5)


def test_residual_train(tmp_path):
    a=sample()
    cfg=dict(seeds=[11],hidden=8,student_df=4,lr=.0005,batch=4,warmup=1,supervised=2,
              steps_per_epoch=2,correction_m=8,aux_weight=.05,mse_weight=.4)
    a['values'][48:]=np.nan
    data=[features(a,np.arange(i,j),np.zeros(j-i,int),cfg) for i,j in [(4,36),(36,48),(48,60)]]
    result=train(data,np.arange(12)<6,cfg,tmp_path,lambda:None,'cpu')
    assert result['fits']==4 and result['test']==12
    assert (np.load(tmp_path/'pred.npz')['test_scale']>0).all()
