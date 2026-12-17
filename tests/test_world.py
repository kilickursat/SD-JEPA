import numpy as np
import torch
from sdjepa.world import (weights,baseline,condition,ensemble,encode,Section,objective)
from sdjepa.world_data import choose_support,pick_targets


def example():
    return dict(qpos=np.array([[[10.,1.],[20.,0.],[30.,-1.]]]),
                upos=np.array([[[-50.,0.],[90.,1.],[-50.,0.]]]),u=np.array([[2,3,-1]]),depth=np.array([[6.,10.,6.]]))


def test_joint_update():
    mu=np.array([[1.,2.,3.]])
    C=np.array([[[4.,2.,0.],[2.,3.,1.],[0.,1.,4.]]])
    m,v=condition(mu,C,np.array([5.]))
    np.testing.assert_allclose(m,[[4,3]])
    np.testing.assert_allclose(v,[[[2,1],[1,4]]])
    mean,cov=ensemble(np.stack([mu,mu+2]),np.stack([C,C]))
    np.testing.assert_allclose(cov,C+1)
    np.testing.assert_allclose(mean,mu+1)


def test_unbiased_kriging_and_idw():
    x=example()
    for key,params in [('ordinary',(90.,.05,'matern32')),('idw',(1,4))]:
        x['depth'][:]=17
        x['depth'][0,2]=1000
        for r in (None,np.array([17.])):
            mu,cov=baseline(x,r,key,params,64.)
            np.testing.assert_allclose(mu,17.)
            assert np.linalg.eigvalsh(cov).min()>0


def test_mask_choice():
    s=np.array([-290.,-175.,-170.,-60.,20.,0.,360.])
    sel=choose_support(s,[0,1,2,6],2)
    assert list(sel)==[2,6]
    assert list(pick_targets(s,np.array([3,4,5]),5,8))==[5,3,4]


def test_joint_loss_and_equivariance():
    x=example()
    def make():
        a=encode(x,(1.,8))
        return {k:torch.as_tensor(v,dtype=torch.bool if k=='mask' else torch.float32) for k,v in a.items()}
    model=Section(16)
    d=make()
    mu,v,mat=model(d)
    assert torch.linalg.eigvalsh(v).min()>0
    x['depth']+=37
    m2,v2,_=model(make())
    torch.testing.assert_close(m2-mu,torch.full_like(mu,37/8))
    torch.testing.assert_close(v,v2)
    d.update(y=torch.tensor([[12.,np.nan,6.]]),limit=torch.tensor([[np.nan,16.,np.nan]]),
             mat=torch.zeros((1,3,5),dtype=torch.long))
    pre,_=model.pre(d)
    loss=objective((mu,v,mat),d)
    (loss+pre).backward()
    assert torch.isfinite(loss+pre) and all(p.grad is None or p.grad.isfinite().all() for p in model.parameters())
    mu3=model(d)[0]
    torch.testing.assert_close(mu3,mu)
