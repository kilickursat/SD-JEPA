import pytest
import json
from pathlib import Path
import numpy as np
import torch
from sdjepa.data import synthetic
from sdjepa.split import build,load
from sdjepa.benchmark import idw,krige,episodes
from sdjepa.train import batch
from sdjepa.model import SDJEPA

CFG=json.loads((Path(__file__).parents[1]/'configs/smoke.json').read_text())
def test_spatial_split_and_model(tmp_path):
    synthetic(tmp_path,1000);build(tmp_path,CFG);a=load(tmp_path); ix=a['contexts']; assert np.all(a['split'][ix[ix>=0]]==0)
    for j,g in enumerate(a['gaps']):assert np.all(a['distances'][:,j,:][ix[:,j,:]>=0]>=max(g,1)-1e-4)
    for b in np.unique(a['blocks']):assert len(np.unique(a['split'][a['blocks']==b]))==1
    i,g=episodes(a,CFG,0); args=batch(a,i[:8],g[:8],'cpu'); model=SDJEPA(h=32); loss=model.loss(*args,pretrain=True);loss.backward();assert torch.isfinite(loss); assert all(p.grad is None for p in model.target.parameters());model.update_target();assert torch.isfinite(model.loss(*args,pretrain=False))

def test_constant_field():
    x=np.array([[0.,0.],[10.,0.],[5.,10.]]);y=np.array([4.,3.]);v=np.ones(3)*7
    assert np.isclose(idw(x,y,v,2),7); assert np.isclose(krige(x,y,v,100,.1),7)

def test_project_split_and_normalization(tmp_path):
    synthetic(tmp_path, 1000)
    build(tmp_path, dict(CFG,split_mode='project'))
    a=load(tmp_path)
    for group in np.unique(a['groups']):
        assert len(np.unique(a['split'][a['groups']==group]))==1
    train=a['vals'][a['split']==0]
    np.testing.assert_allclose(a['mu'], np.nanmean(train,axis=0))
    np.testing.assert_allclose(a['sd'], np.nanstd(train,axis=0))
    with pytest.raises(FileExistsError):
        build(tmp_path,CFG)


def test_zero_reference_and_constant_ratio():
    from sdjepa.evaluate import skill_interval
    rng=np.random.default_rng(42)
    assert np.isnan(skill_interval(np.zeros((6,2)),rng,50)[0])
    assert skill_interval(np.tile([1.,2.],(6,1)),rng,50)==(.5,.5,.5,50)


def test_crs_must_be_verified(tmp_path):
    import pytest
    from sdjepa.data import prepare
    with pytest.raises(ValueError,match='source_crs'):
        prepare(tmp_path,{'longitude':['LON'],'latitude':['LAT']})


def test_padding_cannot_affect_prediction():
    model=SDJEPA(h=32)
    mask=torch.ones(2,3,6)
    ctx=torch.randn(2,3,6)
    rel=torch.randn(2,3,3)
    valid=torch.tensor([[True,True,False]]*2)
    pred=model(ctx,mask,rel,valid)[1]
    ctx[:,2]+=100
    rel[:,2]-=100
    torch.testing.assert_close(pred,model(ctx,mask,rel,valid)[1])


def test_average_upper_bound_is_synthetic_only():
    from sdjepa.benchmark import predict
    a = dict(contexts=np.array([[[1,2]]]),xy=np.array([[0.,0.],[1.,1.],[1.,-1.]]),
             vals=np.array([[0.,0.],[0.,100.],[0.,100.]]),spt_upper=np.inf)
    for method,params in [('idw',(2.,)),('kriging',(50.,.1))]:
        assert np.isclose(predict(a,0,0,1,method,params),100.)
        assert np.isclose(predict(dict(a,spt_upper=50.),0,0,1,method,params),50.)


@pytest.mark.parametrize('family',['exponential','spherical','matern32'])
def test_covariance_symmetry_and_constant(family):
    x=np.array([[-20.,0.],[20.,0.]])
    y=np.zeros(2)
    for values in ([4.,12.],[8.,8.]):
        assert np.isclose(krige(x,y,np.array(values),100.,.1,2.,np.pi/4,family),8.)
    assert np.isclose(idw(x,y,np.array([4.,12.]),2.,1),4.)


def test_geometry():
    from sdjepa.pilot import geometry
    a=dict(vals=np.ones((4,1)),contexts=np.array([[[1,2,3]]]),
           xy=np.array([[0.,0.],[1.,0.],[-1.,1.],[-1.,-1.]]))
    assert geometry(a,0,0,0)=='interior'
    a['xy'][0]=[2.,2.]
    assert geometry(a,0,0,0)=='exterior_or_boundary'
    a['vals'][1,0]=np.nan
    assert geometry(a,0,0,0)=='sparse'
