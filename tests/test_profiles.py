from sdjepa.profiles import nearest_tests, depth_labels, baseline
import pandas as pd
import numpy as np

def test_no_cross_site_match():
    site=np.array([0,0,2])
    depth=np.array([1.,2.,3.])
    val=np.array([15.,25.,35.])
    ctx=np.array([[0,-1,1,2],[0,1,2,-1]])
    x,z=nearest_tests(site,depth,val,ctx,np.array([1.5,2.8]),.5)
    np.testing.assert_array_equal(x,[[15,-1,-1,-1],[-1,-1,35,-1]])

def test_layer_contact_and_overlap():
    d=pd.DataFrame(dict(row=[0,0,1,1],LRE=['O']*4,LTOP=[0,1.5,0,.4],LBOT=[1.5,2,1,2],LTYP=['AS','F','F','AS']))
    a,thin=depth_labels(d,2,dict(classes=['AS','F'],depths=[.5,1.5,2.5]))
    np.testing.assert_array_equal(a,[[0,1,-1],[-1,0,-1]])
    assert thin[0,1]

def test_indicator_probabilities():
    rng=np.random.default_rng(1)
    a=dict(i=np.arange(12),role=np.repeat([1,2],6),ctx=np.tile([12,13,-1],(12,1)),pos=rng.normal(size=(14,2)),
           x=np.tile([2,6,-1],(12,1)),y=np.array([2]*6+[-1]*6))
    p,_=baseline(a,'layer')
    np.testing.assert_allclose(p.sum(-1),1)
    assert (p>=0).all() and np.all(p[...,3:6]==0)
