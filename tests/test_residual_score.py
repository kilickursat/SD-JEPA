import numpy as np
from sdjepa.residual_score import project_quantile,bands

def test_group_scales():
    t=np.arange(20,dtype=float)
    grp=np.repeat(np.arange(10),2)
    assert project_quantile(t,np.zeros(20),np.ones(20)*2,grp,.90)==9.5
    assert np.isnan(project_quantile(t,np.zeros(20),np.ones(20),grp,.99))

def test_truncated_interval_score():
    hit,w,s=bands(2.,np.ones(3),np.array([1.,5.,4.]),np.array([0.,2.,8.]),.9)
    np.testing.assert_array_equal(hit,[True,False,False])
    np.testing.assert_allclose(w,[3.,4.,4.])
    np.testing.assert_allclose(s,[3.,24.,44.])
