import numpy as np
from sdjepa.corridor_diagnostics import influence

def test_delete_whole_project():
    scores=np.array([[1.,1.],[1.,4.],[16.,9.]])
    full,share,loo,n=influence(np.array([0,0,1]),scores)
    np.testing.assert_allclose(share,[16/18,9/14])
    np.testing.assert_allclose(loo,[[4,3],[1,np.sqrt(2.5)]])
    np.testing.assert_allclose(full,[np.sqrt(6),np.sqrt(14/3)])
    np.testing.assert_array_equal(n,[2,1])
