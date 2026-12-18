import numpy as np
from sdjepa.cv_score import compare,directions

def test_cluster_bootstrap_and_sign():
    sq=np.ones((16,8))*2
    sq[:,4]=1
    point,lo,hi,n=compare(sq,np.repeat(np.arange(8),2),np.random.default_rng(1),2000)
    assert n==8
    assert point[0]==lo[0]==hi[0]==.5
    assert point[4]==lo[4]==hi[4]==0.

def test_direction_geometry():
    a=dict(pos=np.array([[0.,0.],[1.,0.],[0.,1.],[-1.,-1.],[4.,4.]]),
           values=np.ones((5,1)),dist=np.ones((5,1,4)),ix=np.tile([1,2,3,-1],(5,1,1)))
    groups,_,count=directions(a,np.array([0,4]),np.array([0,0]),0)
    assert groups.tolist()==[1,2] and count.tolist()==[3,3]
    a['values'][1,0]=np.nan
    assert directions(a,np.array([0]),np.array([0]),0)[0][0]==0
