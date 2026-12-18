import numpy as np
from sdjepa.geo import windows,gaps_for_line

def test_contiguous_with_buffer():
    s=np.arange(0,501,25.)
    c=dict(buffer_m=25,max_flank_m=100)
    left,right=windows(s,100,c)
    assert left[10]==6 and right[10]==14
    assert left[0]==right[-1]==-1
    for i in range(len(s)):
        assert left[i]<0 or s[i]-s[left[i]]>75
        assert right[i]<0 or s[right[i]]-s[i]>75

def test_orientation():
    points=np.array([[float(i),float(i)] for i in range(0,501,25)])
    ix,s,t=gaps_for_line(points,dict(aspect=4,half_width_m=50,min_sites=10,min_span_m=200))
    np.testing.assert_allclose(s,np.arange(0,501,25)*np.sqrt(2))
    assert abs(t).max()<1e-8

def test_batched_equivalence():
    from sdjepa.cv_base import grouped,estimate,grids
    from sdjepa.benchmark import predict
    rng=np.random.default_rng(987)
    d=dict(pos=rng.uniform(0,300,(30,2)),values=rng.normal(8,1,(30,1)),ix=np.arange(24)[None,None,:].repeat(3,axis=0))
    d['ix'][1,0,4:]=-1
    d['ix'][2,0,:]=-1
    d['values'][3,0]=np.nan
    old=dict(vals=d['values'],contexts=d['ix'],xy=d['pos'])
    # Use noncoincident queries for both implementations.
    d['ix']+=np.where(d['ix']>=0,3,0)
    batches=grouped(d,np.arange(3),np.zeros(3,dtype=int),0)
    for method,grid in grids().items():
        for params in grid:
            pred=estimate(batches,3,params)
            ref=[predict(old,i,0,0,method,params) for i in range(3)]
            np.testing.assert_allclose(pred,ref,rtol=1e-8,equal_nan=True)
