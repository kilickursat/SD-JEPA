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
