import numpy as np
import pandas as pd
from sdjepa.corridor import choose_windows, validate_windows, flank_indices, query_metadata

C=dict(k=24,buffer_m=25,flank_m=250,gaps_m=[100,200],center_spacing_m=800,
       train_exclusion_m=650,validation_fraction=.2,split_seed=42,bootstrap_block_m=10000)

def test_closed_buffer_and_flank():
    s=np.array([-326,-325,-76,-75,-51,-50,0,50,75,76,325,326])
    left,right=flank_indices(s,0,100,C)
    assert list(left)==[2,1] and list(right)==[9,10]
    left,right=flank_indices(s,0,200,C)
    assert list(left)==[1,0] and list(right)==[10,11]

def test_masks_and_holdout():
    # Distinct projects, oblique axes and an overlapping pair.
    p=np.repeat(np.arange(40),21)
    s=np.tile(np.arange(0,501,25),40)
    t=np.sin(s)
    d=pd.DataFrame(dict(site_id=np.arange(len(p)),project_id=p,
               x=.6*s-.8*t+np.maximum(p,1)*2000,y=.8*s+.6*t))
    lines=pd.DataFrame(dict(site_id=d.site_id,project=p,s_m=s,offset_m=t))
    windows=choose_windows(d,lines,C)
    assert len(windows)==39
    pos=np.vstack([d[['x','y']],[-5000,-5000]])
    validate_windows(windows,np.arange(len(pos))==len(p),pos,C)
    assert {m['role'] for m in windows}=={1,2}
    m=windows[0]
    v=np.ones((len(pos),6))
    i=m['queries'][0]
    _,a=query_metadata(m,i,pos,v,C)
    assert a['sides']==2 and a['along_span_m']>C['gaps_m'][m['g']]+50
    v[[r for r in m['support'] if m['s'][r]<0],0]=np.nan
    _,a=query_metadata(m,i,pos,v,C)
    assert a['sides']==1 and np.isnan(a['along_span_m'])
