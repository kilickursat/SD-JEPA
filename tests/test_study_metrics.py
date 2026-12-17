import numpy as np
import pandas as pd
from sdjepa.study_metrics import threshold,calibrate,metrics

def test_empirical_spacing():
    a=pd.DataFrame(dict(d=np.repeat([190.,260.,350.,480.,680.],6),project=np.arange(30),truth=0.,
                          idw=np.repeat([1.,2.,1.,3.,7.],6)))
    t=threshold(a,'d')
    assert list(t.required_reduction.notna())==[False,True,False,True,False]
    assert t.required_reduction.iloc[1]==.75

def test_calibration_whole_projects():
    a=pd.DataFrame(dict(sides=2,project=np.repeat(np.arange(10),2),truth=0.,gap_m=100,
                         idw=np.arange(20)))
    cal=calibrate(a,['idw'],.90)
    assert cal['2']['idw']==19.
    r=metrics(a,cal,['idw'],'test',.90)
    assert (r.project_coverage==1.).all()
