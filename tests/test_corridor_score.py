import numpy as np
import pandas as pd
from sdjepa.corridor_score import intervals,evaluate

def test_project_and_site_weights():
    sq=np.array([[1.,4.]]*6+[[9.,36.]])
    gain,lo,hi,bal=intervals(sq,[0,0,1,2,3,4,5],np.random.default_rng(1),100)
    for a in [gain,lo,hi]:
        np.testing.assert_allclose(a,[0,.75])
    np.testing.assert_allclose(bal,np.sqrt([14/6,56/6]))
    assert np.isnan(intervals(sq,[0]*7,np.random.default_rng(1),100)[1]).all()

def test_average_loss_over_training_seeds(tmp_path):
    q=pd.DataFrame(dict(project=range(12),cluster=range(12),sides=[1,2]*6,
        gap_m=[100,100,200,200]*3,nearest_m=80.,nearest_along_m=70.,along_span_m=185.,
        euclidean_span_m=190.,support_n=3,bedrock_n=2))
    y=np.ones(12)*10
    net=np.ones((12,2,8))*11
    net[:,1,:]=9.
    evaluate(q,y,np.full((12,6),12.),net,[11,29],50,tmp_path)
    table=pd.read_csv(tmp_path/'performance.csv')
    assert (table[table.method=='sdjepa'].rmse_m==1).all()
    assert (table[table.method=='sdjepa'].bias_m==0).all()
    assert (table[table.method=='idw'].skill==.75).all()
