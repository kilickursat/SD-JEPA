import numpy as np
from sdjepa.corridor_base import weights, training_correlation, samples, predict

def test_ordinary_constraints_and_full_system():
    x=np.array([-7.,-7.,5.,9.,9.])
    d=abs(x[:,None]-x)
    p=np.array([0,1,0,0,1])
    corr=np.array([[1.,.7],[.7,1.]])
    w=weights(d,abs(x),p,corr,10.,.1,1.,True)
    f=np.eye(2)[p]
    np.testing.assert_allclose(f.T@w,[1.,0.],atol=1e-10)
    mat=np.exp(-d/10.)*corr[p[:,None],p]+np.eye(5)*.1
    augmented=np.block([[mat,f],[f.T,np.zeros((2,2))]])
    target=np.r_[np.exp(-abs(x)/10.)*corr[p,0],1.,0.]
    np.testing.assert_allclose(w,np.linalg.solve(augmented,target)[:5],atol=1e-10)
    single=weights(d,abs(x),p,corr,10.,.1,0.,False)
    assert (single[p==1]==0).all()

def test_secondary_value_and_hidden_truth():
    a=dict(values=np.array([[10.,np.nan],[14.,9.],[18.,13.],[np.nan,20.],[11.,6.],[np.nan,np.nan]]),
           pos=np.arange(12).reshape(6,2),mu=np.array([14.,12.]),sd=np.array([3.,4.]),
           split=np.array([0,0,0,3,3,2]),ix=np.array([[[3,4,-1]]]*6))
    b=training_correlation(a)
    def estimate():
        return predict(samples(a,[5],[0],True),training_correlation(a),14,3,(20.,.1,1.,False))[0]
    old=estimate()
    a['values'][5]=1e6
    assert old==estimate()
    a['values'][3,1]=1.
    assert abs(estimate()-old)>1e-3
    np.testing.assert_allclose(b,training_correlation(a))
