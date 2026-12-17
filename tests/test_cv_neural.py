import torch
import numpy as np
from sdjepa.cv_neural import initialize,losses,forward,clip_and_update,run
from sdjepa.model import SDJEPA
from sdjepa.data import checksum

def test_independent_gradients():
    h=16
    w,spatial,pre=initialize([11,29],h,'cpu')
    args=[torch.randn(8,4,5,12),torch.rand(8,4,5)>.2,torch.randn(8,4,5,3),
          torch.randn(8,4,6),(torch.rand(8,4,6)>.2).float()]
    args[1][:,:,0]=True
    vector=losses(w,spatial,pre,*args)
    vector.sum().backward()
    z=forward(w,spatial,*args[:3])[2]
    for index in range(8):
        m=SDJEPA(h=h,spatial=bool(spatial[index]))
        m.load_state_dict({k:v[index].detach() for k,v in w.items()})
        x,valid,r,y,mask=[a[index] for a in args]
        ctx,obs=x.chunk(2,-1)
        ref=m.loss(ctx,obs,r,valid,y,mask,bool(pre[index]))
        torch.testing.assert_close(ref,vector[index],rtol=1e-5,atol=1e-6)
        torch.testing.assert_close(m(ctx,obs,r,valid)[1],z[index],rtol=1e-5,atol=1e-6)
        ref.backward()
        for k,p in m.named_parameters():
            if p.requires_grad:
                torch.testing.assert_close(w[k].grad[index],p.grad if p.grad is not None else torch.zeros_like(p),
                                           rtol=1e-4,atol=1e-6)

def test_fit_cpu(tmp_path):
    cfg=dict(k=4,training_seeds=[11,29],epochs_pretrain=1,epochs_supervised=2,hidden=16,
             steps_per_epoch=2,batch=8,min_neighbors=2,gaps_m=[0,100],lr=.0005)
    rng=np.random.default_rng(3)
    v=rng.normal(10,2,size=(100,6)).astype('float32')
    np.savez(tmp_path/'episodes.npz',values=v,pos=rng.normal(size=(100,2)),ix=rng.integers(0,60,(100,2,4)),
             split=np.repeat([0,1,2],[60,20,20]),mu=v[:60].mean(0),sd=v[:60].std(0))
    (tmp_path/'sites.csv').write_text('synthetic')
    meta=dict(fold=0,sha256=checksum(tmp_path/'episodes.npz','sha256'),sites_sha256=checksum(tmp_path/'sites.csv','sha256'))
    info=run(tmp_path,cfg,meta,lambda:None,'cpu')
    assert info['fits']==8
    assert np.load(tmp_path/'neural/pred.npz')['pred'].shape==(8,40,6)
