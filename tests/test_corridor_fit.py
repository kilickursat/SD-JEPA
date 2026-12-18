import numpy as np
import torch
from sdjepa.cv_neural import CorridorEpisodes,run,CORRIDOR_MODES
from sdjepa.corridor import sha

def test_mask_only_and_hidden_queries(tmp_path):
    cfg=dict(k=5,training_seeds=[11,29],epochs_pretrain=1,epochs_supervised=2,hidden=16,
             steps_per_epoch=2,batch=8,min_neighbors=1,gaps_m=[100,200],lr=.0005)
    rng=np.random.default_rng(3)
    v=rng.normal(10,2,size=(100,6)).astype('float32')
    v[2,0]=np.nan
    v[80:]=np.nan
    a=dict(values=v,pos=rng.normal(size=(100,2)),ix=np.tile([0,1,2,3,-1],(100,2,1)),
           split=np.repeat([0,1,2],[60,20,20]),mu=np.nanmean(v[:60],0),sd=np.nanstd(v[:60],0))
    data=CorridorEpisodes(a,cfg,'cpu')
    x,valid,r,y,mask=data.batch(1,torch.zeros((16,2),dtype=torch.long))
    assert valid[:4,:,2].all() and not valid[4:8,:,2].any()
    assert not r[4:8,:,2].any()
    assert not mask[4:8,:,1:].any() and mask[:4,:,1:].all()
    assert not x[4:8,:,:,1:6].any() and not x[4:8,:,:,7:].any()
    assert not data.batch(2,torch.zeros((16,2),dtype=torch.long))[4].any()
    np.savez(tmp_path/'episodes.npz',**a)
    (tmp_path/'sites.csv').write_text('synthetic')
    meta=dict(fold=0,sha256=sha(tmp_path/'episodes.npz'),sites_sha256=sha(tmp_path/'sites.csv'))
    out=tmp_path/'models'
    out.mkdir()
    commits=[]
    result=run(tmp_path,cfg,meta,lambda:commits.append(1),'cpu',out)
    assert result['fits']==16 and len(commits)==4
    with np.load(out/'pred.npz') as z:
        assert z['pred'].shape==(16,40)
        assert list(z['modes'])==CORRIDOR_MODES
        assert np.isfinite(z['pred']).all()
