import json
from pathlib import Path
import numpy as np
import torch
from sdjepa.data import synthetic
from sdjepa.split import build,load
from sdjepa.benchmark import idw,krige,episodes
from sdjepa.train import batch
from sdjepa.model import SDJEPA

CFG=json.loads((Path(__file__).parents[1]/'configs/smoke.json').read_text())
def test_spatial_split_and_model(tmp_path):
    synthetic(tmp_path,1000);build(tmp_path,CFG);a=load(tmp_path); ix=a['contexts']; assert np.all(a['split'][ix[ix>=0]]==0)
    for j,g in enumerate(a['gaps']):assert np.all(a['distances'][:,j,:][ix[:,j,:]>=0]>=max(g,1)-1e-4)
    for b in np.unique(a['blocks']):assert len(np.unique(a['split'][a['blocks']==b]))==1
    i,g=episodes(a,CFG,0); args=batch(a,i[:8],g[:8],'cpu'); model=SDJEPA(h=32); loss=model.loss(*args,pretrain=True);loss.backward();assert torch.isfinite(loss); assert all(p.grad is None for p in model.target.parameters());model.update_target();assert torch.isfinite(model.loss(*args,pretrain=False))

def test_constant_field():
    x=np.array([[0.,0.],[10.,0.],[5.,10.]]);y=np.array([4.,3.]);v=np.ones(3)*7
    assert np.isclose(idw(x,y,v,2),7); assert np.isclose(krige(x,y,v,100,.1),7)
