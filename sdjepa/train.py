import time,random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from .model import SDJEPA
from .split import load
from .benchmark import episodes,record
from .data import TARGETS,save_json

MODES=['sdjepa','supervised_spatial','jepa_no_distance','supervised_no_distance']

def batch(a,i,g,device):
    ix=a['contexts'][i,g]; valid=ix>=0; safe=np.maximum(ix,0); raw=a['vals'][safe]; m=np.isfinite(raw)&valid[...,None]; ctx=np.where(m,(raw-a['mu'])/a['sd'],0); rel=(a['xy'][safe]-a['xy'][i,None,:])/1000.; rel=np.concatenate([rel,np.linalg.norm(rel,axis=-1,keepdims=True)],axis=-1); rel=np.where(valid[...,None],rel,0)
    y=a['vals'][i]; ym=np.isfinite(y); y=np.where(ym,(y-a['mu'])/a['sd'],0)
    return tuple(torch.as_tensor(x,device=device,dtype=torch.bool if j==3 else torch.float32) for j,x in enumerate([ctx,m,rel,valid,y,ym]))

def train(root,cfg,mode,commit=lambda:None,device='cuda'):
    if mode not in MODES:raise ValueError(mode)
    if device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA requested but not available')
    torch.manual_seed(cfg['seed']); random.seed(cfg['seed']); rng=np.random.default_rng(cfg['seed']); a=load(root); root=Path(root); out=root/'models'/mode; out.mkdir(parents=True,exist_ok=False)
    model=SDJEPA(h=cfg['hidden'],spatial=mode in ['sdjepa','supervised_spatial']).to(device); ii,gg=episodes(a,cfg,0); vi,vg=episodes(a,cfg,1); assert len(ii)>0 and len(vi)>0
    # Each phase has independent optimizer; save best supervised model by validation MSE only.
    stages=([('pretrain',cfg['epochs_pretrain'])] if mode in ['sdjepa','jepa_no_distance'] else [])+[('supervised',cfg['epochs_supervised'])]; logs=[]; best=float('inf'); start=time.monotonic(); bestfile=out/'best.pt'
    if cfg.get('match_steps') and len(stages)==1:
        # Supervised controls see the same indices as the JEPA phase, with a supervised loss.
        stages.insert(0,('supervised_warmup',cfg['epochs_pretrain']))
    for stage,epochs in stages:
        opt=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=cfg['lr']); pre=stage=='pretrain'
        for ep in range(epochs):
            model.train(); losses=[]
            for _ in range(cfg['steps_per_epoch']):
                q=rng.integers(len(ii),size=cfg['batch']); args=batch(a,ii[q],gg[q],device); opt.zero_grad(); loss=model.loss(*args,pretrain=pre); assert torch.isfinite(loss); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step(); model.update_target(); losses.append(float(loss.detach()))
            model.eval(); num=den=0.; zlist=[]; teachers=[]
            with torch.no_grad():
                for j in range(0,len(vi),cfg['batch']):
                    ctx,m,rel,valid,y,ym=batch(a,vi[j:j+cfg['batch']],vg[j:j+cfg['batch']],device); z,p=model(ctx,m,rel,valid); num+=float((((p-y)**2)*ym).sum()); den+=float(ym.sum()); zlist.append(z.cpu().numpy()); teachers.append(model.target(torch.cat([y,ym],-1)).cpu().numpy())
            if den == 0 or not np.isfinite(num):
                raise ValueError('No finite validation score')
            val = num / den
            entry = dict(stage=stage, epoch=ep+1, loss=float(np.mean(losses)),
                         val_supervised_mse=val, samples=cfg['batch']*cfg['steps_per_epoch'])
            for kind, arrays in [('latent',zlist), ('teacher',teachers)]:
                vectors = np.concatenate(arrays)
                entry[f'val_{kind}_std'] = float(vectors.std(0).mean())
                singular = np.linalg.svd(vectors-vectors.mean(0), compute_uv=False)
                prob = singular[singular>0].astype(float)
                if len(prob):
                    prob /= prob.sum()
                entry[f'val_{kind}_effective_rank'] = float(np.exp(-prob@np.log(prob))) if len(prob) else 0.
            logs.append(entry)
            pd.DataFrame(logs).to_csv(out/'history.csv',index=False)
            torch.save({'model':model.state_dict(),'optimizer':opt.state_dict(),'stage':stage,'epoch':ep+1,'config':cfg,'mode':mode},out/'last.pt')
            if stage=='supervised' and val<best:best=val; torch.save(model.state_dict(),bestfile)
            commit()
            if ep==0 or (ep+1)%4==0:
                print(mode,stage,ep+1,'loss',entry['loss'],'validation',val,'dispersion',entry['val_latent_std'],flush=True)
    model.load_state_dict(torch.load(bestfile,map_location=device,weights_only=True)); model.eval(); records=[]
    with torch.no_grad():
        for split in [1,2]:
            ids,gs=episodes(a,cfg,split)
            for j in range(0,len(ids),cfg['batch']):
                i,g=ids[j:j+cfg['batch']],gs[j:j+cfg['batch']]; ctx,m,rel,valid,y,ym=batch(a,i,g,device); _,p=model(ctx,m,rel,valid); p=p.cpu().numpy()*a['sd']+a['mu']; p[:,0]=np.maximum(p[:,0],0); p[:,1:]=np.clip(p[:,1:],0,float(a['spt_upper']))
                for n,(row,gi) in enumerate(zip(i,g)):
                    for t in range(len(TARGETS)):
                        if np.isfinite(a['vals'][row,t]):records.append(record(a,row,gi,t,mode,p[n,t]))
    pd.DataFrame(records).to_csv(out/'predictions.csv',index=False); save_json(out/'runtime.json',{'seconds':time.monotonic()-start,'device':torch.cuda.get_device_name() if device=='cuda' else 'cpu','best_validation_standardized_mse':best,'latent_std_warning':bool(min(min(r['val_latent_std'],r['val_teacher_std']) for r in logs)<.01)}); commit(); return {'mode':mode,'best_val':best,'predictions':len(records),'history':logs}
