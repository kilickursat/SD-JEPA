"""Exploratory summaries only. All computation and row-level data stay on Modal."""
import json
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd
from .data import TARGETS, save_json
from .split import load
from .evaluate import REQUIRED
from .train import MODES


def check_splits(root, cfg):
    a = load(root)
    train = a['split']==0
    manifest = pd.read_csv(root/'splits/manifest.csv',dtype={'site_id':str})
    if manifest.site_id.duplicated().any() or manifest.groupby('block').split.nunique().max()!=1:
        raise ValueError('Split leakage')
    np.testing.assert_allclose(np.nanmean(a['vals'][train],axis=0),a['mu'])
    np.testing.assert_allclose(np.nanstd(a['vals'][train],axis=0),a['sd'])
    for j,gap in enumerate(a['gaps']):
        ids = a['contexts'][:,j]
        valid = ids>=0
        d = a['distances'][:,j][valid]
        if not train[ids[valid]].all() or (d<max(gap,1)-1e-4).any() or (d>cfg['max_radius_m']).any():
            raise ValueError('Invalid context or exclusion radius')
    return manifest.groupby('split').block.nunique().to_dict()


def geometry(a,row,j,t):
    # The query is interior iff its supporting vectors span more than a semicircle.
    ix=a['contexts'][row,j]
    ix=ix[ix>=0]
    ix=ix[np.isfinite(a['vals'][ix,t])]
    if len(ix)<3:
        return 'sparse'
    delta=a['xy'][ix]-a['xy'][row]
    theta=np.sort(np.arctan2(delta[:,1],delta[:,0]))
    gap=np.diff(theta,append=theta[0]+2*np.pi).max()
    return 'interior' if gap<np.pi-1e-10 else 'exterior_or_boundary'


def summarize(root, source):
    a=load(root)
    out=root/'evaluation'
    paired=pd.read_csv(out/'paired_predictions.csv')
    te=paired[paired.split==2].copy()
    manifest=pd.read_csv(root/'splits/manifest.csv',dtype={'site_id':str})
    # Retrospective query-only flag. Never accessible to a predictor.
    spt=pd.read_csv(source/'raw/koreageotechdb_spt_v1.0.csv',usecols=['STID','SRE'],dtype=str)
    flagged=set(spt.loc[spt.SRE.str.contains('PR',na=False),'STID'])
    te['pr']=te.row.map(manifest.site_id).isin(flagged)
    gaps=list(a['gaps'])
    te['support']=[geometry(a,r.row,gaps.index(r.gap_m),TARGETS.index(r.target)) for r in te.itertuples()]
    rows=[]
    for (target,gap),group in te.groupby(['target','gap_m']):
        subsets={name:part for name,part in group.groupby('support')}
        if target!='BRDPG':
            subsets['query_without_PR']=group[~group.pr]
        for label,part in subsets.items():
            if part.empty:
                continue
            for method in sorted(REQUIRED):
                e=part[method]-part.truth
                rows.append(dict(target=target,gap_m=gap,subset=label,method=method,n=len(part),
                                 rmse=np.sqrt(np.mean(e**2)),mae=abs(e).mean()))
    pd.DataFrame(rows).to_csv(out/'sensitivity.csv',index=False)
    threshold=json.loads((root/'config.json').read_text())['config']['min_neighbors']
    totals=[]
    for t,target in enumerate(TARGETS):
        raw=int(np.sum((a['split']==2)&np.isfinite(a['vals'][:,t])))
        for j,g in enumerate(gaps):
            mask=(a['split']==2)&np.isfinite(a['vals'][:,t])
            eligible=int(np.sum(mask&((a['contexts'][:,j]>=0).sum(1)>=threshold)))
            group=te[(te.target==target)&(te.gap_m==g)]
            totals.append(dict(target=target,gap_m=int(g),observed=raw,eligible=eligible,
                               paired=len(group),median_target_distance_m=group.target_nearest_m.median(),
                               median_target_neighbors=group.target_neighbors.median()))
    pd.DataFrame(totals).to_csv(out/'support.csv',index=False)
    scores=pd.read_csv(out/'metrics.csv')
    table=scores.pivot(index=['target','gap_m','n','clusters'],columns='method',values='rmse').reset_index()
    table.to_csv(out/'rmse.csv',index=False)
    runtime=[]
    for mode in MODES:
        folder=root/'models'/mode
        hist=pd.read_csv(folder/'history.csv')
        best=hist[hist.stage=='supervised'].sort_values('val_supervised_mse').iloc[0]
        meta=json.loads((folder/'runtime.json').read_text())
        runtime.append(dict(mode=mode,seconds=meta['seconds'],samples=int(hist.samples.sum()),
                            best_epoch=int(best.epoch),validation_mse=best.val_supervised_mse,
                            min_predictor_std=hist.val_latent_std.min(),min_teacher_std=hist.val_teacher_std.min(),
                            final_rank=hist.val_latent_effective_rank.iloc[-1]))
    pd.DataFrame(runtime).to_csv(out/'training.csv',index=False)
    # Only small, aggregate artifacts may leave the volume.
    with ZipFile(root/'aggregate.zip','x',compression=ZIP_DEFLATED) as z:
        for file in sorted(out.rglob('*')):
            if file.is_file() and file.name!='paired_predictions.csv' and file.suffix in ('.csv','.json','.svg'):
                z.write(file,file.relative_to(root))
        for file in ['baseline/settings.json','baseline/validation.csv','config.json','splits/summary.json',
                     'cpu.json','gpu.json','environment.json','tests.txt']:
            z.write(root/file,file)
        for mode in MODES:
            z.write(root/'models'/mode/'history.csv',f'models/{mode}/history.csv')
    return table[table.gap_m==100].round(4).to_dict('records')
