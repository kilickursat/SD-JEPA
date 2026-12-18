from pathlib import Path
import numpy as np
import pandas as pd
from .data import save_json, TARGETS
from .split import load
from .benchmark import episodes

KEY = ['row', 'split', 'gap_m', 'target']
REQUIRED = {'idw','kriging','anisotropic_kriging','sdjepa','jepa_no_distance',
            'supervised_spatial','supervised_no_distance'}


def skill_interval(errors, rng, reps):
    """Input columns are sums of squared errors per independent resampling unit."""
    model, base = errors.sum(0)
    if base == 0:
        return np.nan, np.nan, np.nan, 0
    score = 1 - model/base
    if len(errors) < 5:
        return score, np.nan, np.nan, 0
    samples = errors[rng.integers(len(errors), size=(reps,len(errors)))].sum(1)
    valid = samples[samples[:,1] > 0]
    if not len(valid):
        return score, np.nan, np.nan, 0
    lo, hi = np.quantile(1-valid[:,0]/valid[:,1], [.025,.975])
    return score, lo, hi, len(valid)


def paired(root, cfg):
    paths = [root/'baseline/predictions.csv', *sorted(root.glob('models/*/predictions.csv'))]
    data = pd.concat([pd.read_csv(path, dtype={'cluster':str}) for path in paths], ignore_index=True)
    if set(data.method) != REQUIRED or data.duplicated(KEY+['method']).any():
        raise ValueError('Missing, unexpected or duplicate method predictions')
    a = load(root)
    expected = []
    for split in (1,2):
        ids, gaps = episodes(a, cfg, split)
        for i,g in zip(ids,gaps):
            for t,name in enumerate(TARGETS):
                if np.isfinite(a['vals'][i,t]):
                    expected.append((i,split,a['gaps'][g],name,a['vals'][i,t]))
    truth = pd.DataFrame(expected, columns=KEY+['observed'])
    checked = data.merge(truth, on=KEY, how='left', validate='many_to_one')
    if len(checked) != len(truth)*len(REQUIRED) or not np.allclose(checked.truth,checked.observed):
        raise ValueError('Predictions do not match the frozen episode labels or support')
    support = ['block','cluster','nearest_m','target_nearest_m','neighbors','target_neighbors']
    if (data.groupby(KEY)[support].nunique(dropna=False)>1).any().any():
        raise ValueError('Context geometry differs between methods')
    coverage = (data.assign(available=np.isfinite(data.pred))
                .groupby(['split','gap_m','target','method']).available
                .agg(['count','sum','mean']).reset_index())
    wide = data.pivot(index=KEY,columns='method',values='pred').reset_index()
    p = wide.merge(data[KEY+support+['truth']].drop_duplicates(KEY), on=KEY)
    p = p[np.isfinite(p[sorted(REQUIRED)]).all(axis=1)].copy()
    if set(p.split) != {1,2}:
        raise ValueError('No common validation or test cohort')
    return p, coverage


def evaluate(root,cfg):
    root = Path(root)
    p, coverage = paired(root, cfg)
    rng = np.random.default_rng(cfg['seed'])
    metrics, skill, calibration, distance = [], [], [], []
    out = root/'evaluation'
    out.mkdir(exist_ok=False)
    for (gap,t),te in p[p.split==2].groupby(['gap_m','target']):
        va = p[(p.split==1)&(p.gap_m==gap)&(p.target==t)]
        info = dict(gap_m=gap,target=t,n=len(te),clusters=te.cluster.nunique())
        bins = pd.cut(te.target_nearest_m,[0,25,50,100,200,500,1000,np.inf],right=False)
        for m in sorted(REQUIRED):
            e = te[m]-te.truth
            metrics.append(dict(**info,method=m,rmse=np.sqrt(np.mean(e**2)),
                                mae=np.mean(abs(e)),bias=np.mean(e)))
            for interval, errors in e.groupby(bins,observed=True):
                distance.append(dict(gap_m=gap,target=t,method=m,nearest_bin_m=str(interval),
                                     n=len(errors),rmse=np.sqrt(np.mean(errors**2))))
            if len(va)>=20:
                r = np.sort(abs(va[m]-va.truth).to_numpy())
                q = r[min(len(r)-1,int(np.ceil((len(r)+1)*.9))-1)]
                calibration.append(dict(**info,method=m,n_val=len(va),coverage90=np.mean(abs(e)<=q),width=2*q))
        for base in sorted(REQUIRED-{'sdjepa'}):
            v = te.assign(e1=(te.sdjepa-te.truth)**2,e0=(te[base]-te.truth)**2)
            errors = v.groupby('cluster')[['e1','e0']].sum().to_numpy()
            s,lo,hi,n = skill_interval(errors,rng,cfg['bootstrap_reps'])
            skill.append(dict(**info,baseline=base,skill=s,lo95=lo,hi95=hi,valid_reps=n))
    for name,rows in [('metrics',metrics),('skill',skill),('calibration',calibration),('distance',distance)]:
        pd.DataFrame(rows).to_csv(out/f'{name}.csv',index=False)
    coverage.to_csv(out/'coverage.csv',index=False)
    p.to_csv(out/'paired_predictions.csv',index=False)
    summary = dict(paired_test_rows=int(sum(p.split==2)),paired_validation_rows=int(sum(p.split==1)),
                   test_sites=int(p[p.split==2].row.nunique()),resampling_unit=cfg['split_mode'],
                   note='Exploratory radial gaps. Intervals are descriptive. Zero baseline MSE gives undefined skill.')
    save_json(out/'summary.json',summary)
    return summary
