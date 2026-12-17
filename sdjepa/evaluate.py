from pathlib import Path
import numpy as np
import pandas as pd
from .data import save_json

KEY=['row','split','block','gap_m','target']
def evaluate(root,cfg):
    root=Path(root); paths=[root/'baseline/predictions.csv',*sorted(root.glob('models/*/predictions.csv'))]; frames=[pd.read_csv(p) for p in paths if p.exists()]; data=pd.concat(frames,ignore_index=True); assert not data.duplicated(KEY+['method']).any()
    required={'idw','kriging','anisotropic_kriging','sdjepa','jepa_no_distance','supervised_spatial','supervised_no_distance'}; assert required<=set(data.method),f'Missing {required-set(data.method)}'
    # Intersection cohort for point-error comparisons; report coverage separately.
    coverage=data.assign(available=np.isfinite(data.pred)).groupby(['split','gap_m','target','method']).available.agg(['count','sum','mean']).reset_index()
    pred=data.pivot(index=KEY,columns='method',values='pred').reset_index(); truth=data.groupby(KEY).truth.first().reset_index(); p=pred.merge(truth,on=KEY); p=p.dropna(subset=sorted(required)); p=p[np.isfinite(p[list(required)]).all(axis=1)]
    rng=np.random.default_rng(cfg['seed']); metrics=[]; skill=[]; calibration=[]; out=root/'evaluation'; out.mkdir(exist_ok=True)
    for (gap,t),te in p[p.split==2].groupby(['gap_m','target']):
        va=p[(p.split==1)&(p.gap_m==gap)&(p.target==t)]
        for m in sorted(required):
            e=te[m]-te.truth; metrics.append({'gap_m':gap,'target':t,'method':m,'n':len(te),'blocks':te.block.nunique(),'rmse':np.sqrt(np.mean(e**2)),'mae':np.mean(abs(e)),'bias':np.mean(e)})
            # Descriptive validation-calibrated symmetric intervals; spatial dependence precludes exchangeability guarantee.
            if len(va)>=20:
                r=np.sort(abs(va[m]-va.truth).to_numpy()); k=min(len(r)-1,int(np.ceil((len(r)+1)*.9))-1); q=r[k]; calibration.append({'gap_m':gap,'target':t,'method':m,'n_val':len(va),'n_test':len(te),'coverage90':np.mean(abs(e)<=q),'width':2*q})
        for base in sorted(required-{'sdjepa'}):
            v=te.assign(e1=(te.sdjepa-te.truth)**2,e0=(te[base]-te.truth)**2).groupby('block')[['e1','e0']].sum().to_numpy(); s=1-v[:,0].sum()/max(v[:,1].sum(),1e-12); lo=hi=np.nan
            if len(v)>=5:
                b=v[rng.integers(len(v),size=(cfg['bootstrap_reps'],len(v)))].sum(1); ss=1-b[:,0]/np.maximum(b[:,1],1e-12); lo,hi=np.quantile(ss,[.025,.975])
            skill.append({'gap_m':gap,'target':t,'baseline':base,'n':len(te),'blocks':len(v),'skill':s,'lo95':lo,'hi95':hi})
    for name,rows in [('metrics',metrics),('skill',skill),('calibration',calibration)]:pd.DataFrame(rows).to_csv(out/f'{name}.csv',index=False)
    coverage.to_csv(out/'coverage.csv',index=False); p.to_csv(out/'paired_predictions.csv',index=False)
    save_json(out/'summary.json',{'paired_test_rows':int(sum(p.split==2)),'note':'Pilot exploratory results; block bootstrap CIs descriptive, no global multiple-comparison correction. Gap denotes exclusion radius, not chainage. Validation residual intervals are not kriging-native posterior intervals.'}); return {'paired_test_rows':int(sum(p.split==2))}
