"""Typeset the verified exported statistics, with no raw observations."""
from pathlib import Path
import sys,csv
src=Path(sys.argv[1])
out=Path(__file__).parent/'preprint'
def read(s):
    with (src/s).open() as f:
        return list(csv.DictReader(f))
def table(name,head,rows):
    cols='l'+'r'*(len(head)-1)
    s=[r'\begin{center}\small\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}'+cols+r'@{}}\toprule',
       ' & '.join(head)+r'\\\midrule']
    s+=[' & '.join(row)+r'\\' for row in rows]
    s+=[r'\bottomrule\end{tabular*}\end{center}']
    (out/(name+'.tex')).write_text('\n'.join(s)+'\n')
def pct(x):
    return format(float(x),'.2%').replace('%',r'\%')
def num(x):
    return format(float(x),'.3f')
names=dict(sdjepa='SD-JEPA',idw='IDW',selected_kriging='Selected kriging',supervised_spatial='Supervised spatial',
           ordinary='Ordinary kriging',jepa_no_distance='JEPA, no distance',supervised_no_distance='Supervised, no distance')
rows=[]
for r in read('evaluate/regional.csv'):
    rows.append([names[r['method']],num(r['rmse']),num(r['mae']),num(r['bias'])]+
        (['---','---'] if r['method']=='sdjepa' else [pct(r['gain']),pct(r['lo975'])+' to '+pct(r['hi975'])]))
table('regional',['Method','RMSE','MAE','Bias','Gain','97.5\\% interval'],rows)
x={r['from_m']:r for r in read('review2/spacing.csv')}
rows=[]
for r in read('review2/distance_targets.csv'):
    if not r['required_reduction']:continue
    m=x[r['from_m']]
    rows.append([r['from_m']+'--'+r['below_m']+' m',r['projects'],m['projects'],pct(r['required_reduction']),pct(m['gain'])])
table('spacing',['Span','Validation projects','Test projects','Target','Observed gain'],rows)
y={(r['method'],r['task']):r for r in read('review2/profiles.csv') if r['subset']=='all'}
rows=[]
for v in read('review2/contacts.csv'):
    m=v['method']
    z=y[m,'layer']
    rows.append([names[m],num(z['macro_f1']),num(z['brier']),num(v['f1']),num(y[m,'spt']['rmse'])])
table('profiles',['Method','Macro-F1','Brier','Contact F1','SPT RMSE'],rows)

extension=Path(sys.argv[2]).resolve()
def ext(file):
    return {r['method']:r for r in read(extension/file)
            if r['group']=='all' and r.get('nominal','0.9')=='0.9'}
score=ext('comparison.csv')
coverage=ext('intervals.csv')
rows=[]
for method,label in [('residual_sdjepa','Residual SD-JEPA'),('residual_supervised','Residual supervised'),
                     ('sdjepa','Original SD-JEPA'),('fallback','One-sided IDW rule'),
                     ('idw','IDW'),('selected_kriging','Selected kriging'),('cokriging','Co-kriging')]:
    r=score[method]
    b=coverage[method]
    rows.append([label,num(r['rmse']),pct(b['site_coverage']),pct(b['project_coverage']),
                 format(float(b['width']),'.2f'),format(float(b['interval_score']),'.2f'),num(r['weighted_score'])])
table('residual',['Method','RMSE','Sites','Projects','Width','IS','WIS'],rows)

world=Path(sys.argv[3]).resolve()
test={r['method']:r for r in read(world/'performance.csv')
      if r['country']=='external' and r['group']=='all' and r['nominal']=='0.9' and r['state']=='after'}
rows=[]
for method,label in [('sdjepa','SD-JEPA'),('supervised','Supervised'),('ordinary','Ordinary kriging'),
                     ('idw','IDW'),('jepa_plain','JEPA, no bias'),('supervised_plain','Supervised, no bias'),
                     ('sdjepa_25',r'SD-JEPA, 25\%'),('supervised_25',r'Supervised, 25\%')]:
    r=test[method]
    rows.append([label,num(r['rmse']),num(r['wis']),pct(r['site_coverage']),pct(r['project_coverage']),
                 format(float(r['width']),'.2f'),num(r['variogram'])])
table('transfer',['Method','RMSE','WIS','Sites','Areas','Width','VS'],rows)

korea={(r['method'],r['state']):r for r in read(world/'performance.csv')
       if r['country']=='dev' and r['group']=='all' and r['nominal']=='0.9'}
rows=[]
for method,label in [('sdjepa','SD-JEPA'),('supervised','Supervised'),('ordinary','Ordinary kriging'),('idw','IDW')]:
    a,b=korea[method,'before'],korea[method,'after']
    rows.append([label,num(a['rmse']),num(b['rmse']),num(a['wis']),num(b['wis']),pct(b['project_coverage'])])
table('korea_joint',['Method','RMSE pre','RMSE post','WIS pre','WIS post','Covered post'],rows)
