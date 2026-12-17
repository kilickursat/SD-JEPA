"""Format the existing aggregate CSV exports into two manuscript tables."""
from pathlib import Path
import sys
import csv

src=Path(sys.argv[1])
out=Path(__file__).parent/'corridor'

def rows(name):
    with (src/(name+'.csv')).open() as f:
        return [r for r in csv.DictReader(f) if r['support']=='both']

def table(filename,columns,heads,items):
    header=r'\begin{center}\small\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}'+columns+r'@{}}\toprule'
    lines=[header,heads+r'\\\midrule']
    for row in items:
        lines.append(' & '.join(row)+r'\\')
    lines.append(r'\bottomrule\end{tabular*}\end{center}')
    (out/filename).write_text('\n'.join(lines)+'\n')

names={'sdjepa':'SD-JEPA','supervised_spatial':'Supervised spatial',
       'supervised_no_distance':'Supervised without distance','bedrock_sdjepa':'Bedrock-only SD-JEPA',
       'idw':'IDW','selected_kriging':'Selected kriging','cokriging':'Co-kriging'}
data={r['method']:r for r in rows('performance') if r['gap_m']=='pooled'}
items=[]
for k,label in names.items():
    r=data[k]
    metrics=[f"{float(r[x]):.3f}" for x in ['rmse_m','mae_m','bias_m']]
    gain='---' if k=='sdjepa' else f"{float(r['skill']):+.2%}".replace('%',r'\%')
    items.append([label]+metrics+[gain])
table('primary.tex','lrrrr','Method & RMSE & MAE & Bias & MSE gain',items)

items=[]
for r in rows('geometry'):
    if r['gap_m']=='pooled':continue
    items.append([r['gap_m']+' m',r['sites'],r['projects']]+[f"{float(r[x+'_median']):.1f}"
                 for x in ['nearest_m','along_span_m','euclidean_span_m']])
table('geometry.tex','lrrrrr','Gap & Sites & Projects & Nearest & Along axis & Straight line',items)
