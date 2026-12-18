from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def render(root):
    out=Path(root)/'evaluation'; figdir=out/'figures'; figdir.mkdir(exist_ok=True); data=pd.read_csv(out/'metrics.csv'); skill=pd.read_csv(out/'skill.csv')
    for target,d in data.groupby('target'):
        fig,ax=plt.subplots(figsize=(7,4));
        for method,g in d.groupby('method'):
            g=g.sort_values('gap_m');ax.plot(g.gap_m,g.rmse,marker='o',label=method)
        ax.set(xlabel='Minimum context exclusion radius (m)',ylabel='RMSE (m)' if target=='BRDPG' else 'RMSE (SPT blows)',title=target);ax.legend(fontsize=7,ncol=2);fig.tight_layout();fig.savefig(figdir/f'{target}_rmse.png',dpi=300);fig.savefig(figdir/f'{target}_rmse.svg');plt.close(fig)
    for target,d in skill[skill.baseline.isin(['idw','kriging','anisotropic_kriging'])].groupby('target'):
        fig,ax=plt.subplots(figsize=(7,4))
        for method,g in d.groupby('baseline'):
            g=g.sort_values('gap_m');ax.plot(g.gap_m,g.skill,marker='o',label=method);ax.fill_between(g.gap_m.to_numpy(float),g.lo95.to_numpy(float),g.hi95.to_numpy(float),alpha=.15)
        ax.axhline(0,ls='--',color='gray');ax.set(xlabel='Minimum context exclusion radius (m)',ylabel='MSE skill of SD-JEPA',title=target);ax.legend(fontsize=8);fig.tight_layout();fig.savefig(figdir/f'{target}_skill.png',dpi=300);fig.savefig(figdir/f'{target}_skill.svg');plt.close(fig)
