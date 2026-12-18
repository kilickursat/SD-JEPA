"""Score on identical fixed contexts. Only this stage joins held-out answers."""
import numpy as np
import pandas as pd
from .corridor_base import NAMES
from .cv_neural import CORRIDOR_MODES

ALL=CORRIDOR_MODES+NAMES
LABELS=['SD-JEPA','Supervised spatial','JEPA, no distance','Supervised, no distance',
        'Bedrock SD-JEPA','Bedrock supervised spatial','Bedrock JEPA, no distance',
        'Bedrock supervised, no distance','IDW','Ordinary kriging','Anisotropic kriging',
        'Simple kriging','Co-kriging','Selected kriging']


def intervals(sq,cluster,rng,reps):
    # Each row already averages the losses of the five separate model fits.
    names,ix=np.unique(cluster,return_inverse=True)
    n=len(names)
    by=np.stack([np.bincount(ix,weights=y) for y in sq.T],axis=1)
    def gain(s):
        return 1-np.divide(s[...,0,None],s,out=np.full_like(s,np.nan),where=s>0)
    point=gain(by.sum(0))
    balanced=np.sqrt((by/np.bincount(ix)[:,None]).mean(0))
    if n<5:
        return point, np.full_like(point,np.nan),np.full_like(point,np.nan),balanced
    draws=[]
    for i in range(0,reps,64):
        take=rng.integers(n,size=(min(reps-i,64),n))
        draws.append(gain(by[take].sum(1)))
    lo,hi=np.nanpercentile(np.concatenate(draws),[2.5,97.5],axis=0)
    return point,lo,hi,balanced


def quantile(series,q):
    valid=series.dropna()
    return np.nan if valid.empty else float(valid.quantile(q))


def evaluate(q,y,base,net,seeds,reps,out):
    assert len(q)==len(y)==len(base)==len(net)
    assert (net>=0).all() and (base>=0).all() and np.isfinite(y).all()
    assert np.isfinite(net).all() and np.isfinite(base).all()
    assert net.shape==(len(q),len(seeds),len(CORRIDOR_MODES)) and base.shape==(len(q),len(NAMES))
    en=net-y[:,None,None]
    eb=base-y[:,None]
    def combine(op):
        return np.column_stack([op(en).mean(axis=1),op(eb)])
    sq=combine(np.square)
    ab=combine(np.abs)
    signed=combine(lambda x:x)
    rng=np.random.default_rng(271828)
    estimates=[]; byseed=[]; support=[]; distance=[]
    for sides in (2,1,0):
        for length in (0,100,200):
            keep=(q.sides==sides if sides else q.sides>0)
            if length:
                keep &= q.gap_m==length
            at=keep.to_numpy()
            if not at.any():
                continue
            m=q[at]
            item=dict(support={0:'any',1:'one',2:'both'}[sides],gap_m=length or 'pooled',
                      sites=len(m),projects=m.project.nunique(),cells=m.cluster.nunique())
            skill,lo,hi,balanced=intervals(sq[at],m.project,rng,reps)
            _,slo,shi,_=intervals(sq[at],m.cluster,rng,reps)
            support.append(dict(**item,**{col+suffix:quantile(m[col],p)
                for col in ('nearest_m','nearest_along_m','along_span_m','euclidean_span_m','bedrock_n','support_n')
                for p,suffix in [(.25,'_q1'),(.5,'_median'),(.75,'_q3')]}))
            rmse=np.sqrt(sq[at].mean(0))
            for j,name in enumerate(ALL):
                estimates.append(dict(**item,method=name,rmse_m=rmse[j],mae_m=ab[at,j].mean(),
                            bias_m=signed[at,j].mean(),skill=skill[j],lo95=lo[j],hi95=hi[j],
                            spatial_lo95=slo[j],spatial_hi95=shi[j],equal_project_rmse_m=balanced[j]))
            per_seed=np.sqrt((en[at]**2).mean(0))
            for j,s in enumerate(seeds):
                byseed.append(dict(**item,seed=s,**dict(zip(CORRIDOR_MODES,per_seed[j]))))
            if not length:
                for low,high in [(0,100),(100,150),(150,200),(200,300),(300,500)]:
                    subset=at & (q.nearest_m.to_numpy()>=low)&(q.nearest_m.to_numpy()<high)
                    if subset.any():
                        distance.append(dict(support=item['support'],from_m=low,below_m=high,
                            sites=int(subset.sum()),projects=q[subset].project.nunique(),
                            **dict(zip(ALL,np.sqrt(sq[subset].mean(0))))))
    for name,rows in [('performance',estimates),('seeds',byseed),('geometry',support),('distance',distance)]:
        pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False)
    return len(q)


def score(folder,base,fit,out,c):
    q=pd.read_csv(folder/'queries.csv',dtype={'project':str})
    q=q[(q.role==2)&q.paired].reset_index(drop=True)
    seeds=c['training_seeds']
    h=pd.read_csv(fit/'history.csv')
    assert len(h)==len(seeds)*len(CORRIDOR_MODES)*(c['epochs_pretrain']+c['epochs_supervised'])
    assert np.isfinite(h.select_dtypes('number')).all().all()
    best=[]
    for s in seeds:
        for mode in CORRIDOR_MODES:
            f=h[(h.seed==s)&(h['mode']==mode)]
            assert len(f)==c['epochs_pretrain']+c['epochs_supervised']
            b=f[f.phase=='supervised'].sort_values(['validation_mse','epoch']).iloc[0]
            best.append(dict(seed=s,method=mode,epoch=int(b.epoch),validation_mse=float(b.validation_mse),
                        min_latent_std=f.latent_std.min(),chosen_latent_std=b.latent_std))
    pd.DataFrame(best).to_csv(out/'checkpoints.csv',index=False)
    with np.load(folder/'truth.npz') as t,np.load(base/'pred.npz') as b,np.load(fit/'pred.npz') as n:
        for z in [b,n,t]:
            assert np.array_equal(z['i'],q.i) and np.array_equal(z['g'],q.g)
        assert list(n['modes'])==CORRIDOR_MODES and list(n['seeds'])==seeds
        assert list(b['names'])==NAMES
        assert q.i.is_unique and (q.sides>0).all()
        neural=n['pred'].astype(float).reshape(len(seeds),len(CORRIDOR_MODES),len(q)).transpose(2,0,1)
        return evaluate(q,t['bedrock'].astype(float),b['pred'],neural,seeds,c['bootstrap_reps'],out)


def plots(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'svg.fonttype':'none','font.size':10,'axes.spines.top':False,
         'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,
         'text.color':'#183243','axes.labelcolor':'#183243','axes.titleweight':'bold',
         'axes.titlelocation':'left','xtick.color':'#28475a','ytick.color':'#28475a'})
    df=pd.read_csv(out/'performance.csv',dtype={'gap_m':str})
    def table(side,gap):
        return df[(df.support==side)&(df.gap_m==gap)].set_index('method')
    a=table('both','pooled')
    fig,ax=plt.subplots(figsize=(9.3,4.2))
    keys=['idw','selected_kriging','cokriging','supervised_spatial','jepa_no_distance',
          'bedrock_sdjepa','bedrock_supervised_spatial']
    ax.axvline(0,color='#0c2837',lw=1.2,ls='--')
    for j,k in enumerate(keys):
        row=a.loc[k]
        col='#076e69' if row.skill>=0 else '#ae4d24'
        ax.plot([100*row.lo95,100*row.hi95],[j,j],lw=2.2,color=col)
        ax.plot(100*row.skill,j,'o',ms=7,color=col)
        ax.text(1.015,j,f'{100*row.skill:+.1f}%',transform=ax.get_yaxis_transform(),va='center',color=col)
    ax.set(yticks=range(len(keys)),yticklabels=[LABELS[ALL.index(k)] for k in keys],ylim=(len(keys)-.45,-.65),
           xlabel='Reduction in mean squared error with full SD-JEPA (%)')
    ax.tick_params(axis='y',length=0,pad=10)
    ax.grid(axis='x',color='#dae4ea')
    ax.set_axisbelow(True)
    ax.set_title('Two-sided bedrock prediction across both gap lengths',pad=14,loc='center')
    fig.tight_layout(rect=(0,.075,.98,1))
    z=a.iloc[0]
    fig.text(.02,.025,f"{int(z.sites)} sites in {int(z.projects)} projects   /   95% paired project intervals   /   Positive values favor full SD-JEPA.",fontsize=9)
    for ext in ['svg','png']:
        fig.savefig(out/('skill.'+ext),dpi=180,bbox_inches='tight')
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(9.3,4.2))
    order=[('both','100'),('both','200'),('one','100'),('one','200')]
    keys=['idw','selected_kriging','cokriging','supervised_spatial','sdjepa']
    for j,(k,col) in enumerate(zip(keys,['#8596a0','#536788','#da8f36','#1a3445','#00796e'])):
        heights=[table(side,g).loc[k,'rmse_m'] for side,g in order]
        bars=ax.bar(np.arange(len(order))+(j-2)*.167,heights,width=.158,color=col,label=LABELS[ALL.index(k)])
        ax.bar_label(bars,fmt='%.2f',padding=3,fontsize=7)
    ax.set(xticks=range(4),xticklabels=[f"{'Two sides' if side=='both' else 'One side'}  /  {g} m\nn = {int(table(side,g).sites.iloc[0])}" for side,g in order],ylabel='Bedrock depth RMSE (m)')
    ax.set_ylim(0,ax.get_ylim()[1]*1.12)
    ax.set_title('Bedrock error by gap length and measured support',pad=10)
    ax.grid(axis='y',color='#dae4ea')
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.17),ncol=5,frameon=False,fontsize=9)
    fig.tight_layout()
    for ext in ['svg','png']:
        fig.savefig(out/('gaps.'+ext),dpi=180,bbox_inches='tight')
    plt.close(fig)
