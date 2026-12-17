"""Paired development-set point errors and project-level interval calibration."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from .study_metrics import bedrock,GAP_METHODS
from .residual import NEW,project_split
from .corridor_diagnostics import influence
from .corridor_score import intervals

NAMES=NEW+GAP_METHODS


def project_quantile(y,p,s,project,level):
    if not (np.isfinite(s).all() and np.all(s>0)):
        raise ValueError('Invalid spread')
    values=pd.DataFrame(dict(project=project,error=abs(y-p)/s)).groupby('project').error.max()
    rank=int(np.ceil(level*(len(values)+1)))
    return np.sort(values)[rank-1] if rank<=len(values) else np.nan


def bands(q,s,p,y,level):
    low=np.maximum(0.,p-s*q)
    high=p+s*q
    miss=np.maximum(0.,low-y)+np.maximum(0.,y-high)
    return miss==0,high-low,high-low+2*miss/(1.-level)


def get_frames(p,c,model):
    prep=p['prepare']
    q=pd.read_csv(prep/'queries.csv',dtype={'project':str})
    with np.load(prep/'episodes.npz') as f:
        a=dict(f)
    new=np.load(model/'pred.npz')
    assert list(new['methods'])==NEW and list(new['seeds'])==c['seeds']
    frames=[]
    for role,key in [(1,'valid'),(2,'test')]:
        h=q[(q.role==role)&q.paired].reset_index(drop=True)
        frame=bedrock(p,a,h)
        if role==1:
            np.testing.assert_array_equal(project_split(h,c['split_seed']),new['tune'])
            frame['truth']=a['values'][h.i,0]
        else:
            truth=np.load(prep/'truth.npz')
            assert np.array_equal(truth['i'],h.i) and np.array_equal(truth['g'],h.g)
            frame['truth']=truth['bedrock']
        mu=new[key+'_pred'].reshape(len(c['seeds']),len(NEW),len(h))
        sd=new[key+'_scale'].reshape(mu.shape).astype(float)
        for j,name in enumerate(NEW):
            frame[name]=mu[:,j].mean(0)
            frame[name+'_sd']=np.sqrt((sd[:,j]**2).mean(0)*c['student_df']/(c['student_df']-2)+mu[:,j].var(0))
        for name in GAP_METHODS:
            frame[name+'_sd']=1.
        frames.append(frame)
    return frames[0][~new['tune']].reset_index(drop=True),frames[1],mu


def score(p,c,model,out):
    valid,d,rep=get_frames(p,c,model)
    y=d.truth.to_numpy(float)
    assert not set(valid.project)&set(d.project)
    cal=[]
    levels=c['nominal']
    all_bands=[]
    for level in levels:
        level_bands=[]
        for name in NAMES:
            q=np.zeros(len(d))
            for side,f in valid.groupby('sides'):
                v=project_quantile(f.truth.to_numpy(),f[name].to_numpy(),f[name+'_sd'].to_numpy(),
                                   f.project.to_numpy(),level)
                cal.append(dict(side=side,method=name,nominal=level,sites=len(f),projects=f.project.nunique(),factor=v))
                q[d.sides==side]=v
            level_bands.append(bands(q,d[name+'_sd'].to_numpy(),d[name].to_numpy(),y,level))
        all_bands.append(np.asarray(level_bands).transpose(2,0,1))
    all_bands=np.array(all_bands)
    pd.DataFrame(cal).to_csv(out/'scales.csv',index=False)
    d.to_csv(out/'points_private.csv',index=False)
    err=d[NAMES].to_numpy()-y[:,None]
    rng=np.random.default_rng(39)
    weighted=.5*np.abs(err)
    for i,lev in enumerate(levels):
        weighted+=(1-lev)/2*all_bands[i,:,:,2]
    weighted/=(len(levels)+.5)
    point=[]; coverage=[]; seed_rows=[]
    for group in ['all','both','one','both100','both200','one100','one200']:
        mask=np.ones(len(d),bool)
        if group!='all':
            mask &= d.sides.to_numpy()==(2 if group.startswith('both') else 1)
            if group.endswith('0'):
                mask &= d.gap_m.to_numpy()==int(group[-3:])
        projects=d.project[mask].to_numpy()
        which,ix=np.unique(projects,return_inverse=True)
        info=dict(group=group,sites=int(mask.sum()),projects=len(which))
        scores=err[mask]**2
        coef,lo,hi,bal=intervals(scores,projects,rng,c['bootstrap'])
        wis,wl,wh,_=intervals(weighted[mask],projects,rng,c['bootstrap'])
        full,share,loo,_=influence(projects,scores)
        for j,name in enumerate(NAMES):
            diff=loo[:,0]-loo[:,j]
            point.append(dict(**info,method=name,rmse=full[j],mae=np.abs(err[mask,j]).mean(),
                    bias=err[mask,j].mean(),residual_gain=coef[j],lo95=lo[j],hi95=hi[j],
                    equal_project_rmse=bal[j],max_sse_share=share[j],loo_min=diff.min(),loo_max=diff.max(),
                    weighted_score=weighted[mask,j].mean(),score_gain=wis[j],score_lo95=wl[j],score_hi95=wh[j]))
            for k,level in enumerate(levels):
                hit,width,interval=all_bands[k,mask,j,:].T
                simultaneous=np.bincount(ix,weights=1-hit)==0
                if not np.isfinite(width).all():
                    continue
                coverage.append(dict(**info,method=name,nominal=level,site_coverage=hit.mean(),
                       project_coverage=simultaneous.mean(),width=width.mean(),interval_score=interval.mean()))
        for j,name in enumerate(NEW):
            for k,seed in enumerate(c['seeds']):
                seed_rows.append(dict(**info,method=name,seed=seed,rmse=np.mean((rep[k,j,mask]-y[mask])**2)**.5))
    spacing=[]
    for k,f in d[d.sides==2].groupby(np.floor(d.loc[d.sides==2,'euclidean_span_m']/100).astype(int)):
        ref=((f.idw-f.truth)**2).mean()
        for m in NAMES:
            loss=((f[m]-f.truth)**2).mean()
            spacing.append(dict(from_m=int(k*100),sites=len(f),projects=f.project.nunique(),method=m,
                                rmse=loss**.5,gain=1-loss/ref if ref>0 else np.nan))
    one=d[(d.sides==1)&(d.gap_m==100)]
    key=((one.sdjepa-one.truth)**2).groupby(one.project).sum().idxmax()
    incident=d.project==key
    assert incident.sum()==6 and np.isclose(y[incident].mean(),141.7316666667)
    stress=[]
    for j,m in enumerate(NAMES):
        stress.append(dict(method=m,sites=incident.sum(),mean_predicted=d[m][incident].mean(),
            mean_observed=y[incident].mean(),rmse=np.mean(err[incident,j]**2)**.5,
            rmse_other_projects=np.mean(err[~incident,j]**2)**.5,
            coverage90=all_bands[-1,incident,j,0].mean(),width90=all_bands[-1,incident,j,1].mean()))
    for key,rows in [('comparison',point),('intervals',coverage),('sensitivity',stress),
                     ('spacing',spacing),('seeds',seed_rows)]:
        pd.DataFrame(rows).to_csv(out/(key+'.csv'),index=False)
    return dict(calibration_projects=valid.project.nunique(),test_projects=d.project.nunique(),sites=len(d))


def figures(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'svg.fonttype':'none','font.size':10,'axes.spines.top':False,
         'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,
         'text.color':'#183243','axes.labelcolor':'#183243','axes.titleweight':'bold',
         'axes.titlelocation':'left','xtick.color':'#28475a','ytick.color':'#28475a'})
    a=pd.read_csv(out/'comparison.csv')
    b=pd.read_csv(out/'intervals.csv')
    keys=['residual_sdjepa','residual_supervised','sdjepa','idw','selected_kriging','cokriging']
    labels=['Residual SD-JEPA','Residual supervised','Original SD-JEPA','IDW','Selected kriging','Co-kriging']
    fig,(ax,bx)=plt.subplots(1,2,figsize=(11.4,4.65),sharey=True,gridspec_kw=dict(wspace=.14))
    for group,tag,offset,color in [('both','Two sides',-.16,'#00746c'),('one','One side',.16,'#b55225')]:
        x=a[a.group==group].set_index('method').loc[keys]
        t=b[(b.group==group)&(b.nominal==.9)].set_index('method').loc[keys]
        y=np.arange(len(keys))+offset
        for panel,col,fmt in [(ax,x.rmse,'{:.2f}'),(bx,t.project_coverage*100,'{:.1f}%')]:
            panel.scatter(col,y,color=color,s=44,label=f'{tag} ({int(x.sites.iloc[0])} sites)',zorder=3)
            for xx,yy in zip(col,y):
                panel.annotate(fmt.format(xx),(xx,yy),xytext=(7,-3),textcoords='offset points',color=color,fontsize=9)
    ax.set(yticks=np.arange(len(keys)),yticklabels=labels,ylim=(len(keys)-.4,-.6),xlim=(3.6,16.4),
           xlabel='Bedrock depth RMSE (m)')
    bx.axvline(90,color='#456070',ls='--',lw=1)
    bx.set(xlim=(max(0,b[b.nominal==.9].project_coverage.min()*100-5),110),xlabel='Projects covered (%)')
    ax.set_title('A   Point predictions',pad=13)
    bx.set_title('B   Nominal 90% prediction intervals',pad=13)
    for panel in [ax,bx]:
        panel.tick_params(length=0,pad=6)
        panel.grid(axis='x',color='#d9e1ea')
        panel.set_axisbelow(True)
    fig.subplots_adjust(left=.19,right=.98,bottom=.23,top=.89)
    fig.legend(*ax.get_legend_handles_labels(),loc='lower center',ncol=2,frameon=False)
    for ext in ('svg','png'):
        fig.savefig(out/('uncertainty.'+ext),dpi=180,bbox_inches='tight')
    plt.close(fig)
