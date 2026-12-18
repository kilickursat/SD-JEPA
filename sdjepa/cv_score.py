"""Paired out-of-fold errors. Seed replicates do not multiply the independent sample size."""
from pathlib import Path
import json
from zipfile import ZipFile,ZIP_DEFLATED
import numpy as np
import pandas as pd
from .data import TARGETS,checksum,save_json
from .cv_base import METHODS,load_fold,episodes
from .train import MODES

LABELS=list(METHODS)+['validation_kriging']+MODES

def compare(loss,clusters,rng,reps):
    # Site by method squared losses already averaged over training replicates.
    _,codes=np.unique(clusters,return_inverse=True)
    by_cluster=np.stack([np.bincount(codes,weights=v) for v in loss.T],axis=1)
    n=len(by_cluster)
    def skill(s):
        return 1-np.divide(s[...,4,None],s,out=np.full(s.shape,np.nan),where=s>0)
    point=skill(by_cluster.sum(0))
    if n<5: return point,np.full_like(point,np.nan),np.full_like(point,np.nan),n
    samples=[]
    for i in range(0,reps,100):
        idx=rng.integers(n,size=(min(100,reps-i),n))
        samples.append(skill(by_cluster[idx].sum(1)))
    lo,hi=np.nanquantile(np.concatenate(samples),[.025,.975],axis=0)
    return point,lo,hi,n

def directions(a,i,g,t):
    idx=a['ix'][i,g]
    ok=(idx>=0)&np.isfinite(a['values'][idx,t])
    count=ok.sum(1)
    nearest=np.min(np.where(ok,a['dist'][i,g],np.inf),axis=1)
    p=a['pos'][idx]-a['pos'][i,None,:]
    theta=np.where(ok,np.arctan2(p[:,:,1],p[:,:,0]),np.inf)
    theta.sort(axis=1)
    # Fill trailing slots with the first angle plus a full circle.
    theta=np.where(ok.any(1)[:,None],theta,0)
    theta=np.where(np.isfinite(theta),theta,theta[:,:1]+2*np.pi)
    largest=np.diff(theta,axis=1,append=theta[:,:1]+2*np.pi).max(axis=1)
    support=np.where(count<3,0,np.where(largest<np.pi-1e-10,1,2))
    return support,nearest,count

def read(root,c,doc):
    bas=json.loads((root/'baselines.json').read_text())['results']
    gpu=json.loads((root/'gpu.json').read_text())['results']
    batches=[]; coverage=[]; seen=set(); choices=[]
    for m,bmeta,gmeta in zip(doc['folds'],bas,gpu,strict=True):
        f=m['fold']; path=root/f'fold{f}'
        a=load_fold(path,m)
        ids=set(pd.read_csv(path/'sites.csv',dtype=str).query("split == '2'").site_id)
        if seen&ids or len(ids)!=m['test']:raise ValueError('Repeated test site')
        seen.update(ids)
        i,g=episodes(a,c,2)
        arrays=[]
        for fname,metadata in [('conventional.npz',bmeta),('neural/pred.npz',gmeta)]:
            assert checksum(path/fname,'sha256')==metadata['sha256']
            with np.load(path/fname,allow_pickle=False) as z:
                assert np.array_equal(i,z['i']) and np.array_equal(g,z['g'])
                arrays.append(z['pred'])
                if 'modes' in z:
                    assert list(z['modes'])==MODES and list(z['seeds'])==c['training_seeds']
                else:
                    assert list(z['selected'])==bmeta['selected']
        base,net=arrays
        assert np.isfinite(net).all()
        net=net.reshape(len(c['training_seeds']),len(MODES),len(i),len(TARGETS))
        assert np.array_equal(np.isfinite(base).all(-1),np.isfinite(base).any(-1))
        krig=np.stack([base[:,t,METHODS.index(bmeta['selected'][t])] for t in range(len(TARGETS))],1)
        base=np.concatenate([base,krig[...,None]],-1)
        for t,target in enumerate(TARGETS):
            choices.append(dict(fold=f,target=target,kriging=bmeta['selected'][t]))
            observed=np.isfinite(a['values'][:,t])
            keep=observed[i]&np.isfinite(krig[:,t])
            for j,gap in enumerate(c['gaps_m']):
                coverage.append(dict(fold=f,target=target,gap_m=gap,observed=int((observed&(a['split']==2)).sum()),
                    eligible=int((observed[i]&(g==j)).sum()),paired=int((keep&(g==j)).sum())))
            rows=i[keep]; gaps=g[keep]
            support,dist,count=directions(a,rows,gaps,t)
            truth=a['values'][rows,t].astype(float)
            if not np.isfinite(dist).all():raise ValueError('Unsupported row')
            ebase=base[keep,t]-truth[:,None]
            enet=net[:,:,:,t][:,:,keep].transpose(2,0,1)-truth[:,None,None]
            # Compact fold-local summary for all target/gap combinations.
            batches.append(dict(target=target,fold=f,g=gaps,cluster=a['cluster'][rows],
                          support=support,dist=dist,count=count,ebase=ebase,enet=enet))
    assert len(seen)==doc['partition']['development_sites']
    return batches,pd.DataFrame(coverage),pd.DataFrame(choices)

def summarize(root,c,doc,out):
    batches,coverage,choices=read(root,c,doc)
    coverage.to_csv(out/'coverage.csv',index=False)
    choices.to_csv(out/'selected.csv',index=False)
    rng=np.random.default_rng(271828)
    pooled=[];detail=[];seed_results=[];dist_bins=[]
    for t,target in enumerate(TARGETS):
        pieces=[b for b in batches if b['target']==target]
        for j,gap in enumerate(c['gaps_m']):
            def column(key):
                return np.concatenate([b[key][b['g']==j] for b in pieces])
            folds=np.concatenate([np.full((b['g']==j).sum(),b['fold']) for b in pieces])
            group,cluster,dist,count,base,net=map(column,['support','cluster','dist','count','ebase','enet'])
            def combine(b,z):
                return np.concatenate([b,z.mean(1)],1)
            err=combine(base,net)
            sq=combine(base**2,net**2)
            ab=combine(abs(base),abs(net))
            assert len(sq)==coverage[(coverage.target==target)&(coverage.gap_m==gap)].paired.sum()
            subsets={'all':np.ones(len(sq),bool)}
            if target=='BRDPG':
                subsets.update(interior=group==1,exterior_or_boundary=group==2,sparse=group==0)
            for label,mask in subsets.items():
                if not mask.any():continue
                mse=sq[mask].mean(0);mae=ab[mask].mean(0);bias=err[mask].mean(0)
                point,lo,hi,n=compare(sq[mask],cluster[mask],rng,c['bootstrap_reps'])
                info=dict(target=target,gap_m=gap,subset=label)
                for k,method in enumerate(LABELS):
                    pooled.append(dict(**info,method=method,n=mask.sum(),clusters=n,
                                nearest_median_m=np.median(dist[mask]),median_neighbors=np.median(count[mask]),
                                rmse=np.sqrt(mse[k]),mae=mae[k],bias=bias[k],
                                sdjepa_skill=point[k],lo95=lo[k],hi95=hi[k]))
                for f in range(c['folds']):
                    sub=mask&(folds==f)
                    if not sub.any():continue
                    rmse=np.sqrt(sq[sub].mean(0))
                    detail.append(dict(**info,fold=f,n=sub.sum(),**dict(zip(LABELS,rmse))))
                    for h,seed in enumerate(c['training_seeds']):
                        rms=np.sqrt(np.mean(net[sub,h,:]**2,axis=0))
                        seed_results.append(dict(**info,fold=f,seed=seed,n=sub.sum(),
                             **dict(zip(LABELS[:4],rmse[:4])),**dict(zip(MODES,rms))))
                for h,seed in enumerate(c['training_seeds']):
                    rms=np.sqrt(np.mean(net[mask,h,:]**2,axis=0))
                    seed_results.append(dict(**info,fold='pooled',seed=seed,n=mask.sum(),
                           **dict(zip(LABELS[:4],np.sqrt(mse[:4]))),**dict(zip(MODES,rms))))
            edges=[0,100,200,500,1000,2000,5001]
            for left,right in zip(edges,edges[1:]):
                sub=(dist>=left)&(dist<right)
                if sub.any():
                    dist_bins.append(dict(target=target,gap_m=gap,lower_m=left,upper_exclusive_m=right,
                        n=sub.sum(),**dict(zip(LABELS,np.sqrt(sq[sub].mean(0))))))
        print('Paired',target,flush=True)
    for key,rows in [('pooled',pooled),('by_fold',detail),('by_seed',seed_results),('by_distance',dist_bins)]:
        pd.DataFrame(rows).to_csv(out/f'{key}.csv',index=False)
    table=pd.DataFrame(pooled)
    focus=table[(table.target=='BRDPG')&(table.gap_m==100)&(table.subset=='all')]
    all_scores=table[table.subset=='all'].pivot(index=['target','gap_m','n'],columns='method',values='rmse').reset_index()
    all_scores.to_csv(out/'rmse.csv',index=False)
    wide=pd.DataFrame(detail)
    for ref in ('idw','validation_kriging','supervised_spatial','jepa_no_distance'):
        wide['win_'+ref]=wide.sdjepa<wide[ref]
    wide.groupby(['target','gap_m','subset'])[[k for k in wide if k.startswith('win_')]].sum().reset_index().to_csv(out/'fold_wins.csv',index=False)
    support=coverage.groupby(['target','gap_m'])[['observed','eligible','paired']].sum().reset_index()
    support.to_csv(out/'support.csv',index=False)
    return dict(paired_target_radius_rows=int(coverage.paired.sum()),bedrock=focus.round(6).to_dict('records'))


def figures(root,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'svg.fonttype':'none','font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                         'axes.spines.left':False,'axes.spines.bottom':False,'text.color':'#183243',
                         'axes.labelcolor':'#183243','axes.titleweight':'bold','axes.titlelocation':'left'})
    table=pd.read_csv(out/'pooled.csv')
    folds=pd.read_csv(out/'by_fold.csv')
    focus=table[(table.target=='BRDPG')&(table.gap_m==100)&(table.subset=='all')].set_index('method')
    fd=folds[(folds.target=='BRDPG')&(folds.gap_m==100)&(folds.subset=='all')]
    refs=['idw','validation_kriging','supervised_spatial','jepa_no_distance','supervised_no_distance']
    names=['IDW','Selected kriging','Supervised spatial','JEPA without distance','Supervised without distance']
    fig,(ax,bx)=plt.subplots(1,2,figsize=(12,4.7),gridspec_kw={'width_ratios':[1,1.2]})
    for label,name,color,marker in [('idw','IDW','#d97233','s'),('validation_kriging','Selected kriging','#62809c','^'),
                                  ('sdjepa','SD-JEPA','#007469','o')]:
        ax.plot(fd.fold+1,fd[label],marker=marker,color=color,linewidth=1.6,label=name)
    ax.set(xticks=range(1,6),xlabel='Held-out fold',ylabel='Bedrock depth RMSE (m)')
    ax.set_title('A   Error by geographic fold',pad=15)
    ax.grid(axis='y',color='#dee6ed');ax.legend(frameon=False,ncol=3,fontsize=8,loc='upper center',bbox_to_anchor=(.5,-.19))
    bx.axvline(0,color='#183243',lw=1,ls='--')
    for j,label in enumerate(refs):
        row=focus.loc[label]
        bx.plot([100*row.lo95,100*row.hi95],[j,j],lw=2.2,color='#007469')
        bx.scatter([100*row.sdjepa_skill],[j],color='#007469',s=44)
    bx.set(yticks=range(len(names)),yticklabels=names,xlabel='SD-JEPA reduction in mean squared error (%)',ylim=(4.6,-.6))
    bx.grid(axis='x',color='#dee6ed');bx.set_axisbelow(True);bx.tick_params(axis='y',length=0)
    bx.set_title('B   Paired skill and 95% intervals',pad=15)
    fig.tight_layout(w_pad=3,rect=(0,.06,1,1))
    fig.text(.025,.02,f"100 m radial exclusion   /   {int(focus.iloc[0].n):,} paired sites   /   5 seeds   /   2,000 resamples of 10 km cells. Positive values favor SD-JEPA.",fontsize=9)
    for ext in ('svg','png'):fig.savefig(out/f'bedrock.{ext}',dpi=180,bbox_inches='tight')
    plt.close(fig)
    geom=json.loads((root/'corridor.json').read_text())
    d=pd.DataFrame(geom['windows'])
    fig,ax=plt.subplots(figsize=(9,4.6))
    left=np.zeros(len(d))
    for col,label,color in [('two','Both sides','#007469'),('one','One side','#e3b16a'),('neither','Neither','#dce4ec')]:
        ax.barh(range(len(d)),d[col],left=left,color=color,label=label,height=.66)
        for j,num in enumerate(d[col]):
            ax.text(left[j]+num/2,j,f'{num:,}',ha='center',va='center',color='white' if col=='two' else '#183243',fontsize=9)
        left+=d[col]
    ax.set(yticks=range(len(d)),yticklabels=[f'{v} m' for v in d.length_m],xticks=[],xlim=(0,max(left)))
    ax.invert_yaxis();ax.tick_params(length=0)
    ax.set_title('Virtual gaps with nearby boreholes on either side',pad=16)
    ax.legend(ncol=3,frameon=False,loc='upper left',bbox_to_anchor=(0,-.04))
    fig.tight_layout(rect=(0,.08,1,1))
    fig.text(.03,.025,f"{geom['lines']:,} virtual lines. Centers can overlap. Each end has a 25 m buffer followed by a 250 m search.",fontsize=9)
    for ext in ('svg','png'):fig.savefig(out/f'corridors.{ext}',dpi=180,bbox_inches='tight')
    plt.close(fig)
