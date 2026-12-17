"""Render aggregate figures and a small number of geometry-selected cross sections."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from .world_score import sample
from .data import save_json

TEAL='#007569'; NAVY='#142f46'; BLUE='#2a66af'; ORANGE='#ce571c'; PURPLE='#7851aa'; ICE='#dfebf0'
NAMES={'sdjepa':'SD-JEPA','supervised':'Supervised','jepa_plain':'JEPA without bias','supervised_plain':'Supervised without bias',
       'sdjepa_25':'SD-JEPA · 25%','supervised_25':'Supervised · 25%','idw':'IDW','ordinary':'Ordinary kriging'}
COLORS=dict(F='#d99c62',AS='#efd18f',CS='#94bec5',WS='#ca825c',WR='#9c8580',SR='#748c94',MR='#47667e',HR='#253f58',OT='#b9b6bc')


def style():
    plt.rcParams.update({'font.size':10,'text.color':NAVY,'axes.labelcolor':NAVY,'axes.titlecolor':NAVY,
          'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,
          'xtick.color':'#496277','ytick.color':'#496277','axes.titleweight':'bold','axes.titlelocation':'left',
          'axes.titlepad':13,'ytick.major.size':0,'xtick.major.size':0,'svg.fonttype':'none','pdf.fonttype':42,
          'axes.axisbelow':True,'grid.color':'#dfebf0','grid.linewidth':.7})


def finish(fig,out,name):
    for ext in ('png','pdf','svg'):
        fig.savefig(out/(name+'.'+ext),dpi=200,bbox_inches='tight',pad_inches=.13)
    plt.close(fig)


def maps(prep,out):
    for role,name in [('dev','korea'),('external','norway')]:
        d=pd.read_csv(prep/(role+'.csv'))
        a=np.load(prep/(name+'_map.npz'))
        p=a['train' if role=='dev' else 'all_points']/1000
        fig,ax=plt.subplots(figsize=(6.5,6.2),layout='constrained')
        ax.scatter(*p.T,s=2.5 if role=='dev' else 3,alpha=.32,linewidths=0,c='#879fb4',rasterized=True)
        for side,col,m in [(1,ORANGE,'^'),(2,TEAL,'o')]:
            sel=d[d.sides==side]
            ax.scatter(sel.east/1000,sel.north/1000,s=27,c=col,marker=m,edgecolors='white',linewidths=.4,
                       label=('Both sides' if side==2 else 'One side')+f'  ·  {len(sel)}')
        ax.legend(loc='upper center',bbox_to_anchor=(.5,-.12),frameon=False,ncol=2,handletextpad=.25)
        ax.set_aspect('equal',adjustable='datalim')
        ax.set_xlabel('Easting (km)');ax.set_ylabel('Northing (km)')
        ax.grid(True)
        ax.set_title(('Korea   /   Development' if role=='dev' else 'Southeast Norway   /   Transfer')+f'    ·    {len(d)} gaps',fontsize=12)
        ax.annotate('N',(.946,.84),(.946,.94),xycoords='axes fraction',ha='center',weight='bold',
                    arrowprops={'arrowstyle':'<-','color':NAVY,'lw':1.4})
        ax.text(.02,.025,'EPSG:5179' if role=='dev' else 'EPSG:25832',transform=ax.transAxes,fontsize=8,
                bbox=dict(facecolor='white',edgecolor='none',alpha=.8))
        finish(fig,out,name)


def cases(prep,frozen,snapshot,out,c):
    cal=pd.read_csv(frozen/'calibration.csv')
    source=pd.read_csv(snapshot/'norway.csv')
    strata=pd.read_csv(prep/'logs.csv')
    result=[]
    for role in ['external','dev']:
        df=pd.read_csv(prep/(role+'.csv'))
        x=dict(np.load(prep/(role+'.npz')))
        y=np.load(prep/(role+'_labels.npz'))['y']
        forecast=np.load(frozen/(role+'_forecasts.npz'))
        selected=[]
        # Do not select examples by value, residual, or method ranking.
        for side in (2,1):
            pool=[]
            for i,r in df[df.sides==side].iterrows():
                q=x['q'][i];u=x['u'][i]
                ids=np.r_[q[q>=0],u[u>=0]]
                if not np.isfinite(y[i,q>=0]).all():continue
                z_ok=False
                if role=='external':
                    a=source.iloc[ids]
                    z_ok=a.datum.astype(str).isin(['5941','5776']).all() and a.datum.nunique()==1 and np.isfinite(a.z).all()
                rank=(int(z_ok),int(r.targets),int(r.support),float(np.ptp(x['t'][i,np.r_[q,u]>=0])))
                pool.append((rank,i))
            selected+=sorted(pool,reverse=True)[:3]
        for n,(rank,i) in enumerate(selected):
            q=x['q'][i];u=x['u'][i]
            row=df.iloc[i]
            label=('NO' if role=='external' else 'KR')+f'-{n+1:02d}'
            indices=np.r_[q,u]
            xy=np.vstack([x['qpos'][i],x['upos'][i]])
            depth=np.r_[y[i],x['depth'][i]]
            rec=dict(label=label,role=role,sides=int(row.sides),gap=int(row.gap),span=None if pd.isna(row.span) else round(row.span,1),
                chain=None if pd.isna(row.chain) else round(row.chain,1),holes=[],predictions={},owner='Choi et al. · KoreaGeoTechDB v1.0',datum=None)
            if role=='external':
                rec['owner']='NGU / NADAG · '+' · '.join(sorted(set(source.iloc[indices[indices>=0]].owner.astype(str))))
                if rank[0]:rec['datum']=str(source.iloc[q[0]].datum)
            for j,idx in enumerate(indices):
                if idx<0:continue
                kind='new' if j==0 else 'test' if j<len(q) else 'support'
                dx,dy=xy[j]-xy[0]
                layers=[]
                if role=='dev':
                    for a in strata[strata.row==idx].sort_values('LTOP').itertuples():
                        if a.LTOP>=0 and a.LBOT>a.LTOP:layers.append([round(a.LTOP,2),round(a.LBOT,2),a.LTYP])
                rec['holes'].append(dict(s=round(float(x['s'][i,j]),2),t=round(float(x['t'][i,j]),2),
                          e=round(dx,2),n=round(dy,2),d=round(depth[j],2),kind=kind,
                          id='R' if not j else ('Q'+str(j) if kind=='test' else 'S'+str(j-len(q)+1)),
                          z=round(float(source.iloc[idx].z),2) if rec['datum'] else 0,layers=layers))
            count=int(row.targets)
            for name in ['sdjepa','supervised','ordinary','idw']:
                rec['predictions'][name]=[]
                for k,state in enumerate(['before','after']):
                    m=forecast[name+'_m'][k,i,:count];V=forecast[name+'_v'][k,i,:count,:count]
                    factor=cal[(cal.method==name)&(cal.state==state)&(cal.nominal==.9)].factor.iat[0]
                    w=np.sqrt(V.diagonal())*factor
                    sim=sample(m[None],V[None],np.random.default_rng(1794).normal(size=(1,24,count)))[0]
                    tab=np.column_stack([m.clip(0), (m.clip(0)-w).clip(0),m.clip(0)+w,sim.T])
                    rec['predictions'][name].append(tab.round(2).tolist())
            result.append(rec)
    assert len(result)>=4
    return result


def section(case,out):
    holes=case['holes']
    u=[a for a in holes if a['kind']=='support']
    q=[a for a in holes if a['kind']=='test']
    r=holes[0]
    h=case['gap']/2
    fig,(ax,bx,cx)=plt.subplots(3,1,figsize=(9,7),gridspec_kw=dict(height_ratios=[.8,1.2,1.2]),sharex=True,layout='constrained')
    s=np.array([a['s'] for a in q])
    truth=np.array([a['d'] for a in q])
    for a in (ax,bx,cx):
        a.axvspan(-h-25,h+25,color='#f1f3f7',lw=0)
        a.axvspan(-h,h,color='#e2f3f0',lw=0)
        a.axvline(0,c=ORANGE,lw=.8,ls=':')
        a.grid(True,axis='y')
    ax.axhline(0,c='#6d8799',lw=.8,ls='--')
    ax.scatter([a['s'] for a in u],[a['t'] for a in u],c=NAVY,s=30)
    ax.scatter(s,[a['t'] for a in q],c=PURPLE,s=38,marker='D')
    ax.scatter(0,r['t'],c=ORANGE,s=70,marker='*')
    ax.set(ylabel='Offset (m)',ylim=(-56,56))
    ax.set_title('A    Plan in local coordinates   /   '+case['label']+'   ·   '+str(int(2*h))+' m gap',fontsize=11)
    levels=case['predictions']['sdjepa']
    ymax=1.13*max(max(a['d'] for a in holes),np.array(levels)[:,:,2].max())
    for k,(a,title) in enumerate([(bx,'B    Before revealing the center'),(cx,'C    After one additional observation')]):
        a.scatter([b['s'] for b in u],[b['d'] for b in u],c=NAVY,s=27,zorder=6)
        if k:a.scatter(0,r['d'],c=ORANGE,s=75,marker='*',zorder=7)
        loc,lo,hi,*draws=np.array(levels[k]).T
        a.plot(s,np.array(draws[:12]).T,c='#91bcb5',lw=.75,alpha=.55)
        a.fill_between(s,lo,hi,color='#35a990',alpha=.18)
        a.vlines(s,lo,hi,lw=1,color=TEAL,alpha=.8)
        a.plot(s,loc,'o-',c=TEAL,markersize=4,lw=1.6,zorder=4)
        a.scatter(s,truth,c=PURPLE,s=32,edgecolors='white',linewidths=.5,zorder=6,marker='D')
        a.set_ylim(ymax,0)
        a.set_ylabel('Depth (m)')
        a.set_title(title,fontsize=11)
    cx.set_xlabel('Distance along the virtual axis from the new hole (m)')
    cx.legend(handles=[Line2D([],[],marker=m,c=co,ls='none',label=k) for m,co,k in [('o',NAVY,'Support'),('*',ORANGE,'New hole'),('D',PURPLE,'Hidden truth'),('o',TEAL,'Prediction')]]+
        [Patch(color='#b6e3da',label='90% range')],ncol=5,loc='upper center',bbox_to_anchor=(.5,-.26),frameon=False,
          handletextpad=.3,columnspacing=1.4,fontsize=9)
    finish(fig,out,'section_'+case['label'])


def three(case,out,logs=False):
    holes=case['holes']
    elev=case['datum'] is not None and not logs
    fig=plt.figure(figsize=(9.8,6.1))
    ax=fig.add_axes([.02,.06,.94,.87],projection='3d',proj_type='ortho')
    ax.set_box_aspect((2.5,1,1.05),zoom=1.04)
    pos=[h['s'] for h in holes]
    zmin=1e8;zmax=-1e8
    used=set()
    for h in holes:
        a,b=h['s'],h['t'];d=h['d'];top=h['z'] if elev else 0
        color={'support':NAVY,'new':ORANGE,'test':TEAL}[h['kind']]
        ax.plot([a,a],[b,b],[top,top-d],c=color,lw=2.1,solid_capstyle='round')
        if logs:
            for z0,z1,code in h['layers']:
                ax.plot([a,a],[b,b],[-z0,-z1],lw=6,solid_capstyle='butt',c=COLORS.get(code,NAVY))
                zmin=min(zmin,-z1);used.add(code)
        ax.scatter(a,b,top,s=24,c=color,edgecolor='white',lw=.5)
        ax.scatter(a,b,top-d,c=PURPLE,marker='D',s=22,depthshade=False)
        zmin=min(zmin,top-d);zmax=max(zmax,top)
    if not logs:
        qq=[a for a in holes if a['kind']=='test']
        p=np.array(case['predictions']['sdjepa'][1])
        for h,row in zip(qq,p):
            a,b=h['s'],h['t'];top=h['z'] if elev else 0
            ax.plot([a,a],[b,b],[top-row[1],top-row[2]],color=TEAL,lw=6,alpha=.25)
            zmin=min(zmin,top-row[2])
        z0=np.array([h['z'] if elev else 0 for h in qq])
        for j in range(3,15):ax.plot([h['s'] for h in qq],[h['t'] for h in qq],z0-p[:,j],color=TEAL,alpha=.26,lw=.8)
        ax.plot([h['s'] for h in qq],[h['t'] for h in qq],z0-p[:,0],color=TEAL,lw=1.7)
    ax.set_zlim(zmin-1,zmax+1)
    ax.set_ylim(-55,55)
    ax.view_init(24,-62)
    ax.set_xlabel('Along axis (m)',labelpad=8)
    ax.set_ylabel('Offset (m)',labelpad=8)
    ax.set_zlabel('Elevation (m)' if elev else 'Relative height (m)',labelpad=5)
    ax.tick_params(labelsize=8)
    for a in [ax.xaxis,ax.yaxis,ax.zaxis]:
        a.set_pane_color((.94,.97,.98,.7))
        a.line.set_color('#acc5ce')
        a._axinfo['grid']['color']='#d0dfe6'
    title='Korea   /   Recorded layer intervals' if logs else 'Norway   /   Bedrock after the reveal'
    fig.text(.07,.955,title+'    ·    '+case['label'],weight='bold',size=14)
    fig.text(.07,.91,('Reported collar heights, EPSG:'+case['datum'] if elev else 'Each collar at zero')+'    ·    Axes scaled separately    ·    Diamonds show reported rock encounters',size=9)
    if logs:legend=[Patch(color=COLORS.get(k,NAVY),label=k) for k in COLORS if k in used]
    else:legend=[Line2D([],[],color=co,label=name,lw=2.5) for co,name in [(NAVY,'Visible'),(ORANGE,'Revealed'),(TEAL,'Joint estimate')]]+[Patch(color='#badfd8',label='90% ranges')]
    fig.legend(handles=legend,loc='lower center',ncol=len(legend),frameon=False,fontsize=9)
    finish(fig,out,'logs3d' if logs else 'rock3d')


def performance(score,out):
    perf=pd.read_csv(score/'performance.csv')
    data=perf[(perf.country=='external')&(perf.group=='all')&(perf.nominal==.9)]
    methods=['sdjepa','supervised','ordinary','idw','jepa_plain','supervised_plain','sdjepa_25','supervised_25']
    fig,axes=plt.subplots(1,3,figsize=(11,4.7),sharey=True)
    fig.subplots_adjust(left=.23,wspace=.20,right=.98,bottom=.19,top=.86)
    for ax,col,title,unit in zip(axes,['rmse','wis','project_coverage'],['Depth error','Interval score','Project coverage'],['RMSE (m)','Weighted score (m)','Covered (%)']):
        f=100 if col=='project_coverage' else 1
        a,b=[data[data.state==k].set_index('method').loc[methods,col].to_numpy()*f for k in ['before','after']]
        y=np.arange(len(a))
        ax.axhspan(-.44,.44,color='#e4f4ee')
        ax.hlines(y,a,b,color='#9eb7c1',lw=2)
        ax.scatter(a,y,s=38,edgecolors=ORANGE,facecolors='white',lw=1.5,label='Before',zorder=3)
        ax.scatter(b,y,s=38,c=TEAL,label='After',zorder=4)
        ax.set_title(title,fontsize=11)
        ax.set(yticks=y,yticklabels=[NAMES[m] for m in methods],ylim=(len(a)-.4,-.6),xlabel=unit)
        ax.grid(True,axis='x')
        if f>1:ax.axvline(90,color=NAVY,ls='--',lw=.9)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=2,frameon=False)
    finish(fig,out,'comparison')
    fig,(a,b)=plt.subplots(1,2,figsize=(9,4))
    fig.subplots_adjust(top=.87,left=.09,right=.98,bottom=.27,wspace=.32)
    distances=pd.read_csv(score/'distance.csv')
    a.plot([45,95],[45,95],ls='--',c='#8294a3',lw=1.2)
    for key,color in [('sdjepa',TEAL),('supervised',PURPLE),('idw',ORANGE),('ordinary',BLUE)]:
        d=perf[(perf.country=='external')&(perf.group=='all')&(perf.state=='after')&(perf.method==key)]
        a.plot(d.nominal*100,d.project_coverage*100,'o-',c=color,lw=1.5,label=NAMES[key],ms=5)
        p=distances[(distances.country=='external')&(distances.method==key)&(distances.kind=='reveal')]
        r=p[p.state=='before'].reset_index(drop=True)
        t=p[p.state=='after'].reset_index(drop=True)
        b.plot(np.arange(len(r)),100*(1-t.rmse**2/r.rmse**2),'o-',c=color,lw=1.5,ms=5)
    a.set_title('A    Simultaneous coverage',fontsize=11)
    b.set_title('B    Effect of the extra borehole',fontsize=11)
    a.set(xlabel='Nominal coverage (%)',ylabel='Observed projects (%)',xticks=[50,60,70,80,90])
    b.axhline(0,c='#8294a3',ls='--',lw=1)
    b.set(xlabel='Distance to new hole (m) and sample size',ylabel='MSE reduction (%)',xticks=np.arange(len(r)),
          xticklabels=[f'{x.from_m:.0f}–{x.below_m:.0f}\nn={x.sites:.0f}' for x in r.itertuples()])
    b.tick_params(axis='x',labelsize=8)
    for ax in (a,b):ax.grid(True)
    fig.legend(*a.get_legend_handles_labels(),ncol=4,frameon=False,loc='lower center')
    finish(fig,out,'reliability')


def draw(prep,frozen,score,snapshot,out,c):
    style()
    items=cases(prep,frozen,snapshot,out,c)
    print('Case inventory',[(a['label'],a['datum'],len(a['holes'])) for a in items],flush=True)
    a=items[0]
    b=next(case for case in items if case['role']=='dev')
    maps(prep,out)
    for case in (a,b):section(case,out)
    three(a,out)
    three(b,out,True)
    performance(score,out)
    template=Path('/root/atlas.html').read_text()
    data=json.dumps(items,separators=(',',':'),ensure_ascii=True,allow_nan=False).replace('<','\\u003c')
    (out/'atlas.html').write_text(template.replace('__CASES__',data).replace('__COLORS__',json.dumps(COLORS)))
    save_json(out/'cases.json',[{k:v for k,v in a.items() if k not in ('holes','predictions')} for a in items])
    return dict(sections=len(items),figures=8)
