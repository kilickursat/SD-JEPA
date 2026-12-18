"""Descriptive fence diagrams for the Korean log examples. No model inference."""
import numpy as np
import pyvista as pv
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from world_terrain import LABELS

INK='#133549'
def panels(holes):
    # Pair only consecutive collars in projected order. Compare at equal depth below local ground.
    for a,b in zip(holes,holes[1:]):
        if np.hypot(a['s']-b['s'],a['t']-b['t'])>80:continue
        for u,v,c in a['layers']:
            for lower,upper,d in b['layers']:
                top=max(u,lower)
                end=min(v,upper)
                if c==d and end>top:yield a,b,top,end,c

def records(case,colors,out):
    tag=case['label']
    hs=sorted(case['holes'],key=lambda h:h['s'])
    fig,ax=plt.subplots(figsize=(13.4,7.5))
    fig.subplots_adjust(left=.062,right=.985,bottom=.22,top=.834)
    used=set()
    for i,h in enumerate(hs):
        for u,v,k in h['layers']:
            ax.bar(i,v-u,bottom=u,width=.79,color=colors[k],edgecolor='white',lw=.52,zorder=3)
            used.add(k)
        ax.scatter(i,h['d'],marker='D',s=32,c='#922578',edgecolor='white',lw=.85,zorder=4)
    maximum=max(v for h in hs for u,v,k in h['layers'])
    for i,h in enumerate(hs):
        for u,v,k in h['layers']:
            if v-u>.06*maximum:
                ax.text(i,(u+v)/2,k,color='white' if k in ['HR','MR','SR','WR'] else INK,fontsize=9,
                        weight='bold',ha='center',va='center',zorder=5)
    ax.set_xlim(-.65,len(hs)-.35)
    ax.set_ylim(maximum*1.025,0)
    ax.set_xticks(range(len(hs)),[h['id']+'\n'+str(round(h['s'])) for h in hs])
    ax.tick_params(length=0,pad=8,colors=INK)
    ax.grid(axis='y',color='#dee7ed')
    ax.spines[:].set_visible(False)
    ax.set_xlabel('Borehole ID and position along axis (m)     •     Equal column spacing for comparison',labelpad=9,color=INK)
    ax.set_ylabel('Depth below collar (m)',color=INK)
    fig.text(.062,.926,'South Korea    /    '+tag+'      •      Recorded material logs',weight='bold',size=19,color=INK)
    fig.text(.062,.881,'Diamonds mark reported rock depth. White space below a column is unlogged. Codes identify thicker intervals.',size=11,color='#4a657a')
    legend=[Patch(color=col,label=k+'  '+LABELS[k]) for k,col in colors.items() if k in used]
    fig.legend(handles=legend,ncol=min(5,len(legend)),loc='lower center',frameon=False,bbox_to_anchor=(.5,.022),fontsize=10.5)
    for suffix in ['png','pdf','svg']:fig.savefig(out/(tag+'-logs.'+suffix),dpi=155)
    plt.close(fig)
    pairs=list(panels(hs))
    if not pairs:return
    points=np.array([(h['s'],h['t'],h['z']-v) for a,b,u,w,k in pairs for h,v in [(a,u),(b,u),(b,w),(a,w)]])
    faces=np.c_[np.full(len(pairs),4),np.arange(len(points)).reshape(-1,4)]
    mesh=pv.PolyData(points,faces)
    mesh.cell_data['material']=np.array([p[-1] for p in pairs])
    for j,k in enumerate(['left_id','right_id']):mesh.cell_data[k]=np.array([p[j]['id'] for p in pairs])
    mesh.save(out/(tag+'-agreement.vtp'))
    assert pv.read(out/(tag+'-agreement.vtp')).n_cells==len(pairs)
    if tag!='KR-03':return
    fig=pv.Plotter(off_screen=True,window_size=(2100,1100))
    fig.set_background('#f4f8fa')
    fig.enable_parallel_projection()
    ve=5
    group={k:[] for k in used}
    for a,b,u,v,c in pairs:
        q=np.array([(h['s'],h['t'],ve*(h['z']-d)) for h,d in [(a,u),(b,u),(b,v),(a,v)]])
        group[c].append(pv.PolyData(q,np.array([4,0,1,2,3])))
    caps=[]
    for h in hs:
        x,y,z=h['s'],h['t'],ve*h['z']
        for u,v,c in h['layers']:
            group[c].append(pv.Cylinder(center=(x,y,z-ve*(u+v)/2),direction=(0,0,1),radius=3.2,
                                        height=(v-u)*ve,resolution=20))
        caps.append(pv.Sphere(radius=3.6,center=(x,y,z),theta_resolution=16,phi_resolution=16))
    for k,parts in sorted(group.items()):
        obj=pv.merge(parts,merge_points=False) if len(parts)>1 else parts[0]
        obj.clear_data()
        fig.add_mesh(obj,color=colors[k],ambient=.64,diffuse=.42,specular=0)
    fig.add_mesh(pv.merge(caps),color=INK)
    center=np.array(fig.center)
    w=np.ptp([a['s'] for a in hs])
    fig.camera_position=[center+np.array([.29*w,-w,.44*w]),center,(0,0,1)]
    fig.camera.parallel_scale=.28*w
    fig.reset_camera_clipping_range()
    fig.show(auto_close=False,interactive=False)
    im=fig.screenshot(return_img=True)
    assert im.std()>9
    orig=fig.export_html(None).getvalue()
    fig.close()
    legend={LABELS[k]:v for k,v in colors.items() if k in used}
    heading='South Korea   /   KR-03     •     Stratigraphic fence'
    note='Recorded columns · Vertical scale ×5 · Panels show matching material at equal depth below collar · Maximum separation 80 m'
    overlay=('<div style="position:fixed;inset:0;pointer-events:none;"><div style="border-radius:6px"><b style="font-size:clamp(14px,2vw,19px)">'
            +heading+'</b><br>'+note+'<br></div><div style="border-radius:6px">'
            +''.join(f'<span style="white-space:nowrap;margin-right:14px"><b style="color:{c}">■</b> {k}</span>' for k,c in legend.items())
            +'<br>virtual gap. Choi et al. · KoreaGeoTechDB v1.0 · PyVista</div></div>')
    (out/'fence.html').write_text(orig.replace('</body>',overlay+'</body>'))
    chart=plt.figure(figsize=(12,6.8),facecolor='#f4f8fa')
    chart.text(.035,.928,heading,color=INK,size=17,weight='bold')
    chart.text(.035,.882,note,color='#46637a',size=10.6)
    ax=chart.add_axes([.015,.132,.97,.73])
    ax.imshow(im);ax.set_axis_off()
    chart.legend(handles=[Patch(color=color,label=k) for k,color in legend.items()],ncol=len(legend),
                 loc='lower center',bbox_to_anchor=(.5,.075),frameon=False,fontsize=9.3,columnspacing=.92,handlelength=1.1)
    chart.text(.5,.046,'Panels illustrate agreement between logs. Unobserved continuity remains uncertain.',ha='center',color=INK,size=10)
    for suffix in ['png','pdf']:chart.savefig(out/('fence.'+suffix),dpi=180)
    plt.close(chart)
