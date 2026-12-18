"""Presentation of archived, rounded atlas points. No scoring or refitting."""
import html
import json
import numpy as np
import pyvista as pv
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

NAVY='#16354b'
GREEN='#008372'
VIOLET='#9047a8'
ORANGE='#ee601d'
BAND='#6ccdc1'
BG='#f4f8fa'

def extract(text):
    payload=text.split('const cases=',1)[1].split(', $=s=>',1)[0]
    cases,palette=payload.split(',colors=',1)
    return json.loads(cases),json.loads(palette),cases,palette

def cylinder(x,y,top,base,r):
    assert top>base
    return pv.Cylinder(center=(x,y,(top+base)/2),direction=(0,0,1),height=top-base,radius=r,resolution=24)

def render(case,palette,out,interactive):
    kr=case['role']=='dev'
    tag=case['label']
    holes=case['holes']
    obs=[a for a in holes if a['kind']=='test']
    pred=case['predictions']['sdjepa'][1]
    assert len(obs)==len(pred) and (kr or case['datum'] in ('5941','5776'))
    # Visual geometry is exaggerated. All analytic scalars and the separate point cloud use metres.
    top0=min(h['z'] for h in holes)
    raw=[]
    values=[]
    for a in holes:
        z=a['z']-top0
        values.extend([z,z-a['d']])
        if kr:values.extend(z-l[1] for l in a['layers'])
    for a,p in zip(obs,pred):values.append(a['z']-top0-p[2])
    lo,hi=np.min([h['s'] for h in holes]),np.max([h['s'] for h in holes])
    left,right=50*np.floor((lo-8)/50),50*np.ceil((hi+8)/50)
    extent=right-left
    ve=max(1,round(.29*extent/max(1,np.ptp(values))))
    floor=min(values)*ve-extent*.036
    radius=extent*.0066
    groups={}
    def mesh(color,m):
        groups.setdefault(color,[]).append(m)
    def rod(a,b,r,color):
        if np.linalg.norm(np.subtract(a,b))>1e-5:mesh(color,pv.Line(a,b).tube(radius=r,n_sides=10))
    def sphere(point,r,color):
        mesh(color,pv.Sphere(center=point,radius=r,theta_resolution=20,phi_resolution=16))
    def ring(x,y,z,r,col):
        mesh(col,pv.Polygon(center=(x,y,z),radius=r,n_sides=32,fill=False).tube(radius=.23*radius,n_sides=8))
    # Metric plan grid, gap and buffers projected to a common display base.
    for l,r,col in [(left,-125,'#dee8ef'),(-125,-100,'#c5d5df'),(-100,100,'#bce5de'),
                    (100,125,'#c5d5df'),(125,right,'#dee8ef')]:
        l,r=max(left,l),min(right,r)
        if r>l:mesh(col,pv.Plane(center=((l+r)/2,0,floor),i_size=r-l,j_size=120,i_resolution=1,j_resolution=1))
    for x in np.arange(left,right+.1,50):
        rod((x,-60,floor+.2),(x,60,floor+.2),.24,'#9ab3bf')
    for y in [-60,-30,0,30,60]:
        rod((left,y,floor+.2),(right,y,floor+.2),.24,'#9ab3bf')
    for x in [-100,100]:
        if left<=x<=right:rod((x,-60,floor+.6),(x,60,floor+.6),.65,GREEN)
    for a in holes:
        x,y,z=a['s'],a['t'],(a['z']-top0)*ve
        end=z-ve*a['d']
        color={'new':ORANGE,'support':NAVY,'test':GREEN}[a['kind']]
        bottom=end
        if kr:
            for j,(u,v,code) in enumerate(a['layers']):
                if v<=u:continue
                mesh(palette[code],cylinder(x,y,z-u*ve,z-v*ve,radius))
                bottom=min(bottom,z-v*ve)
                raw.append([x,y,a['z']-u,a['z']-v,code,a['id'],a['uscs'][j]])
        if not kr or not a['layers']:
            if z>end:mesh(color,cylinder(x,y,z,end,radius*.53))
        rod((x,y,bottom),(x,y,floor),.37,'#a0b4c1')
        sphere((x,y,z),radius*1.12,color)
        if kr:ring(x,y,end,1.18*radius,VIOLET)
        else:sphere((x,y,end),radius*.91,VIOLET)
        if a['kind']=='new':ring(x,y,z,1.8*radius,ORANGE)
    # Edges of a short-range TIN give ground context without covering the recorded logs.
    edges=set()
    for a,b,c in case.get('triangles',[]):
        for i,j in [(a,b),(b,c),(c,a)]:edges.add(tuple(sorted((i,j))))
    def ground(i):
        a=holes[i]
        return (a['s'],a['t'],(a['z']-top0)*ve)
    for i,j in sorted(edges):rod(ground(i),ground(j),.48,'#859b45')
    path=[]
    for a,p in zip(obs,pred):
        x,y,z=a['s'],a['t'],(a['z']-top0)*ve
        mid=z-ve*p[0]
        # Caps and narrow rods avoid transparent surface sorting problems in WebGL.
        for b in [1,2]:ring(x,y,z-ve*p[b],1.45*radius,BAND)
        for dx in (-1.45,1.45):
            xx=x+dx*radius
            rod((xx,y,z-ve*p[1]),(xx,y,z-ve*p[2]),radius*.14,BAND)
        ring(x,y,mid,1.54*radius,GREEN)
        path.append((x,y,mid))
    for a,b in zip(path,path[1:]):rod(a,b,radius*.30,GREEN)
    win=pv.Plotter(off_screen=True,window_size=(2080,1030),lighting='light kit')
    win.set_background(BG)
    win.enable_parallel_projection()
    win.ren_win.SetMultiSamples(4)
    # One actor per color keeps the standalone viewer compact.
    for col,parts in groups.items():
        obj=pv.merge(parts,merge_points=False) if len(parts)>1 else parts[0]
        obj.clear_data()
        win.add_mesh(obj,color=col,ambient=.48,diffuse=.56,specular=.035,show_scalar_bar=False)
    center=np.array([(right+left)/2,0,(max(values)*ve+floor)/2])
    win.camera_position=[center+np.array([.36*extent,-extent,.54*extent]),center,(0,0,1)]
    win.camera.parallel_scale=extent*.279
    win.reset_camera_clipping_range()
    win.show(auto_close=False,interactive=False)
    if interactive:
        image=win.screenshot(return_img=True)
        assert image.std()>10
        country='South Korea' if kr else 'Southeast Norway'
        title=f'{country}   /   {tag}     •     '+('Recorded layers and rock depth' if kr else 'Rock depth after one observation')
        datum={'ground':'Log elevations · datum unverified','dem':'90 m DEM elevations',None:'Collars at zero','5941':'NN2000 elevations','5776':'NN54 elevations'}[case['datum']]
        note=f'{datum}     •     Vertical scale ×{ve}     •     Grid 50 m along axis × 30 m across     •     Hole diameters symbolic'
        legend={'Support':NAVY,'New hole':ORANGE,'Observed rock':VIOLET,'SD-JEPA':GREEN,'90% limits':BAND}
        if edges:legend['Ground TIN']='#859b45'
        if kr:legend.update({k:v for k,v in palette.items() if any(l[4]==k for l in raw)})
        fig=plt.figure(figsize=(12,6.6),facecolor=BG)
        fig.text(.038,.935,title,size=16,color=NAVY,weight='bold')
        fig.text(.038,.893,note,size=10,color='#42627a')
        ax=fig.add_axes([.015,.065,.97,.81])
        ax.imshow(image);ax.set_axis_off()
        fig.legend(handles=[Patch(color=v,label=k) for k,v in legend.items()],loc='lower center',
                   bbox_to_anchor=(.5,.02),ncol=len(legend),frameon=False,fontsize=8.7,
                   labelcolor=NAVY,handlelength=1.05,columnspacing=.8,handletextpad=.45)
        fig.savefig(out/(tag+'.png'),dpi=185)
        fig.savefig(out/(tag+'.pdf'))
        plt.close(fig)
        page=win.export_html(None).getvalue()
        assert '</body>' in page
        overlay=('<div style="position:fixed;inset:0;pointer-events:none;z-index:1000;color:#15364a;font:13px/1.5 system-ui">'
            '<div style="position:absolute;left:2%;top:2%;max-width:94%;padding:8px 12px;border-radius:6px;background:#ffffffee">'
            '<b style="font-size:clamp(14px,2vw,19px)">'+title+'</b><br>'+note+'<br>Drag to rotate · Scroll to zoom · Shift + drag to pan</div>'
            '<div style="position:absolute;left:2%;bottom:2%;max-width:96%;background:#ffffffee;padding:9px;border-radius:6px">'
            +''.join(f'<span style="white-space:nowrap;margin-right:14px"><b style="color:{c}">■</b> {k}</span>' for k,c in legend.items())
            +'<br>Green line joins predictions at hidden holes. The shaded footprint marks the virtual gap. '
            +html.escape(case['owner'])+' · PyVista</div></div>')
        (out/(tag+'.html')).write_text(page.replace('</body>',overlay+'</body>'))
    win.close()
    # VTK files preserve metric positions without display exaggeration. The id mapping is per scene.
    locations=pv.PolyData(np.array([[a['s'],a['t'],a['z']-a['d']] for a in holes],float))
    locations['id']=np.array([a['id'] for a in holes])
    locations['kind']=np.array([a['kind'] for a in holes])
    for field,name in [('d','observed_depth_m'),('z','collar_height_m'),('e','east_from_center_m'),('n','north_from_center_m')]:
        locations[name]=np.array([a[field] for a in holes],float)
    for s,state in enumerate(['before','after']):
        for j,key in enumerate(['mean','lower90','upper90']):
            arr=np.full(len(holes),np.nan)
            arr[[i for i,h in enumerate(holes) if h['kind']=='test']]=[a[j] for a in case['predictions']['sdjepa'][s]]
            locations[f'{state}_{key}_depth_m']=arr
    if kr:
        for key in ['ground','dem','slope']:
            locations[key]=np.array([a[key] if a[key] is not None else np.nan for a in holes],float)
        locations['surface_geology']=np.array([a['geology'] for a in holes])
    locations.set_active_scalars('observed_depth_m')
    locations.save(out/(tag+'.vtp'))
    check=pv.read(out/(tag+'.vtp'))
    assert np.allclose(check.points,locations.points) and list(check['id'])==list(locations['id'])
    assert np.isfinite(check['after_mean_depth_m']).sum()==len(pred)
    if raw:
        endpoints=np.array([p for x,y,a,b,_,_,_ in raw for p in [(x,y,a),(x,y,b)]],float)
        segments=np.c_[np.full(len(raw),2),np.arange(len(endpoints)).reshape(-1,2)]
        logs=pv.PolyData(endpoints,lines=segments)
        logs.cell_data['code']=np.array([r[4] for r in raw])
        logs.cell_data['id']=np.array([r[5] for r in raw])
        logs.cell_data['USCS']=np.array([r[6] or 'unavailable' for r in raw])
        logs.save(out/(tag+'-logs.vtp'))
        assert pv.read(out/(tag+'-logs.vtp')).n_lines==len(raw)
    return dict(case=tag,holes=len(holes),logs=len(raw),faces=len(case.get("triangles",[])),display_ve=ve,origin_z=top0,
                datum=case['datum'],source=case['owner'])

def build(atlas,template,out,root,manifest):
    from world_terrain import attach,sheet
    from world_strata import records
    cases,palette,c,p=extract(atlas.read_text())
    attach(cases,root,manifest,out)
    c=json.dumps(cases,separators=(',',':'),ensure_ascii=True,allow_nan=False).replace('<','\\u003c')
    revised=template.read_text().replace('__CASES__',c).replace('__COLORS__',p)
    assert extract(revised)[:2]==(cases,palette)
    (out/'atlas.html').write_text(revised)
    rows=[]
    for case in sorted(cases,key=lambda a:a['label']):
        if case["role"]=="dev":
            sheet(case,palette,out)
            records(case,palette,out)
        rows.append(render(case,palette,out,case['label'].endswith('-01')))
        print('Checked',rows[-1]['case'],flush=True)
    (out/'scenes.json').write_text(json.dumps(rows,indent=2))
    return dict(scenes=len(rows),interactive=3,version=pv.__version__)
