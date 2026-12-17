"""Attach published topography and log metadata to the already chosen display sections only."""
import csv
import hashlib
import json
import re
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.tri as tri
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import pyvista as pv

LABELS=dict(F='Fill',AS='Alluvial soil',CS='Colluvial soil',WS='Weathered soil',WR='Weathered rock',
            SR='Soft rock',MR='Medium rock',HR='Hard rock',OT='Other')
GEOL=['Unknown','Precambrian','Paleozoic','Mesozoic','Paleogene','Neogene','Rock of unknown age',
      'Terrace','Alluvial','Beach','Fill','Dune','Volcanic','Water','Unknown']

def checked(path,sha):
    with path.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==sha
    return path

def read(path,ids):
    with path.open(encoding='utf-8-sig') as f:
        rows=csv.reader(f)
        header=next(rows)
        index=header.index('STID')
        for row in rows:
            if row[index] in ids:yield dict(zip(header,row))

def num(r,k):
    try:v=float(r[k])
    except ValueError:return None
    return v if np.isfinite(v) and v!=-999 else None

def attach(cases,root,render,out):
    base=root.parents[1]
    cfg=json.loads((root/'audit/config.json').read_text())
    chain=render['summary']['chain']
    stage=next(s for s in chain if s.startswith('prepare-'))
    pm=json.loads(checked(root/stage/'manifest.json',chain[stage]).read_text())
    x=np.load(checked(root/stage/'dev.npz',pm['files']['dev.npz']))
    prev=base/'runs'/cfg['previous']
    m=json.loads(checked(prev/cfg['score_stage']/'manifest.json',cfg['score_digest']).read_text())
    y=json.loads(checked(prev/'prepare/manifest.json',m['summary']['stages']['prepare']).read_text())
    sites=checked(prev/'prepare/sites.csv',y['files']['sites.csv'])
    with sites.open() as f:keys=[r['site_id'] for r in csv.DictReader(f)]
    ids={}
    for case in cases:
        if case['role']!='dev':continue
        h=case['holes']
        slots=[0 if a['id']=='R' else int(a['id'][1:])+(7 if a['kind']=='support' else 0) for a in h]
        row=np.flatnonzero((np.abs(x['s'][:,slots]-[a['s'] for a in h])<.0051).all(1)&
                           (np.abs(x['t'][:,slots]-[a['t'] for a in h])<.0051).all(1))
        assert len(row)==1
        i=int(row[0])
        indices=np.r_[x['q'][i],x['u'][i]][slots]
        for idx,a in zip(indices,h):
            assert idx>=0 and keys[idx] not in ids
            ids[keys[idx]]=a
    raw=base/'sources/19777659/raw'
    schema=json.loads(Path('/root/schema.json').read_text())
    def rows(name):
        name='koreageotechdb_'+name+'_v1.0.csv'
        return read(checked(raw/name,schema['sha256'][name]),ids)
    for r in rows('site'):
        a=ids[r['STID']]
        assert abs(a['d']-num(r,'BRDPG'))<.0051
        code=num(r,'GEOL')
        a.update(ground=num(r,'ELES'),dem=num(r,'ELEV'),slope=num(r,'SLPE'),geology=GEOL[int(code)] if code and 1<=code<=14 else 'Unknown')
    uscs={}
    descriptions={}
    for r in rows('layer'):
        if r['LRE']!='O':continue
        code=r['USCS'].strip()
        if not re.fullmatch(r'[a-zA-Z0-9. /(),+-]{1,25}',code) or code in ('-999','-','NA','N/A','NULL'):code=''
        desc=' '.join(r['LDEC'].split())
        if desc in ('-999','-','NA','N/A','NULL') or '@' in desc or re.search(r'\d{3}[- ]?\d{3,4}[- ]?\d{4}',desc):desc=''
        descriptions[r['STID'],round(float(r['LTOP']),2),round(float(r['LBOT']),2),r['LTYP']]=desc[:400]
        uscs[r['STID'],round(float(r['LTOP']),2),round(float(r['LBOT']),2),r['LTYP']]=code
    for key,a in ids.items():
        a['descriptions']=[descriptions[key,u,v,c] for u,v,c in a['layers']]
        a['uscs']=[uscs[key,u,v,c] for u,v,c in a['layers']]
    meta=dict(sites=y['files']['sites.csv'],geometry=pm['files']['dev.npz'],korean_holes=len(ids),
              layer_intervals=sum(len(a['layers']) for a in ids.values()),
              descriptions=sum(bool(v) for a in ids.values() for v in a['descriptions']),
              classified=sum(bool(v) for a in ids.values() for v in a['uscs']),
              source={k:v for k,v in schema['sha256'].items() if 'site' in k or 'layer' in k},
              **{key:sum(a[key] is not None for a in ids.values()) for key in ['ground','dem','slope']})
    print('Korea display inventory',meta,flush=True)
    for case in cases:
        hs=case['holes']
        if case['role']=='dev':
            field=next((k for k in ['ground','dem'] if all(a[k] is not None for a in hs)),None)
            case['datum']=field
            if field:
                for a in hs:a['z']=a[field]
        case['triangles']=[]
        if not case['datum']:continue
        xyz=np.array([[a['s'],a['t'],a['z']] for a in hs])
        if np.linalg.matrix_rank(xyz[:,:2]-xyz[0,:2])<2:continue
        t=tri.Triangulation(*xyz[:,:2].T).triangles
        v=xyz[t,:2]
        lengths=np.linalg.norm(v-np.roll(v,1,axis=1),axis=2)
        accepted=t[lengths.max(1)<=120]
        if not len(accepted):continue
        case['triangles']=accepted.tolist()
        mesh=pv.PolyData(xyz,np.c_[np.full(len(accepted),3),accepted])
        mesh['ground_height_m']=xyz[:,2]
        mesh.save(out/(case['label']+'-terrain.vtp'))
        assert pv.read(out/(case['label']+'-terrain.vtp')).n_cells==len(accepted)
    (out/'terrain-audit.json').write_text(json.dumps(meta,indent=2))

def sheet(case,colors,out):
    """Projected log strips at the measured horizontal positions with real offsets in plan."""
    points=sorted(case['holes'],key=lambda a:a['s'])
    code=case['label']
    x=np.array([a['s'] for a in points])
    off=np.array([a['t'] for a in points])
    z=np.array([a['z'] for a in points])
    dem=np.array([float(a['dem']) if a['dem'] is not None else np.nan for a in points])
    fig,(ax,bx,cx)=plt.subplots(3,1,sharex=True,figsize=(13,8.8),gridspec_kw={'height_ratios':[1,1.2,3.5]})
    fig.subplots_adjust(left=.078,right=.983,top=.867,bottom=.16,hspace=.36)
    navy='#18354a'
    green='#007669'
    fig.text(.077,.948,'KoreaGeoTechDB    /    '+code+'      •      Ground levels and stratigraphy',size=18,color=navy,weight='bold')
    note={'ground':'Log elevations (ELES), vertical datum unverified','dem':'90 m DEM elevations (ELEV) used for all collars',None:'Local zero at every collar'}[case['datum']]
    fig.text(.078,.914,note+'    •    Layer intervals as recorded    •    Projected onto the virtual axis',color='#496577',size=11)
    for a in [ax,bx,cx]:
        a.set_axisbelow(True)
        a.spines[:].set_visible(False)
        a.tick_params(length=0,pad=6,colors=navy)
        a.grid(color='#dde7ee',lw=.75)
        a.axvspan(-125,125,color='#f1f4f6',zorder=-3)
        a.axvspan(-100,100,color='#e6f5f0',zorder=-2)
        a.axvline(0,ls=':',color='#ce571c')
    dots=[{'new':'#dc601e','test':green,'support':navy}[a['kind']] for a in points]
    ax.scatter(x,off,c=dots,s=40,edgecolors='white',lw=.6)
    ax.set_ylim(-62,62)
    ax.set_ylabel('Offset (m)')
    ax.set_title('A    Boreholes in plan     /     Orange marks the added hole, green the hidden holes',loc='left',fontsize=11,color=navy,weight='bold')
    bx.set_title('B    Topographic samples     /     Log in navy, 90 m DEM in amber',loc='left',fontsize=11,color=navy,weight='bold')
    bx.scatter(x,dem,c='#dd8d21',s=35,marker='s')
    bx.scatter(x,[a['ground'] if a['ground'] is not None else np.nan for a in points],c=navy,s=28)
    bx.set_ylabel('Elevation (m)')
    used=set()
    cx.set_title('C    Layer logs     /     Each column represents one recorded borehole',loc='left',fontsize=11,color=navy,weight='bold')
    for s,h,a in zip(x,z,points):
        for u,v,k in a['layers']:
            used.add(k)
            cx.plot([s,s],[h-u,h-v],lw=7,color=colors[k],solid_capstyle='butt')
    cx.scatter(x,z,c=dots,s=17,edgecolors='white',lw=.5,zorder=5)
    cx.scatter(x,z-[a['d'] for a in points],marker='D',s=18,c='#892e9a',edgecolors='white',lw=.4,zorder=6)
    cx.set_xlabel('Along-axis distance from the added borehole (m)',labelpad=10)
    cx.set_ylabel('Elevation (m)' if case['datum'] else 'Relative height (m)')
    legend=[Patch(color=colors[k],label=LABELS[k]) for k in colors if k in used]
    legend.append(Line2D([],[],marker='D',color='#892e9a',ls='',label='Reported rock'))
    fig.legend(handles=legend,ncol=min(5,len(legend)),loc='lower center',frameon=False,bbox_to_anchor=(.5,.022),fontsize=10)
    for suffix in ['png','pdf','svg']:fig.savefig(out/(code+'-strata.'+suffix),dpi=180)
    plt.close(fig)
