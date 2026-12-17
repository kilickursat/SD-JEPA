import hashlib, json, shutil
from pathlib import Path
import requests
import numpy as np
import pandas as pd
from pyproj import Transformer

RECORD = 19777659
TARGETS = ['BRDPG','N3','N5','N10','N15','N20']

def save_json(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp'); tmp.write_text(json.dumps(obj, indent=2, default=str, allow_nan=False)); tmp.replace(path)

def checksum(path, algo='md5'):
    h=hashlib.new(algo)
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def acquire(root):
    raw=Path(root)/'raw'; raw.mkdir(parents=True, exist_ok=True)
    r=requests.get(f'https://zenodo.org/api/records/{RECORD}',timeout=60); r.raise_for_status(); meta=r.json()
    save_json(raw/'zenodo_record.json',meta)
    files=[f for f in meta['files'] if f['key'].lower().endswith('.csv')]
    if not files: raise RuntimeError('No CSV in record; inspect repository metadata.')
    inventory=[]
    for item in files:
        name=item['key']; assert Path(name).name==name
        dest=raw/name; algo,expected=item['checksum'].split(':',1)
        if not dest.exists() or checksum(dest,algo)!=expected:
            tmp=dest.with_suffix('.part')
            with requests.get(item['links']['self'],stream=True,timeout=(30,180)) as resp:
                resp.raise_for_status()
                with open(tmp,'wb') as f:
                    for part in resp.iter_content(1024*1024): f.write(part)
            if checksum(tmp,algo)!=expected: raise ValueError(f'Checksum mismatch {name}')
            tmp.replace(dest)
        inventory.append({'file':name,'bytes':dest.stat().st_size,'checksum':item['checksum'],'sha256':checksum(dest,'sha256')})
    save_json(raw/'manifest.json',inventory)
    return audit(root)

def audit(root):
    raw=Path(root)/'raw'; out={}
    for f in sorted(raw.glob('*.csv')):
        d=pd.read_csv(f,nrows=1000,encoding='utf-8-sig',low_memory=False)
        out[f.name]={'columns':list(d.columns),'sample_dtypes':d.dtypes.astype(str).to_dict(), 'sample_missing':{c:int(d[c].isna().sum()+(pd.to_numeric(d[c],errors='coerce')==-999).sum()) for c in d}, 'qc_values':{c:d[c].astype(str).value_counts().head(20).to_dict() for c in d if c.upper() in ['STRE','LRE','SRE','VRE']}}
    save_json(Path(root)/'audit'/'headers.json',out); return out

def resolve(df, aliases, required=True):
    normalized = [str(c).strip().upper() for c in df.columns]
    if len(set(normalized)) != len(normalized):
        raise ValueError("Ambiguous column names after normalization")
    names = dict(zip(normalized, df.columns))
    matches=list(dict.fromkeys(names[a.upper()] for a in aliases if a.upper() in names))
    if len(matches)==1:return matches[0]
    if not matches and not required:return None
    raise ValueError(f'Ambiguous or absent mapping: {aliases}; matches={matches}. Review audit/headers.json; explicitly edit schema.')

def audited_sites(root,schema):
    """Read the pinned release, verify absent tables, and return the strict site cohort."""
    if not schema.get('source_crs') or schema.get('coordinate_fields') != 'xy':
        raise ValueError('Require audited source_crs and coordinate_fields before real preparation')
    raw=Path(root)/'raw'
    manifest=json.loads((raw/'manifest.json').read_text())
    paths={}
    for item in manifest['files']:
        path=raw/item['file']
        if checksum(path,'sha256') != item['sha256']:
            raise ValueError(f'Unexpected hash for {path.name}')
        paths[path.name.split('_')[1]]=path
    def read(table,cols):
        return pd.read_csv(paths[table],encoding='utf-8-sig',dtype=str,usecols=cols,keep_default_na=False)
    cols = [schema[k][0] for k in ('site_id','project_id','x','y','site_qc','layer_errors',
                                  'spt_errors','vs_errors','bedrock','termination')]
    cols += [v[0] for v in schema['spt_averages'].values()]
    df=read('site',cols)
    def get(key):
        return df[resolve(df,schema[key])]
    def num(key):
        return pd.to_numeric(get(key),errors='raise').replace(-999,np.nan)
    sid=get('site_id')
    pid=get('project_id')
    if sid.duplicated().any() or sid.isin(['','-999']).any():
        raise ValueError('Invalid site keys')
    projects=read('project',[schema['project_id'][0]])[schema['project_id'][0]]
    if projects.duplicated().any():
        raise ValueError('Duplicate project IDs')
    qc=get('site_qc')
    valid=pd.Series(True,index=df.index)
    for table,key in [('layer','layer_errors'),('spt','spt_errors'),('vs','vs_errors')]:
        parents=read(table,[schema['child_link']])[schema['child_link']].unique()
        present=sid.isin(parents)
        errors=num(key)
        if not errors.isna().equals(~present):
            raise ValueError(f'Unexpected sentinel pattern for {key}')
        valid &= errors.eq(0) if table=='layer' else (errors.eq(0)|~present)
    published=valid & ~qc.str.split(';').map(lambda codes: 'W' in codes)
    ok=valid & qc.isin(['O','C']) & pid.isin(projects)
    x,y=num('x').to_numpy(),num('y').to_numpy()
    crs=schema['source_crs']
    lon,lat=Transformer.from_crs(crs,'EPSG:4326',always_xy=True).transform(x,y)
    ok &= (lon>=124)&(lon<=132)&(lat>=32)&(lat<=40)
    result=pd.DataFrame(dict(site_id=sid,project_id=pid,x=x,y=y,BRDPG=num('bedrock')))
    result['BRDPG']=result.BRDPG.where(result.BRDPG>=0)
    for name,aliases in schema['spt_averages'].items():
        v=pd.to_numeric(df[resolve(df,aliases)],errors='raise')
        result[name]=v.where(v>=0)
    ok &= result[TARGETS].notna().any(axis=1)
    if (ok & (result.BRDPG>num('termination'))).any():
        raise ValueError('Check observed bedrock against borehole termination')
    result=result.loc[ok].copy()
    repeated=result.duplicated(['x','y'],keep=False)
    result=result.loc[~repeated].reset_index(drop=True)
    if len(result)<100:
        raise ValueError('Insufficient usable sites')
    result['x'],result['y']=Transformer.from_crs(crs,'EPSG:5179',always_xy=True).transform(
        result.x.to_numpy(),result.y.to_numpy())
    if not np.isfinite(result[['x','y']]).all().all():
        raise ValueError('Nonfinite transformed coordinates')
    report=dict(raw_sites=len(df),publication_rule=int(published.sum()),excluded_coincident=int(repeated.sum()),
                pilot_sites=len(result),target_counts=result[TARGETS].count().to_dict(),crs='EPSG:5179',
                source_crs=crs,schema=schema,raw_manifest_sha256=checksum(raw/'manifest.json','sha256'),
                note='Complete coincident groups excluded. Missing BRDPG is unobserved. No upper cap on MN averages.')
    return result,report


def prepare(root,schema,output_root=None):
    result,report=audited_sites(root,schema)
    out=Path(output_root or root)/'prepared'
    out.mkdir(exist_ok=False)
    result.to_csv(out/'sites.csv',index=False)
    report['sha256']=checksum(out/'sites.csv','sha256')
    save_json(out/'manifest.json',report)
    return report

def synthetic(root, n=2500, seed=7):
    rng=np.random.default_rng(seed); xy=rng.uniform(0,12000,(n,2)); x,y=xy.T
    br=15+6*np.sin(x/900)+4*np.cos(y/700)+3*(x>6000)+rng.normal(0,1,n)
    d=pd.DataFrame({'site_id':[f'SYN{i}' for i in range(n)],'project_id':(x//2000).astype(int)*10+(y//2000).astype(int),'x':x,'y':y,'BRDPG':br})
    for depth in [3,5,10,15,20]: d[f'N{depth}']=np.clip(10+depth*.6+br*.4+3*np.sin(y/500)+rng.normal(0,2,n),0,50)
    for t in TARGETS: d.loc[rng.random(n)<.12,t]=np.nan
    p=Path(root)/'prepared'; p.mkdir(parents=True,exist_ok=True); d.to_csv(p/'sites.csv',index=False); save_json(p/'manifest.json',{'synthetic':True,'sha256':checksum(p/'sites.csv','sha256')})
