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

def prepare(root,schema):
    if not schema.get('source_crs') or schema.get('coordinate_fields') not in ('longitude_latitude', 'xy'):
        raise ValueError('Require audited source_crs and coordinate_fields before real preparation')
    root=Path(root); raw=root/'raw'; paths=list(raw.glob('*_site_*.csv'))
    if len(paths)!=1: raise ValueError('Expected exactly one site CSV')
    df=pd.read_csv(paths[0],dtype=str,encoding='utf-8-sig'); n0=len(df)
    get=lambda key: df[resolve(df,schema[key])]
    num=lambda key: pd.to_numeric(get(key),errors='coerce').replace(-999,np.nan)
    qc=get('site_qc').fillna('UNKNOWN').astype(str).str.strip()
    # Conservative pilot subset: valid or corrected coordinates, zero recorded layer/SPT/VS errors.
    ok=qc.isin(['O','C']) & (num('layer_errors')==0) & (num('spt_errors')==0) & (num('vs_errors')==0)
    crs = schema['source_crs']
    keys = ('longitude', 'latitude') if schema['coordinate_fields']=='longitude_latitude' else ('x','y')
    xx, yy = map(num, keys)
    x,y=Transformer.from_crs(crs,'EPSG:5179',always_xy=True).transform(xx.to_numpy(),yy.to_numpy())
    invlon,invlat=Transformer.from_crs('EPSG:5179','EPSG:4326',always_xy=True).transform(x,y)
    ok &= np.isfinite(x)&np.isfinite(y)&(invlon>=124)&(invlon<=132)&(invlat>=32)&(invlat<=40)
    sid=get('site_id').str.strip(); pid=get('project_id').str.strip(); ok &= sid.notna()&pid.notna()&~sid.astype(str).isin(['-999',''])&~pid.astype(str).isin(['-999',''])
    result=pd.DataFrame({'site_id':sid.astype(str),'project_id':pid.astype(str),'x':x,'y':y,'BRDPG':num('bedrock')})
    result.loc[result.BRDPG<0,'BRDPG']=np.nan
    for name,aliases in schema['spt_averages'].items():
        col=resolve(df,aliases); v=pd.to_numeric(df[col],errors='coerce'); result[name]=v.where(v.between(0,50))
    result=result.loc[ok].copy(); result=result[result[TARGETS].notna().any(axis=1)]
    # Do not use site IDs as features. Fail on conflicting duplicate IDs; collapse identical coordinates conservatively.
    if result.site_id.duplicated().any(): raise ValueError('Duplicate site identifiers require manual relational-key audit.')
    if result.duplicated(['x','y']).any(): raise ValueError('Coincident sites require a documented duplicate policy.')
    if len(result)<100: raise ValueError('Insufficient usable sites; inspect QC and schema')
    out=root/'prepared'; out.mkdir(exist_ok=True); result.to_csv(out/'sites.csv',index=False)
    report={'raw_sites':n0,'pilot_sites':len(result),'target_counts':result[TARGETS].count().to_dict(),'crs':'EPSG:5179','source_crs':crs,'schema':schema,'sha256':checksum(out/'sites.csv','sha256'),'note':'Strict pilot QC, not intended to reproduce published 224965 count. Bedrock missing is not zero; SPT means are source-defined.'}
    save_json(out/'manifest.json',report); return report

def synthetic(root, n=2500, seed=7):
    rng=np.random.default_rng(seed); xy=rng.uniform(0,12000,(n,2)); x,y=xy.T
    br=15+6*np.sin(x/900)+4*np.cos(y/700)+3*(x>6000)+rng.normal(0,1,n)
    d=pd.DataFrame({'site_id':[f'SYN{i}' for i in range(n)],'project_id':(x//2000).astype(int)*10+(y//2000).astype(int),'x':x,'y':y,'BRDPG':br})
    for depth in [3,5,10,15,20]: d[f'N{depth}']=np.clip(10+depth*.6+br*.4+3*np.sin(y/500)+rng.normal(0,2,n),0,50)
    for t in TARGETS: d.loc[rng.random(n)<.12,t]=np.nan
    p=Path(root)/'prepared'; p.mkdir(parents=True,exist_ok=True); d.to_csv(p/'sites.csv',index=False); save_json(p/'manifest.json',{'synthetic':True,'sha256':checksum(p/'sites.csv','sha256')})
