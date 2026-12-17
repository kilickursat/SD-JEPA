"""Development masks and an external catalogue, all on the remote worker."""
import json
import numpy as np
import pandas as pd
from .corridor import sha
from .data import save_json


def inspect(out,c):
    import requests
    j=requests.Session()
    url=c['catalog']
    def get(path,name,params):
        r=j.get(url+path,params=params,headers={'Accept':'application/geo+json,application/json'},timeout=35)
        print(name,r.status_code,len(r.content),flush=True)
        if not r.ok:
            print(r.text[:350],flush=True)
            return None
        (out/name).write_bytes(r.content)
        return r.json()
    schema=get('/schema','schema.json',dict(f='json'))
    if schema is None:
        return dict(status='schema unavailable')
    assert schema['$defs']['BorlengdeTilBerg']['properties']['borlengdeKvalitet']['enum']==['1','2']
    opts=dict(bbox=','.join(map(str,c['bbox'])),limit=2500,f='json')
    opts['filter']="boretLengdeTilBerg.borlengdeKvalitet='2'"
    r=get('/items','page0.json',opts)
    if r is None:
        opts.pop('filter')
        r=get('/items','page0.json',opts)
    if not r or not r.get('features'):
        return dict(status='no features')
    props=r['features'][0]['properties']
    summary=dict(fields=list(props),feature_keys=list(r['features'][0]),total=r.get('numberMatched'),
                 page_size=len(r['features']),filter=opts.get('filter'))
    print(summary,flush=True)
    print('Group reference',str(props.get('undersOmr'))[:240],flush=True)
    print('Depth keys',list(props.get('boretLengdeTilBerg') or {}),flush=True)
    print('Pagination',[(k.get('rel'),k.get('href','')[-90:]) for k in r.get('links',[])][:5],flush=True)
    return summary


def snapshot(audit,out,c):
    import requests,time
    from pyproj import Transformer
    from scipy.spatial import cKDTree
    session=requests.Session()
    r=json.loads((audit/'page0.json').read_bytes())
    total=r['numberMatched']
    assert total<=40000 and len(r['features'])==1000
    rows=[]
    for offset in range(0,total,1000):
        if offset:
            opts={'bbox':','.join(map(str,c['bbox'])),'offset':offset,'limit':1000,'f':'json',
                  'filter':"boretLengdeTilBerg.borlengdeKvalitet='2'"}
            for trial in range(3):
                try:
                    res=session.get(c['catalog']+'/items',params=opts,timeout=32,
                            headers={'Accept':'application/geo+json,application/json'})
                    res.raise_for_status()
                    r=res.json()
                    break
                except (ValueError,requests.RequestException):
                    if trial==2:raise
                    time.sleep(2)
            (out/f'page{offset}.json').write_bytes(res.content)
        assert r['numberMatched']==total and len(r['features'])==min(1000,total-offset)
        for f in r['features']:
            p=f['properties']
            assert str(p['boretLengdeTilBerg.borlengdeKvalitet'])=='2'
            if not f.get('geometry') or f['geometry']['type']!='Point':continue
            lon,lat=f['geometry']['coordinates'][:2]
            assert 10.39<lon<11.26 and 59.69<lat<60.16
            rows.append(dict(fid=f['id'],lon=lon,lat=lat,project=p.get('undersOmr.1.href'),
                multiple=bool(p.get('undersOmr.2.href')),title=p.get('undersOmr.1.title'),
                owner=p.get('opphav'),datum=p.get('høydeReferanse'),z=p.get('høyde'),
                depth=p.get('boretLengdeTilBerg.borlengdeTilBerg'),end=p.get('maksBoretLengde')))
        print('Snapshot progress',offset,len(rows),flush=True)
    d=pd.DataFrame(rows)
    meta=dict(total=total,points=len(d),unique=d.fid.nunique(),grouped=int(d.project.notna().sum()),
              multiple=int(d.multiple.sum()),owners=d.owner.nunique(),references=d.datum.value_counts().head(6).to_dict())
    print(meta,flush=True)
    d=d.drop_duplicates('fid')
    d=d[d.project.notna()&~d.multiple&d.depth.ge(0)&np.isfinite(d.depth)].reset_index(drop=True)
    d['x'],d['y']=Transformer.from_crs('EPSG:4326','EPSG:25832',always_xy=True).transform(d.lon.to_numpy(),d.lat.to_numpy())
    pairs=cKDTree(d[['x','y']]).query_pairs(1.,output_type='ndarray')
    d=d.drop(index=np.unique(pairs)).reset_index(drop=True)
    meta.update(retained=len(d),projects=d.project.nunique(),close_excluded=len(np.unique(pairs)),
                usable_owner=int(d.owner.notna().sum()),groups10=int((d.groupby('project').size()>=10).sum()))
    d.to_csv(out/'norway.csv',index=False)
    return meta
