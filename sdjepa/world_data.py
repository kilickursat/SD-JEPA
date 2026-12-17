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
