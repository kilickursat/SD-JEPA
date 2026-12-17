"""Public KoreaGeoTechDB inventory and quality checks, no model fitting."""
from pathlib import Path
import json
import time
from datetime import datetime,timezone
import modal

app = modal.App('sd-jepa-geodata-ai-audit')
vol = modal.Volume.from_name('sd-jepa-geodata-ai-data',create_if_missing=False)
image = (modal.Image.debian_slim(python_version='3.11')
         .pip_install('numpy==1.26.4','pandas==2.2.3','pyproj==3.7.0','requests==2.32.3','duckdb==1.3.2')
         .add_local_python_source('sdjepa')
         .add_local_file(Path(__file__).parent/'docs/audit/profile.json','/root/reference.json')
         .add_local_file(Path(__file__).parent/'configs/schema.json','/root/configs/schema.json'))
opts = dict(image=image,volumes={'/vol':vol},cpu=(2,2),memory=(8192,8192),
            max_containers=1,scaledown_window=5,retries=0,timeout=1200,startup_timeout=180)
root = Path('/vol/sdjepa/sources/19777659')
raw = root/'raw'
audit = root/'audit'


@app.function(**opts)
def download(revision):
    import requests
    from sdjepa.data import save_json, checksum, RECORD
    from sdjepa.data import audit as sample
    start = time.monotonic()
    vol.reload()
    raw.mkdir(exist_ok=True,parents=True)
    url = f'https://zenodo.org/api/records/{RECORD}'
    r = requests.get(url, timeout=45)
    r.raise_for_status()
    meta = r.json()
    info = meta['metadata']
    if str(meta['id'])!=str(RECORD) or meta['doi']!=f'10.5281/zenodo.{RECORD}':
        raise ValueError('Record identity mismatch')
    files = meta['files']
    print({k:info.get(k) for k in ('title','version','license','access_right','publication_date')})
    print([(f['key'],f['size'],f['checksum']) for f in files])
    if info.get('access_right')!='open' or not info.get('license'):
        raise ValueError('Check record access and license')
    if sum(f['size'] for f in files)>10_000_000_000:
        raise ValueError('Review download size')
    record = raw/'zenodo_record.json'
    if not record.exists():
        record.write_bytes(r.content)
    frozen = json.loads(record.read_bytes())
    if {f['key']:f['checksum'] for f in frozen['files']}!={f['key']:f['checksum'] for f in files}:
        raise ValueError('Versioned source inventory changed')
    vol.commit()
    inventory = []
    for item in files:
        key = item['key']
        if key == 'KoreaGeotechDBv1.0.sql':
            continue  # Parallel MySQL dump of the five CSV tables, Choi et al., Table 16.
        if Path(key).name!=key or not key.lower().endswith('.csv'):
            raise ValueError(f'Review non-CSV source {key}')
        dest = raw/key
        algo,expected = item['checksum'].split(':',1)
        if not dest.exists():
            tmp = Path('/tmp')/(key+'.part')
            with requests.get(item['links']['self'],timeout=(30,120),stream=True) as resp:
                resp.raise_for_status()
                with tmp.open('wb') as f:
                    for chunk in resp.iter_content(2**20):
                        f.write(chunk)
            if tmp.stat().st_size!=item['size'] or checksum(tmp,algo)!=expected:
                raise ValueError(f'Bad download {key}')
            import shutil
            shutil.copyfile(tmp,dest)
            vol.commit()
        if dest.stat().st_size!=item['size'] or checksum(dest,algo)!=expected:
            raise ValueError(f'Corrupt source {key}')
        inventory.append(dict(file=key,bytes=dest.stat().st_size,checksum=item['checksum'],sha256=checksum(dest,'sha256')))
        print('Verified',key)
    if (raw/'manifest.json').exists():
        raise FileExistsError('Source already acquired')
    save_json(raw/'manifest.json',dict(files=inventory,revision=revision,record_sha256=checksum(record,'sha256'),
              finished=datetime.now(timezone.utc).isoformat(),seconds=time.monotonic()-start))
    vol.commit()
    headers = sample(root)
    vol.commit()
    return {key:value['columns'] for key,value in headers.items()}

@app.function(**opts)
def profile(revision):
    import duckdb, sys, pandas as pd, numpy as np, pyproj, csv
    from sdjepa.data import save_json, checksum
    vol.reload()
    start = time.monotonic()
    inventory=json.loads((raw/'manifest.json').read_text())
    db=duckdb.connect(config={'threads':2,'memory_limit':'4GB'})
    def one(sql):
        cur=db.execute(sql)
        return dict(zip([x[0] for x in cur.description],cur.fetchone()))
    def counts(table,col):
        return dict(db.execute(f"select coalesce({col},'<NULL>'),count(*) from {table} group by 1 order by 2 desc").fetchall())
    def tally(table, conditions):
        fields=[f'count(*) filter (where {condition}) as "{key}"' for key,condition in conditions.items()]
        return one('select '+','.join(fields)+' from '+table)
    tables={}
    keys=dict(project='PJID',site='STID',layer='LID',spt='SPTID',vs='VSID')
    for f in inventory['files']:
        path=raw/f['file']
        table=path.name.split('_')[1]
        if checksum(path,'sha256')!=f['sha256']:
            raise ValueError('Digest mismatch')
        with path.open(encoding='utf-8-sig',newline='') as fp:
            names=next(csv.reader(fp))
        if len(names)!=len(set(names)):
            raise ValueError('Duplicate headers')
        for i,chunk in enumerate(pd.read_csv(path,encoding='utf-8-sig',dtype=str,keep_default_na=False,chunksize=50000)):
            if list(chunk.columns)!=names or not isinstance(chunk.index,pd.RangeIndex):
                raise ValueError('Header/width mismatch')
            db.register('batch_data',chunk)
            if i==0:
                db.execute(f'create table {table} as select * from batch_data')
            else:
                db.execute(f'insert into {table} select * from batch_data')
            db.unregister('batch_data')
        pk=keys[table]
        stats=one(f"""select count(*) as rows, count(distinct {pk}) as unique_ids,
                  count(*) filter (where trim({pk}) in ('','-999') or {pk} is null) as missing_id from {table}""")
        print(table,stats)
        missing=tally(table,{c:f"""trim("{c}") in ('','-999','-999.0','NULL','\\N') or "{c}" is null""" for c in names})
        tables[table]=dict(**stats,columns=names,missing=missing)
    if set(tables)!=set(keys):
        raise ValueError('Incomplete set of tables')
    for t in ('site','layer','spt','vs'):
        parent, fk = ('project','PJID') if t=='site' else ('site','STID')
        tables[t].update(one(f"""select count(distinct {fk}) as parents,
                           count(*) filter(where p.{fk} is null) as orphan_rows
                           from {t} t left join {parent} p using ({fk})"""))
    qc = {c:counts(t,c) for t,c in [('site','STRE'),('layer','LRE'),('spt','SRE'),('vs','VRE'),('layer','LTYP')]}
    print('QC',qc)
    numeric = ['LONK','LATK','BBOT','BRDPG','MN03','MN05','MN10','MN15','MN20','MN25','MN30','LREC','SREC','VREC']
    def num(c):
        return f'nullif(try_cast("{c}" as double),-999)'
    projection=','.join(f'{num(c)} as {c}' for c in numeric)
    for t,flag,errors in [('layer','LRE','M|N|I|D'),('spt','SRE','M|N|U|IR'),('vs','VRE','M|N|I|D|Z|U|LH')]:
        db.execute(f"""create table {t}_qc as select STID, count(*) as {t}_n,
                   count(*) filter(where regexp_matches({flag},'(^|;)({errors})(;|$)')) as {t}_errors
                   from {t} group by STID""")
    db.execute(f"""create table summary_sites as select s.STID,s.PJID,STRE,{projection},layer_n,layer_errors,
                spt_n,vs_n,spt_errors,vs_errors, p.PJID is not null as known_project
                from site s left join project p using(PJID)
                left join layer_qc using(STID) left join spt_qc using(STID) left join vs_qc using(STID)""")
    presence={}
    for c,t in [('LREC','layer'),('SREC','spt'),('VREC','vs')]:
        presence[c]=tally('summary_sites',dict(no_rows=f'{t}_n is null',
            no_rows_and_missing=f'{t}_n is null and {c} is null',present_missing=f'{t}_n>0 and {c} is null',
            positive=f'{c}>0',present_zero=f'{c}=0 and {t}_n>0'))
        presence[c]['sentinel']=one(f"select count(*) as n from site where try_cast({c} as double)=-999")['n']
    print('Error fields by test presence',presence)
    mismatch = tally('summary_sites',{c:f'{c} is distinct from {t}_errors'
                                      for c,t in [('LREC','layer'),('SREC','spt'),('VREC','vs')]})
    coord = db.execute("select STID,LONK,LATK from summary_sites").df()
    tr = pyproj.Transformer.from_crs('EPSG:5186','EPSG:4326',always_xy=True)
    lon,lat=tr.transform(coord.LONK.to_numpy(),coord.LATK.to_numpy())
    coord['in_bounds']=(lon>=124)&(lon<=132)&(lat>=32)&(lat<=40)
    db.register('geo_check', coord[['STID','in_bounds']])
    if tables['site']['rows']!=tables['site']['unique_ids'] or tables['project']['rows']!=tables['project']['unique_ids']:
        raise ValueError('Duplicate parent IDs')
    db.execute('create view sites as select * from summary_sites join geo_check using(STID)')
    strict_errors = 'LREC=0 and (SREC=0 or (SREC is null and spt_n is null)) and (VREC=0 or (VREC is null and vs_n is null))'
    basic = strict_errors+" and layer_n>0"
    published = "not contains(STRE,'W') and "+basic
    targets = ['BRDPG','MN03','MN05','MN10','MN15','MN20','MN25','MN30']
    any_target = ' or '.join(['BRDPG>=0']+[f'{c}>=0' for c in targets[1:6]])
    rules = dict(strict_site_flag="STRE in ('O','C')",layer_present="layer_n>0",no_reported_errors=strict_errors,
                 project_exists="known_project",coordinates="in_bounds",
                 any_pilot_target=any_target)
    criteria={'all_rows':'true','publication_rule':published,'derived_errors':"not contains(STRE,'W') and layer_n>0 and layer_errors=0 and coalesce(spt_errors,0)=0 and coalesce(vs_errors,0)=0",
              'original_literal_zero':"not contains(STRE,'W') and layer_n>0 and LREC=0 and SREC=0 and VREC=0",
              'literal_W_only':"STRE!='W' and "+basic}
    keep='true'
    for label,rule in rules.items():
        keep+=f' and ({rule})'
        criteria[label]=keep
    db.execute(f'''create view candidates as select *, count(*) over(partition by LONK,LATK) as multiplicity
                  from sites where {keep}''')
    db.execute('create view unique_sites as select * from candidates where multiplicity=1')
    criteria['out_of_bounds_all']='not in_bounds'
    cohorts=tally('sites',criteria)
    cohorts.update(one('select count(*) as unique_position_sites,count(distinct PJID) as retained_projects from unique_sites'))
    print('Cohorts',cohorts)
    available={}
    for key,condition in [('all','true'),('publication',published),('pilot',keep),('unique','true')]:
        data='unique_sites' if key=='unique' else f'(select * from sites where {condition})'
        available[key]=tally(data,{**{c:f'{c}>=0' for c in targets},
            **{c+'_gt50':f'{c}>50' for c in targets[1:]},
            'br_missing':'BRDPG is null','br_missing_known_bottom':'BRDPG is null and BBOT>0',
            'br_exceeds_bottom':'BRDPG>BBOT and BBOT>0','br_negative':'BRDPG<0',
            'br_missing_no_bottom':'BRDPG is null and (BBOT is null or BBOT<=0)'})
    dup=one(f"""select count(*) as duplicate_groups, sum(n) as affected_rows,
              count(*) filter(where projects>1) as multiple_projects from
              (select LONK,LATK,count(*) as n,count(distinct PJID) as projects from sites
               where {keep} group by 1,2 having count(*)>1)""")
    spt=tally(f"""(select STID,{num('DEPTH')} as d,{num('N')} as blows,{num('PEN')} as pen_cm,
                contains(SRE,'PR') as pr from spt)""",dict(missing_depth='d is null',missing_n='blows is null',
                missing_pen='pen_cm is null',pr_any='pr',push='pr and blows=0',refusal50='pr and blows=50 and pen_cm=0',
                short_pen50='blows=50 and pen_cm>0 and pen_cm<30',gt50='blows>50'))
    extra = dict()
    extra['project_orphans']=one('''select count(distinct PJID) as unmatched_project_codes,
        count(*) filter(where PJID in ('','-999')) as missing_code_rows from sites where not known_project''')
    extra['target_range']=one('select '+','.join(f'min({c}) as {c}_min,max({c}) as {c}_max' for c in targets)+' from unique_sites')
    extra['spt_selection']=one('''select count(*) as measurements, count(distinct STID) as sites,
       count(distinct STID) filter(where contains(SRE,'PR')) as sites_with_pr,
       count(*) filter(where SRE='PR') as pr_rows from spt join unique_sites using(STID)''')
    extra['br_missing']=one('''select count(*) as candidates,count(*) filter(where rock>0) as with_rock_codes,
        count(*) filter(where bottom=BBOT) as matching_bottom from unique_sites join
        (select STID,max(try_cast(LBOT as double)) as bottom,count(*) filter(where LTYP in ('SR','MR','HR')) as rock
        from layer group by STID) q using(STID) where BRDPG is null and BBOT>0''')
    print('Cross checks',extra)
    report = dict(checks=extra,presence=presence,revision=revision,source=inventory,python=sys.version,duckdb=duckdb.__version__,
                  pandas=pd.__version__,pyproj=pyproj.__version__,tables=tables,qc=qc,
                  site_count_disagreements=mismatch,site_rules=criteria,site_counts=cohorts,
                  observed=available,coincident=dup,spt=spt,seconds=time.monotonic()-start,
                  finished=datetime.now(timezone.utc).isoformat())
    output=audit/f'profile-{revision[:10]}.json'
    if output.exists():
        raise FileExistsError(output)
    save_json(output,report)
    vol.commit()
    vol.reload()
    if json.loads(output.read_text())['revision']!=revision:
        raise ValueError('Volume reload failed')
    return dict(file=output.name,sha256=checksum(output,'sha256'),seconds=report['seconds'],
                keys={k:{x:y for x,y in t.items() if x not in ['columns','missing']} for k,t in tables.items()},
                observed=available,disagreements=mismatch,coincident=dup,spt=spt)

@app.function(**opts)
def validate(revision):
    """Compare the independent pandas reader with the full SQL audit. Persist aggregate checks only."""
    from sdjepa.data import audited_sites, save_json, checksum
    import pandas as pd
    vol.reload()
    profile_path = Path('/root/reference.json')
    if checksum(profile_path,'sha256')!='49d37afc4fcd64207edb396b06e0a213bf1c704aaca5b264e3e54cc012e77699':
        raise ValueError('Unexpected audit profile')
    expected=json.loads(profile_path.read_text())
    schema=json.loads(Path('/root/configs/schema.json').read_text())
    data,counts=audited_sites(root,schema)
    for key,metric in [('BRDPG','BRDPG'),*((k,v[0]) for k,v in schema['spt_averages'].items())]:
        if counts['target_counts'][key]!=expected['observed']['unique'][metric]:
            raise ValueError(key)
    if (counts['pilot_sites']!=expected['site_counts']['unique_position_sites'] or
            counts['publication_rule']!=expected['site_counts']['publication_rule'] or
            counts['excluded_coincident']!=expected['coincident']['affected_rows']):
        raise ValueError('Cohort discrepancy')
    averages=['MN03','MN05','MN10','MN15','MN20','MN25','MN30']
    df=pd.read_csv(raw/'koreageotechdb_site_v1.0.csv',usecols=averages+['SREC','LREC','VREC','STRE'])
    clean=df.SREC.eq(0)
    observed=df[averages].where(df[averages]>=0)
    counts['N_zero_spt_errors']=observed[clean].count().to_dict()
    counts['N_zero_spt_layer_errors']=observed[clean&df.LREC.eq(0)].count().to_dict()
    counts['N_zero_spt_errors_no_W']=observed[clean&~df.STRE.str.contains('W')].count().to_dict()
    counts['revision']=revision
    counts['finished']=datetime.now(timezone.utc).isoformat()
    dst=audit/f'validation-{revision[:10]}.json'
    if dst.exists():
        raise FileExistsError(dst)
    save_json(dst,counts)
    vol.commit()
    vol.reload()
    return dst.name,checksum(dst,'sha256'),counts

@app.function(**opts)
def intervals(revision):
    """Audit source summaries against documented irregular-interval flags without fitting."""
    from sdjepa.data import save_json, checksum
    import pandas as pd
    vol.reload()
    inventory=json.loads((raw/'manifest.json').read_text())
    for f in inventory['files']:
        if checksum(raw/f['file'],'sha256')!=f['sha256']:
            raise ValueError(f['file'])
    ds=[3,5,10,15,20,25,30]
    fields=[f'MN{d:02}' for d in ds]
    sites=pd.read_csv(raw/'koreageotechdb_site_v1.0.csv',usecols=['STID',*fields],
                      dtype={'STID':str}).set_index('STID')
    spt=pd.read_csv(raw/'koreageotechdb_spt_v1.0.csv',usecols=['STID','SRE','N','PEN','DEPTH','NLIN'],
                    dtype={'STID':str})
    ir=spt.SRE.str.contains('IR')
    first=spt[ir].groupby('STID').DEPTH.min().reindex(sites.index)
    pr=sites.index.isin(spt.loc[spt.SRE.str.contains('PR'),'STID'])
    partial=spt[(spt.N==50)&spt.PEN.between(1,29)&(spt.NLIN>=0)]
    report=dict(revision=revision,sites_with_ir=int(first.notna().sum()),counts={},
                partial_50_n=int(len(partial)),partial_50_gt50=int((partial.NLIN>50).sum()),
                partial_50_nlin_max=float(partial.NLIN.max()))
    for depth,field in zip(ds,fields):
        observed=sites[field]>=0
        report['counts'][field]=dict(no_ir_site=int((observed&first.isna()).sum()),
                    no_ir_to_depth=int((observed&(first.isna()|(first>depth))).sum()),
                    any_pr_site=int((observed&pr).sum()),zero=int((sites[field]==0).sum()))
    dst=audit/f'intervals-{revision[:10]}.json'
    if dst.exists():
        raise FileExistsError(dst)
    save_json(dst,report)
    vol.commit()
    vol.reload()
    return dst.name,checksum(dst,'sha256'),report
