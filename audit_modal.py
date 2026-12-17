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
         .add_local_python_source('sdjepa'))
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
