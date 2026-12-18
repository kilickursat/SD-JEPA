"""Short-lived, single-writer development stages on the existing Modal Volume."""
from datetime import datetime, timezone
import json
import re
import subprocess
import sys
import time
from pathlib import Path
import modal
volume = modal.Volume.from_name('sd-jepa-geodata-ai-data',create_if_missing=False)
source = Path('/vol/sdjepa/sources/19777659')
base = Path('/vol/sdjepa')
src = Path(__file__).resolve().parent
image = (modal.Image.debian_slim(python_version='3.11')
         .apt_install('libgomp1')
         .pip_install('numpy==1.26.4','pandas==2.2.3','scipy==1.14.1','pyproj==3.7.0',
                      'requests==2.32.3','torch==2.5.1','pytest==8.3.4','matplotlib==3.9.3')
         .add_local_python_source('sdjepa')
         .add_local_file(src/'configs/schema.json','/root/configs/schema.json')
         .add_local_file(src/'configs/pilot.json','/root/configs/pilot.json')
         .add_local_file(src/'tests/test_pipeline.py','/root/tests/test_pipeline.py')
         .add_local_file(src/'configs/smoke.json','/root/configs/smoke.json'))
options = dict(image=image,volumes={'/vol':volume},cpu=(2,2),memory=(8192,8192),
               max_containers=1,retries=0,scaledown_window=5,timeout=1800,startup_timeout=300,
               env={'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'})

app = modal.App('sd-jepa-holdout')
src = Path(__file__).resolve().parent
for test in sorted((src/'tests').glob('test_*.py')):
    if test.name != 'test_pipeline.py':
        image = image.add_local_file(test,'/root/tests/'+test.name)
opts = dict(options,image=image,timeout=600)

def now():
    return datetime.now(timezone.utc).isoformat()

def path(run):
    if not re.fullmatch(r'study-[a-f0-9]{14}',run):
        raise ValueError('Invalid run ID')
    volume.reload()
    return base/'runs'/run

def tests(folder):
    res = subprocess.run([sys.executable,'-m','pytest','-q','/root/tests'],cwd='/root',
                         capture_output=True,text=True)
    print(res.stdout,res.stderr,flush=True)
    res.check_returncode()
    (folder/'tests.txt').write_text(res.stdout+res.stderr)

def seal(folder,rev,info):
    from sdjepa.corridor import sha,save_json
    files={str(f.relative_to(folder)):sha(f) for f in sorted(folder.rglob('*')) if f.is_file()}
    save_json(folder/'manifest.json',dict(revision=rev,utc=now(),files=files,summary=info))
    volume.commit()
    return dict(digest=sha(folder/'manifest.json'),files=len(files),summary=info)

def load(folder,digest):
    from sdjepa.corridor import checked
    p=folder/'manifest.json'
    checked(p,digest)
    doc=json.loads(p.read_text())
    for f,h in doc['files'].items():
        checked(folder/f,h)
    return doc

@app.function(**opts)
def audit(run,c,rev):
    from sdjepa.study import paths,inspect_failure,geometry
    from sdjepa.data import save_json
    import importlib.metadata as md
    root=path(run)
    root.mkdir()
    out=root/'audit'
    out.mkdir()
    save_json(out/'config.json',c)
    save_json(out/'environment.json',dict(start=now(),python=sys.version,
              packages={d.name:d.version for d in md.distributions()}))
    tests(out)
    p=paths(base,c)
    info=dict(source=inspect_failure(base,p),reserve=geometry(base,c,p,out))
    return seal(out,rev,info)


def continue_study(run,prev,digest,rev,name):
    root=path(run)
    expected={'develop':'audit','check':'develop','fit':'check','review':'fit','freeze':'review','evaluate':'freeze'}[name]
    if prev!=expected:
        raise ValueError('Stage out of order')
    prev='review2' if prev=='review' else prev
    meta=load(root/prev,digest)
    chain={**meta['summary'].get('chain',{}),prev:digest}
    for sub,h in chain.items():
        if sub!=prev:
            load(root/sub,h)
    c=json.loads((root/'audit/config.json').read_text())
    out=root/('review2' if name=='review' else name)
    out.mkdir(exist_ok=False)
    return root,out,c,chain


@app.function(**dict(opts,memory=(16384,16384)))
def develop(run,prev,digest,rev):
    from sdjepa.study import paths
    from sdjepa.profiles import build_profiles,baseline,load_arrays
    import pandas as pd
    import numpy as np
    root,out,c,chain=continue_study(run,prev,digest,rev,'develop')
    tests(out)
    p=paths(base,c)
    data=build_profiles(base,p,c,out)
    grids=[]
    for task in ('layer','spt'):
        pred,rows=baseline(load_arrays(out,task),task)
        np.save(out/(task+'_base.npy'),pred)
        grids.extend(rows)
    pd.DataFrame(grids).to_csv(out/'profile_grid.csv',index=False)
    return seal(out,rev,dict(chain=chain,counts=data))


@app.function(**opts)
def check(run,prev,digest,rev):
    root,out,c,chain=continue_study(run,prev,digest,rev,'check')
    tests(out)
    return seal(out,rev,dict(chain=chain))


@app.function(**dict(opts,memory=(16384,16384),timeout=1200),gpu='L40S')
def fit(run,prev,digest,rev):
    from sdjepa.profile_models import train,Profiles,load_arrays
    import torch
    start=time.monotonic()
    root,out,c,chain=continue_study(run,prev,digest,rev,'fit')
    assert json.loads((root/prev/'manifest.json').read_text())['revision']==rev
    assert torch.cuda.device_count()==1 and 'L40S' in torch.cuda.get_device_name(0)
    info=json.loads((root/'develop/profile_info.json').read_text())
    result=[]
    for name in ['layer','spt']:
        data=Profiles(load_arrays(root/'develop',name),name,info,'cuda')
        result.append(train(data,c,out/name,volume.commit))
        del data
    return seal(out,rev,dict(chain=chain,device=torch.cuda.get_device_name(0),
                torch=str(torch.__version__),tasks=result,elapsed=time.monotonic()-start))


@app.function(**opts)
def review(run,prev,digest,rev):
    from sdjepa.study_metrics import review as run_review
    from sdjepa.study import paths
    root,out,c,chain=continue_study(run,prev,digest,rev,'review')
    tests(out)
    r=run_review(paths(base,c),root,c,out)
    return seal(out,rev,dict(chain=chain,**r))

@app.function(**dict(opts,memory=(12288,12288)))
def freeze(run,prev,digest,rev):
    from sdjepa.holdout import forecast
    root,out,c,chain=continue_study(run,prev,digest,rev,'freeze')
    tests(out)
    stats=forecast(base,root,c,out)
    return seal(out,rev,dict(chain=chain,**stats))


@app.function(**opts)
def evaluate(run,prev,digest,rev):
    from sdjepa.holdout import evaluate as final
    root,out,c,chain=continue_study(run,prev,digest,rev,'evaluate')
    assert json.loads((root/'freeze/manifest.json').read_text())['revision']==rev
    assert (root/'freeze/tests.txt').exists()
    stats=final(base,root,c,out)
    return seal(out,rev,dict(chain=chain,**stats))

@app.function(**opts)
def verify(run,prev,digest,rev):
    from sdjepa.corridor import sha
    from zipfile import ZipFile,ZIP_DEFLATED
    assert prev=='evaluate'
    root=path(run)
    last=load(root/prev,digest)
    chain={**last['summary']['chain'],prev:digest}
    files=0
    for stage,h in chain.items():
        files+=len(load(root/stage,h)['files'])
    out=root/'verify'
    out.mkdir()
    export=out/'aggregates.zip'
    with ZipFile(export,'x',compression=ZIP_DEFLATED) as z:
        for stage in chain:
            folder=root/stage
            z.write(folder/'manifest.json',stage+'/manifest.json')
            if (folder/'tests.txt').exists():
                z.write(folder/'tests.txt',stage+'/tests.txt')
        for stage,items in dict(audit=['config.json','environment.json'],
                develop=['profile_grid.csv','profile_counts.csv','profile_info.json'],
                fit=['layer/history.csv','spt/history.csv'],
                review2=['profiles.csv','profile_seeds.csv','classes.csv','contacts.csv','calibration.json',
                         'uncertainty.csv','spacing.csv','distance_targets.csv'],
                freeze=['regional_choices.csv'],
                evaluate=['regional.csv','regional_bins.csv','counts.json','transfer_counts.csv',
                          'transfer.csv','transfer_spacing.csv']).items():
            for item in items:
                f=root/stage/item
                if f.exists():
                    z.write(f,stage+'/'+item)
    return seal(out,rev,dict(verified=files,manifests=len(chain),export=sha(export)))
