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

app = modal.App('sd-jepa-residual')
src = Path(__file__).resolve().parent
for test in sorted((src/'tests').glob('test_*.py')):
    if test.name != 'test_pipeline.py':
        image = image.add_local_file(test,'/root/tests/'+test.name)
opts = dict(options,image=image,timeout=600)

def now():
    return datetime.now(timezone.utc).isoformat()

def path(run):
    if not re.fullmatch(r'residual-[a-f0-9]{14}',run):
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
def check(run,c,rev):
    from sdjepa.study import paths
    from sdjepa.residual import get_data
    from sdjepa.data import save_json
    import importlib.metadata as md
    import numpy as np
    root=path(run)
    root.mkdir()
    out=root/'check'
    out.mkdir()
    tests(out)
    p=paths(base,c)
    data,tuning=get_data(p['prepare'],c)
    pred=np.load(p['baselines']/'pred.npz')
    np.testing.assert_allclose(data[2]['anchor'],pred['pred'][:,0],rtol=1.e-8)
    save_json(out/'config.json',c)
    save_json(out/'environment.json',dict(python=sys.version,
            packages={d.name:d.version for d in md.distributions()}))
    np.save(out/'tune.npy',tuning)
    return seal(out,rev,dict(sizes=[len(x['anchor']) for x in data],tune=int(tuning.sum())))


@app.function(**dict(opts,memory=(12288,12288),timeout=1200),gpu='L40S')
def fit(run,prev,digest,rev):
    from sdjepa.study import paths
    from sdjepa.residual import get_data,train
    import torch
    import numpy as np
    start=time.monotonic()
    root=path(run)
    assert prev=='check' and load(root/'check',digest)['revision']==rev
    c=json.loads((root/'check/config.json').read_text())
    p=paths(base,c)
    data,tuning=get_data(p['prepare'],c)
    np.testing.assert_array_equal(tuning,np.load(root/'check/tune.npy'))
    out=root/'fit'
    out.mkdir()
    assert torch.cuda.device_count()==1 and 'L40S' in torch.cuda.get_device_name()
    info=train(data,tuning,c,out,volume.commit,'cuda')
    return seal(out,rev,dict(check=digest,device=torch.cuda.get_device_name(),torch=str(torch.__version__),
                             seconds=time.monotonic()-start,**info))

@app.function(**opts)
def score(run,prev,digest,rev):
    from sdjepa.study import paths
    from sdjepa.residual_score import score as assess,figures
    from sdjepa.corridor import sha
    from zipfile import ZipFile,ZIP_DEFLATED
    root=path(run)
    assert prev=='fit'
    fit_doc=load(root/'fit',digest)
    check_hash=fit_doc['summary']['check']
    load(root/'check',check_hash)
    c=json.loads((root/'check/config.json').read_text())
    out=root/('score-'+rev[:10])
    out.mkdir()
    tests(out)
    info=assess(paths(base,c),c,root/'fit',out)
    figures(out)
    zpath=out/'residual.zip'
    with ZipFile(zpath,'x',compression=ZIP_DEFLATED) as z:
        for f in sorted(out.iterdir()):
            if f.name not in ('points_private.csv','residual.zip'):
                z.write(f,'results/'+f.name)
        for f in ['check/manifest.json','fit/manifest.json','check/config.json','check/tests.txt',
                  'check/environment.json','fit/history.csv']:
            z.write(root/f,f)
    return seal(out,rev,dict(check=check_hash,fit=digest,export=sha(zpath),**info))


@app.function(**opts)
def verify(run,prev,digest,rev):
    from zipfile import ZipFile
    root=path(run)
    assert prev=='score'
    out=root/('score-'+rev[:10])
    doc=load(out,digest)
    count=len(doc['files'])
    for stage in ['check','fit']:
        count+=len(load(root/stage,doc['summary'][stage])['files'])
    with ZipFile(out/'residual.zip') as z:
        assert z.testzip() is None
        assert not any('private' in key or key.endswith(('.pt','.npz')) for key in z.namelist())
    return dict(files=count,export=doc['summary']['export'])
