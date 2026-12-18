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

app = modal.App('sd-jepa-world')
src = Path(__file__).resolve().parent
for test in sorted((src/'tests').glob('test_*.py')):
    if test.name != 'test_pipeline.py':
        image = image.add_local_file(test,'/root/tests/'+test.name)
opts = dict(options,image=image,timeout=600)

def now():
    return datetime.now(timezone.utc).isoformat()

def path(run):
    if not re.fullmatch(r'world-[a-f0-9]{14}',run):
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
    from sdjepa.world_data import inspect
    from sdjepa.data import save_json
    import importlib.metadata as md
    root=path(run)
    root.mkdir()
    out=root/'audit'
    out.mkdir()
    save_json(out/'config.json',c)
    save_json(out/'environment.json',dict(python=sys.version,packages={d.name:d.version for d in md.distributions()}))
    return seal(out,rev,inspect(out,c))

def advance(run,prev,digest,stage,rev):
    root=path(run)
    out=root/(stage+'-'+rev[:10])
    meta=load(root/prev,digest)
    chain={**meta['summary'].get('chain',{}),prev:digest}
    c=json.loads((root/'audit/config.json').read_text())
    out.mkdir()
    return root,out,c,chain

@app.function(**opts)
def snapshot(run,prev,digest,rev):
    from sdjepa.world_data import snapshot as fetch
    assert prev=='audit'
    root,out,c,chain=advance(run,prev,digest,'snapshot',rev)
    return seal(out,rev,dict(chain=chain,**fetch(root/prev,out,c)))

@app.function(**dict(opts,memory=(16384,16384)))
def prepare(run,prev,digest,rev):
    from sdjepa.world_data import prepare as assemble
    assert prev.startswith('snapshot-')
    root,out,c,chain=advance(run,prev,digest,'prepare',rev)
    return seal(out,rev,dict(chain=chain,**assemble(base,root/prev,out,c)))

def stagepath(root,chain,key):
    return root/next(k for k in chain if k.startswith(key+'-'))

@app.function(**opts)
def check(run,prev,digest,rev):
    from sdjepa.world import tune
    assert prev.startswith('prepare-')
    root,out,c,chain=advance(run,prev,digest,'check',rev)
    tests(out)
    return seal(out,rev,dict(chain=chain,choices=tune(root/prev,out)))

@app.function(**dict(opts,timeout=1800,memory=(12288,12288)),gpu='L40S')
def fit(run,prev,digest,rev):
    from sdjepa.world import fit as train
    import torch
    assert prev=='check-'+rev[:10]
    root,out,c,chain=advance(run,prev,digest,'fit',rev)
    info=train(stagepath(root,chain,'prepare'),root/prev,out,c,volume.commit,'cuda')
    return seal(out,rev,dict(chain=chain,device=torch.cuda.get_device_name(),torch=str(torch.__version__),**info))

@app.function(**opts)
def freeze(run,prev,digest,rev):
    from sdjepa.world_score import freeze as predict
    assert prev.startswith('fit-')
    root,out,c,chain=advance(run,prev,digest,'freeze',rev)
    for sub,h in chain.items():load(root/sub,h)
    tests(out)
    info=predict(stagepath(root,chain,'prepare'),stagepath(root,chain,'check'),root/prev,out,c,volume.commit)
    return seal(out,rev,dict(chain=chain,**info))

@app.function(**opts)
def score(run,prev,digest,rev):
    from sdjepa.world_score import evaluate
    assert prev=='freeze-'+rev[:10]
    root,out,c,chain=advance(run,prev,digest,'score',rev)
    prep=stagepath(root,chain,'prepare')
    load(prep,chain[prep.name])
    return seal(out,rev,dict(chain=chain,**evaluate(prep,root/prev,out,c)))

render_image=image.add_local_file(src/'paper/atlas/viewer.html','/root/atlas.html')

@app.function(**dict(opts,image=render_image,memory=(12288,12288)))
def render(run,prev,digest,rev):
    from sdjepa.world_visual import draw
    from sdjepa.corridor import sha
    from zipfile import ZipFile,ZIP_DEFLATED
    assert prev.startswith('score-')
    root,out,c,chain=advance(run,prev,digest,'render',rev)
    for stage,h in chain.items():load(root/stage,h)
    def stage(k):return stagepath(root,chain,k)
    assets=out/'graphics'
    assets.mkdir()
    result=draw(stage('prepare'),stage('freeze'),stage('score'),stage('snapshot'),assets,c)
    files={'prepare':['eligibility.csv','sources.csv','counts.json'],'check':['tests.txt','choices.json','grid.csv'],
           'fit':['training.csv','history.csv'],'freeze':['prior.json','calibration.csv','tests.txt'],
           'score':[x.name for x in stage('score').glob('*.csv')]}
    with ZipFile(out/'figures.zip','x',ZIP_DEFLATED) as z:
        for k in chain:
            z.write(root/k/'manifest.json','manifests/'+k+'.json')
        for n in ['config.json','environment.json','schema.json']:
            z.write(root/'audit'/n,'audit/'+n)
        for k,items in files.items():
            for item in items:z.write(stage(k)/item,k+'/'+item)
        for p in assets.iterdir():z.write(p,'graphics/'+p.name)
    return seal(out,rev,dict(chain=chain,export=sha(out/'figures.zip'),**result))

@app.function(**opts)
def verify(run,prev,digest,rev):
    from zipfile import ZipFile
    assert prev.startswith('render-')
    root=path(run)
    m=load(root/prev,digest)
    total=len(m['files'])
    for k,h in m['summary']['chain'].items():total+=len(load(root/k,h)['files'])
    with ZipFile(root/prev/'figures.zip') as z:
        assert not z.testzip()
        assert all(not s.endswith(('.pt','.npz','.gz','.npy')) for s in z.namelist())
    return dict(files=total,export=m['summary']['export'])
