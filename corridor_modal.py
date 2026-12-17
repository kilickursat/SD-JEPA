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

app = modal.App('sd-jepa-corridors')
src = Path(__file__).resolve().parent
for test in sorted((src/'tests').glob('test_*.py')):
    if test.name != 'test_pipeline.py':
        image = image.add_local_file(test,'/root/tests/'+test.name)
opts = dict(options,image=image,timeout=600)

def now():
    return datetime.now(timezone.utc).isoformat()

def path(run):
    if not re.fullmatch(r'gap-[a-f0-9]{14}',run):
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

def stage(run,prev,digest,name,rev):
    parent={'baselines':'prepare','check':'baselines','fit':'check','score':'fit','verify':'score'}[name]
    if not (prev==parent=='prepare' or re.fullmatch(parent+'-[a-f0-9]{10}',prev)):
        raise ValueError('Invalid prior stage')
    root=path(run)
    doc=load(root/prev,digest)
    if prev!='prepare':
        freeze=load(root/'prepare',doc['summary']['freeze'])
    else:
        freeze=doc
    out=root/(name+'-'+rev[:10])
    out.mkdir()
    return root,doc,freeze,out,json.loads((root/'prepare'/'config.json').read_text())

@app.function(**opts)
def prepare(run,c,rev):
    import importlib.metadata as md
    from sdjepa.corridor import prepare as setup,save_json
    root=path(run)
    root.mkdir()
    folder=root/'prepare'
    folder.mkdir()
    save_json(folder/'config.json',c)
    save_json(folder/'environment.json',dict(start=now(),python=sys.version,
                packages={d.name:d.version for d in md.distributions()}))
    tests(folder)
    info=setup(folder,base,c)
    if min(info['counts']['paired_episodes'])<10:
        raise ValueError(info['counts'])
    return seal(folder,rev,info)

@app.function(**opts)
def baselines(run,previous,digest,rev):
    from sdjepa.corridor_base import fit
    root,doc,freeze,out,c=stage(run,previous,digest,'baselines',rev)
    tests(out)
    info=fit(root/'prepare',out,c,freeze['summary'])
    return seal(out,rev,dict(freeze=digest,**info))

@app.function(**opts)
def check(run,previous,digest,rev):
    root,doc,freeze,out,c=stage(run,previous,digest,'check',rev)
    tests(out)
    return seal(out,rev,dict(freeze=doc['summary']['freeze'],baselines=previous,base_sha=digest))


@app.function(**dict(opts,timeout=1200,memory=(12288,12288)),gpu='L40S')
def fit(run,previous,digest,rev):
    import torch
    from sdjepa.cv_neural import run as train
    start=time.monotonic()
    root,doc,freeze,out,c=stage(run,previous,digest,'fit',rev)
    if doc['revision']!=rev or list(root.glob('fit-*/manifest.json')):
        raise ValueError('Require tested revision and no previous completed fit')
    load(root/doc['summary']['baselines'],doc['summary']['base_sha'])
    device=torch.cuda.get_device_name(0)
    if 'L40S' not in device or torch.cuda.device_count()!=1:
        raise ValueError(device)
    info=train(root/'prepare',c,freeze['summary'],volume.commit,corridor_output=out)
    return seal(out,rev,dict(**doc['summary'],check=previous,check_sha=digest,device=device,
                    torch=str(torch.__version__),cuda=torch.version.cuda,elapsed=time.monotonic()-start,**info))


@app.function(**opts)
def score(run,previous,digest,rev):
    from zipfile import ZipFile,ZIP_DEFLATED
    from sdjepa.corridor_score import score as evaluate,plots
    from sdjepa.corridor import sha
    root,doc,freeze,out,c=stage(run,previous,digest,'score',rev)
    info=doc['summary']
    stages={'prepare':info['freeze'],info['baselines']:info['base_sha'],
            info['check']:info['check_sha'],previous:digest}
    for folder,h in stages.items():
        load(root/folder,h)
    if list(root.glob('score-*/manifest.json')):
        raise ValueError('Existing scores are immutable')
    tests(out)
    rows=evaluate(root/'prepare',root/info['baselines'],root/previous,out,c)
    assert rows==freeze['summary']['counts']['paired_episodes'][2]
    plots(out)
    archive=out/'results.zip'
    with ZipFile(archive,'x',compression=ZIP_DEFLATED) as z:
        for f in sorted(out.iterdir()):
            if f!=archive:
                z.write(f,'results/'+f.name)
        for folder,items in [('prepare',['config.json','coverage.csv','environment.json','tests.txt']),
                (info['baselines'],['correlation.csv','grid.csv','tests.txt']),
                (info['check'],['tests.txt']),(previous,['complete.json','history.csv'])]:
            for f in items+['manifest.json']:
                z.write(root/folder/f,folder+'/'+f)
    return seal(out,rev,dict(freeze=info['freeze'],stages=stages,rows=rows,export=sha(archive)))


@app.function(**opts)
def verify(run,previous,digest,rev):
    from zipfile import ZipFile
    if not re.fullmatch('score-[a-f0-9]{10}',previous):
        raise ValueError('Score receipt required')
    root=path(run)
    score_doc=load(root/previous,digest)
    count=len(score_doc['files'])
    for folder,h in score_doc['summary']['stages'].items():
        count+=len(load(root/folder,h)['files'])
    with ZipFile(root/previous/'results.zip') as z:
        assert z.testzip() is None
        assert not any(f.endswith(('.npz','.pt','.gz','queries.csv','sites.csv','masks.csv')) for f in z.namelist())
    return dict(files=count,manifests=5,export=score_doc['summary']['export'])


@app.function(**opts)
def diagnose(run,previous,digest,rev):
    from sdjepa.corridor_diagnostics import diagnostics
    if not re.fullmatch('score-[a-f0-9]{10}',previous):
        raise ValueError('Score receipt required')
    root=path(run)
    stages=load(root/previous,digest)['summary']['stages']
    for folder,h in stages.items():
        load(root/folder,h)
    out=root/('diagnose-'+rev[:10])
    out.mkdir()
    tests(out)
    rows=diagnostics(root,root/previous,stages,out)
    return seal(out,rev,dict(score=digest,rows=rows,posthoc=True))
