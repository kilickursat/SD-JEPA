"""Phase 3 remote CPU and L40S entrypoints."""
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
import modal

app = modal.App('sd-jepa-geodata-ai-validation')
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

opts=dict(options,image=image.add_local_file(src/'tests/test_geo.py','/root/tests/test_geo.py'))
def path(name):
    if not re.fullmatch(r'cv-[a-z0-9-]{1,40}',name):raise ValueError('Invalid ID')
    volume.reload()
    return base/'runs'/name

@app.function(**opts)
def prepare(name,cfg,revision):
    import importlib.metadata as md
    import subprocess
    from sdjepa.geo import setup
    from sdjepa.data import save_json,checksum
    root=path(name)
    root.mkdir(exist_ok=False)
    save_json(root/'config.json',cfg)
    save_json(root/'environment.json',dict(revision=revision,utc=datetime.now(timezone.utc).isoformat(),
        python=sys.version,packages={d.name:d.version for d in md.distributions()}))
    r=subprocess.run([sys.executable,'-m','pytest','-q','/root/tests'],cwd='/root',capture_output=True,text=True)
    (root/'tests.txt').write_text(r.stdout+r.stderr)
    print(r.stdout,r.stderr,flush=True); r.check_returncode()
    doc=setup(root,base,cfg)
    doc['config_sha256']=checksum(root/'config.json','sha256')
    save_json(root/'frozen.json',doc)
    volume.commit()
    return checksum(root/'frozen.json','sha256')

def frozen(root,digest):
    from sdjepa.data import checksum
    if checksum(root/'frozen.json','sha256')!=digest:raise ValueError('Wrong freeze digest')
    doc=json.loads((root/'frozen.json').read_text())
    for key in ['config','reserve','partition']:
        fname=key+('.json' if key=='config' else '.csv')
        sha=doc['config_sha256'] if key=='config' else doc['partition'][key+'_sha256']
        if checksum(root/fname,'sha256')!=sha: raise ValueError('Changed '+key)
    return doc,json.loads((root/'config.json').read_text())

@app.function(**opts)
def baselines(name,digest,rev):
    import subprocess
    from sdjepa.cv_base import run
    from sdjepa.data import save_json
    root=path(name)
    doc,c=frozen(root,digest)
    r=subprocess.run([sys.executable,'-m','pytest','-q','/root/tests/test_geo.py'],cwd='/root',capture_output=True,text=True)
    print(r.stdout,r.stderr,flush=True);r.check_returncode()
    results=[]
    for m in doc['folds']:
        folder=root/f"fold{m['fold']}"
        if (folder/'conventional.npz').exists():raise FileExistsError(folder)
        info=run(folder,c,m)
        volume.commit()
        print(info,flush=True)
        results.append(info)
    save_json(root/'baselines.json',dict(revision=rev,results=results,tests=r.stdout))
    volume.commit()
    return 'Conventional jobs completed'

neural_opts=dict(opts,image=opts['image'].add_local_file(src/'tests/test_cv_neural.py','/root/tests/test_cv_neural.py'))

@app.function(**neural_opts)
def check_fit(name,digest,rev):
    import subprocess
    from sdjepa.data import save_json
    root=path(name)
    frozen(root,digest)
    r=subprocess.run([sys.executable,'-m','pytest','-q','/root/tests'],cwd='/root',capture_output=True,text=True)
    print(r.stdout,r.stderr,flush=True);r.check_returncode()
    save_json(root/f'tests-{rev}.json',dict(revision=rev,stdout=r.stdout))
    volume.commit()
    return r.stdout

@app.function(**dict(neural_opts,timeout=7200,memory=(12288,12288)),gpu='L40S')
def fit(name,digest,rev):
    import torch
    from sdjepa.cv_neural import run
    from sdjepa.data import save_json,checksum
    t0=time.monotonic()
    root=path(name)
    doc,c=frozen(root,digest)
    device=torch.cuda.get_device_name()
    if 'L40S' not in device or torch.cuda.device_count()!=1: raise RuntimeError('Wrong accelerator')
    if not (root/f'tests-{rev}.json').exists() or (root/'gpu.json').exists(): raise ValueError('Check stage order')
    previous=json.loads((root/'baselines.json').read_text())
    assert len(previous['results'])==c['folds']
    results=[]
    for m in doc['folds']:
        folder=root/f"fold{m['fold']}"
        if checksum(folder/'conventional.npz','sha256')!=previous['results'][m['fold']]['sha256']:
            raise ValueError('Baseline changed')
        if (folder/'neural').exists(): raise FileExistsError(folder)
        res=run(folder,c,m,volume.commit)
        results.append(res)
        print('Trained',res,flush=True)
    final=dict(revision=rev,device=device,torch=str(torch.__version__),cuda=torch.version.cuda,
               elapsed_s=time.monotonic()-t0,results=results,finished=datetime.now(timezone.utc).isoformat())
    save_json(root/'gpu.json',final)
    volume.commit()
    return final

@app.function(**dict(opts,memory=(12288,12288),image=opts['image'].add_local_file(
    src/'tests/test_cv_score.py','/root/tests/test_cv_score.py')))
def score(name,digest,rev):
    from sdjepa.cv_score import summarize,figures
    from sdjepa.data import save_json,checksum
    from zipfile import ZipFile,ZIP_DEFLATED
    import pandas as pd
    import numpy as np
    root=path(name)
    doc,c=frozen(root,digest)
    import subprocess
    r=subprocess.run([sys.executable,'-m','pytest','-q','/root/tests/test_cv_score.py'],
                     cwd='/root',capture_output=True,text=True)
    print(r.stdout,r.stderr,flush=True);r.check_returncode()
    out=root/('results-'+rev[:10])
    out.mkdir()
    (out/'tests.txt').write_text(r.stdout)
    summaries=[]
    for f in range(c['folds']):
        folder=root/f'fold{f}'/'neural'
        hist=pd.read_csv(folder/'history.csv')
        for (seed,mode),frames in hist.groupby(['seed','mode']):
            assert len(frames)==20 and np.isfinite(frames.select_dtypes('number')).all().all()
            best=frames[frames.phase=='supervised'].sort_values(['validation_mse','epoch']).iloc[0]
            summaries.append(dict(fold=f,seed=seed,mode=mode,best_epoch=int(best.epoch),val_mse=best.validation_mse,
                                  min_latent_std=frames.latent_std.min()))
    assert len(summaries)==100
    pd.DataFrame(summaries).to_csv(out/'checkpoints.csv',index=False)
    report=summarize(root,c,doc,out)
    figures(root,out)
    report.update(revision=rev,finished=datetime.now(timezone.utc).isoformat(),fits=len(summaries))
    save_json(out/'summary.json',report)
    print('Completed',report,flush=True)
    bundle=root/('export-'+rev[:10]+'.zip')
    with ZipFile(bundle,'x',compression=ZIP_DEFLATED) as z:
        for file in sorted(out.glob('*')):
            z.write(file,'results/'+file.name)
        for file in sorted(root.glob('*.json')):
            z.write(file,'run/'+file.name)
        z.write(root/'tests.txt','run/tests.txt')
        for fold in range(c['folds']):
            for rel in ['neural/history.csv','grid.csv','baseline.json','neural/complete.json']:
                file=root/f'fold{fold}'/rel
                z.write(file,file.relative_to(root))
    inventory={str(f.relative_to(root)):checksum(f,'sha256') for f in root.rglob('*') if f.is_file()}
    save_json(root/'artifacts.json',inventory)
    volume.commit()
    return dict(artifacts=checksum(root/'artifacts.json','sha256'),export=bundle.name,
                export_sha256=checksum(bundle,'sha256'))

@app.function(**opts)
def verify(name,digest,rev):
    from sdjepa.data import checksum
    root=path(name)
    if checksum(root/'artifacts.json','sha256')!=digest: raise ValueError('Changed manifest')
    files=json.loads((root/'artifacts.json').read_text())
    for f,sha in files.items():
        if checksum(root/f,'sha256')!=sha: raise ValueError('Changed file '+f)
    return dict(files_verified=len(files),path=str(root),revision=rev)
