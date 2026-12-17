"""Bounded, sequential real-data pilot. Invoke through run_pilot.py."""
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
import modal

app = modal.App('sd-jepa-geodata-ai-pilot')
volume = modal.Volume.from_name('sd-jepa-geodata-ai-data',create_if_missing=False)
source = Path('/vol/sdjepa/sources/19777659')
base = Path('/vol/sdjepa/runs')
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


def now():
    return datetime.now(timezone.utc).isoformat()


def run_path(name):
    if not re.fullmatch('pilot-[a-z0-9-]{1,50}',name):
        raise ValueError('Invalid pilot run ID')
    volume.reload()
    return base/name


def verify_config(p, digest):
    from sdjepa.data import checksum
    if checksum(p/'config.json','sha256') != digest:
        raise RuntimeError('Config changed')
    doc = json.loads((p/'config.json').read_text())
    for file,sha in doc['inputs'].items():
        if checksum(p/file,'sha256')!=sha:
            raise RuntimeError(f'Input changed: {file}')
    if doc['synthetic']:
        raise RuntimeError('Real pilot only')
    return doc['config']


@app.function(**options)
def prepare(name, revision):
    import subprocess
    import importlib.metadata as md
    from sdjepa.data import prepare as prepare_data, checksum, save_json
    from sdjepa.split import build
    from sdjepa.benchmark import baseline
    start = time.monotonic()
    p = run_path(name)
    p.mkdir(parents=True,exist_ok=False)
    save_json(p/'environment.json',dict(start=now(),revision=revision,python=sys.version,
              packages={d.name:d.version for d in md.distributions()}))
    test = subprocess.run([sys.executable,'-m','pytest','-q','/root/tests/test_pipeline.py'],
                          cwd='/root',capture_output=True,text=True,timeout=150)
    (p/'tests.txt').write_text(test.stdout+test.stderr)
    print(test.stdout, test.stderr)
    volume.commit()
    test.check_returncode()
    from sdjepa.pilot import check_splits
    cfg = json.loads(Path('/root/configs/pilot.json').read_text())
    schema = json.loads(Path('/root/configs/schema.json').read_text())
    stats=prepare_data(source,schema,output_root=p)
    if stats['pilot_sites']!=164488 or stats['publication_rule']!=224965:
        raise ValueError('Audit counts changed')
    summary = build(p,cfg)
    summary['distinct_blocks']=check_splits(p,cfg)
    print('Pilot split checks passed',summary,flush=True)
    inputs = {file:checksum(p/file,'sha256') for file in
              ['prepared/sites.csv','prepared/manifest.json','splits/episodes.npz','splits/manifest.csv']}
    save_json(p/'config.json',dict(synthetic=False,schema=schema,config=cfg,inputs=inputs,revision=revision))
    digest = checksum(p/'config.json','sha256')
    volume.commit()
    baseline(p,cfg)
    import pandas as pd
    pred=pd.read_csv(p/'baseline/predictions.csv')
    if len(pred[pred.split==1].dropna(subset=['pred']).groupby(['method','target']))!=18:
        raise ValueError('Insufficient validation coverage')
    result = dict(tests=test.stdout.strip().splitlines()[-1],split=summary,sha256=digest,
                  elapsed_s=time.monotonic()-start,finished=now())
    save_json(p/'cpu.json',result)
    volume.commit()
    return result


@app.function(**dict(options,timeout=3600),gpu='L40S')
def neural(name,digest):
    start = time.monotonic()
    import torch
    from sdjepa.train import train, MODES
    from sdjepa.data import save_json
    p = run_path(name)
    cfg = verify_config(p,digest)
    if not (p/'cpu.json').is_file() or (p/'models').exists():
        raise RuntimeError('Require a new, CPU-validated run')
    gpu = torch.cuda.get_device_name()
    if 'L40S' not in gpu or torch.cuda.device_count()!=1:
        raise RuntimeError(gpu)
    results = []
    for mode in MODES:
        results.append(train(p,cfg,mode,volume.commit))
        print(mode,results[-1]['best_val'],flush=True)
    torch.cuda.synchronize()
    result = dict(device=gpu,torch=str(torch.__version__),cuda=torch.version.cuda,
                  modes=results,elapsed_s=time.monotonic()-start,finished=now())
    save_json(p/'gpu.json',result)
    volume.commit()
    return dict(device=gpu,elapsed_s=result['elapsed_s'],finished=result['finished'])


@app.function(**options)
def score(name,digest):
    import numpy as np
    import pandas as pd
    from sdjepa.data import checksum,save_json
    from sdjepa.evaluate import evaluate
    from sdjepa.figures import render
    from sdjepa.train import MODES
    p = run_path(name)
    cfg = verify_config(p,digest)
    if not (p/'gpu.json').is_file():
        raise RuntimeError('GPU stage incomplete')
    warnings = []
    for mode in MODES:
        model = p/'models'/mode
        hist = pd.read_csv(model/'history.csv')
        if not np.isfinite(hist.select_dtypes('number')).all().all():
            raise RuntimeError(f'Nonfinite training history: {mode}')
        if json.loads((model/'runtime.json').read_text())['latent_std_warning']:
            warnings.append(mode)
        for file in ('best.pt','last.pt'):
            if not (model/file).stat().st_size:
                raise RuntimeError('Missing checkpoint')
    out = p/'evaluation'
    if (p/'result.json').exists() or (p/'aggregate.zip').exists():
        raise FileExistsError('Completed results are immutable')
    if out.exists():
        # Resume only after a complete base evaluation and before supplemental output.
        from sdjepa.evaluate import paired, KEY
        from sdjepa.data import TARGETS
        for path in ['metrics.csv','skill.csv','distance.csv','calibration.csv','coverage.csv','summary.json']:
            if not (out/path).stat().st_size:
                raise ValueError('Incomplete base results')
        if any((out/path).exists() for path in ['sensitivity.csv','support.csv','training.csv','rmse.csv']):
            raise FileExistsError('Supplemental outputs already started')
        if len(list((out/'figures').glob('*.svg')))!=2*len(TARGETS):
            raise ValueError('Incomplete figures')
        reference,_=paired(p,cfg)
        saved=pd.read_csv(out/'paired_predictions.csv',dtype={'cluster':str})
        pd.testing.assert_frame_equal(reference.reset_index(drop=True),saved,check_names=False,
                                      check_dtype=False,rtol=1e-9,atol=1e-10)
        summary=json.loads((out/'summary.json').read_text())
        print('Verified stored paired predictions against original outputs')
    else:
        summary = evaluate(p,cfg)
        render(p)
        volume.commit()
    from sdjepa.pilot import summarize
    summary['radial_100m']=summarize(p,source)
    summary['low_dispersion'] = warnings
    summary['finished'] = now()
    save_json(p/'result.json',summary)
    files = {str(f.relative_to(p)):checksum(f,'sha256') for f in p.rglob('*') if f.is_file()}
    save_json(p/'artifacts.json',files)
    volume.commit()
    return summary,checksum(p/'artifacts.json','sha256')


@app.function(**options)
def verify(name,digest):
    from sdjepa.data import checksum
    p = run_path(name)
    if checksum(p/'artifacts.json','sha256')!=digest:
        raise RuntimeError('Artifact manifest changed')
    files = json.loads((p/'artifacts.json').read_text())
    for path,sha in files.items():
        if checksum(p/path,'sha256')!=sha:
            raise RuntimeError(f'Persistence check failed: {path}')
    return dict(aggregate_sha256=files['aggregate.zip'],verified=len(files),svg=sum(f.endswith('.svg') for f in files),path=str(p))
